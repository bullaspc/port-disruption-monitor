"""Snapshot of cargo ships and tankers around monitored ports and chokepoints (Open Waters AIS).

GET https://ais.openwaters.io/v1/vessels?bbox=minLat,minLon,maxLat,maxLon (repeatable) answers a GeoJSON
FeatureCollection of last known positions: vessels heard in the last 30 min, plus stationary ones (at anchor,
moored) heard up to max_age ago. Free for non-commercial use; the credit lines in `attribution` must be shown
wherever the data is. Anonymous calls may cover 100 sq deg in all and 20 area queries a minute; a free personal
token (OPENWATERS_TOKEN, https://openwaters.io/ais/token) raises the area to 400 sq deg.
Docs: https://openwaters.io/api/ais/ - a supplement to onboard AIS, not for navigation.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests

log = logging.getLogger(__name__)

VESSELS_URL = "https://ais.openwaters.io/v1/vessels"
NAV_STATUS = {0: "under way (engine)", 1: "at anchor", 2: "not under command", 3: "restricted manoeuvrability",
              4: "constrained by draught", 5: "moored", 6: "aground", 7: "fishing", 8: "under way (sail)"}
AREA_CAP = {False: 100.0, True: 400.0}  # sq deg per request: anonymous / personal token
COLUMNS = ["snapshot_at", "area", "area_kind", "unlocode", "mmsi", "name", "imo", "category", "ship_type",
           "flag", "lat", "lon", "sog", "cog", "heading", "nav_status", "state", "destination", "eta", "draught",
           "length", "seen", "age_min", "source"]


def _user_agent(acfg: dict) -> str:
    """Open Waters asks for app/version plus a URL or e-mail: set OPENWATERS_CONTACT (or ais.contact)."""
    contact = os.getenv("OPENWATERS_CONTACT") or acfg.get("contact") or ""
    return "port-disruption-monitor/0.3" + (f" ({contact})" if contact else "")


def headers(acfg: dict) -> dict:
    """User-Agent, plus the personal token (OPENWATERS_TOKEN) when one is set: it raises the anonymous limits."""
    token = os.getenv(acfg.get("token_env", "OPENWATERS_TOKEN"), "")
    return {"User-Agent": _user_agent(acfg), **({"Authorization": f"Bearer {token}"} if token else {})}


def areas(cfg: dict) -> list[dict]:
    """One box per port and chokepoint: centre +/- half-size degrees (per-entry `ais_box_deg` overrides)."""
    acfg = cfg.get("ais", {})
    out = []
    for kind, items, default in (("port", cfg["ports"], acfg.get("port_box_deg", 0.4)),
                                 ("chokepoint", cfg["chokepoints"], acfg.get("chokepoint_box_deg", 1.0))):
        for p in items:
            h = float(p.get("ais_box_deg", default))
            out.append({"area": p["name"], "area_kind": kind, "unlocode": p.get("unlocode"),
                        "lat": p["lat"], "lon": p["lon"],
                        "bbox": (max(p["lat"] - h, -90), max(p["lon"] - h, -180),
                                 min(p["lat"] + h, 90), min(p["lon"] + h, 180))})
    return out


def _sq_deg(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _batches(boxes: list[dict], cap: float) -> list[list[dict]]:
    """Group boxes so each request stays under the token's area cap."""
    out, cur, size = [], [], 0.0
    for b in boxes:
        a = _sq_deg(b["bbox"])
        if a > cap:
            log.warning("AIS box for %s (%.0f sq deg) exceeds the %.0f cap - skipped", b["area"], a, cap)
            continue
        if cur and size + a > cap:
            out.append(cur)
            cur, size = [], 0.0
        cur.append(b)
        size += a
    return out + ([cur] if cur else [])


def _category(t) -> str:
    if t is None or pd.isna(t):
        return "unknown"
    t = int(t)
    return "cargo" if 70 <= t <= 79 else "tanker" if 80 <= t <= 89 else "other"


def _state(p: dict) -> str:
    ns, sog = p.get("nav_status"), p.get("sog")
    if ns == 5:
        return "moored"
    if ns == 1:
        return "at anchor"
    if ns == 6:
        return "aground"
    if sog is not None and sog >= 1:
        return "under way"
    return "stopped" if sog is not None else "unknown"


def _assign(lat: float, lon: float, boxes: list[dict]) -> dict | None:
    """Nearest area whose box holds the position (boxes overlap, e.g. Fujairah / Khor Fakkan)."""
    hits = [b for b in boxes if b["bbox"][0] <= lat <= b["bbox"][2] and b["bbox"][1] <= lon <= b["bbox"][3]]
    return min(hits, key=lambda b: (b["lat"] - lat) ** 2 + (b["lon"] - lon) ** 2) if hits else None


def fetch_snapshot(cfg: dict, timeout: int = 30, session=None) -> tuple[pd.DataFrame, dict]:
    """(one row per vessel in a monitored area, {source: credit line}). Raises if every request fails."""
    acfg = cfg.get("ais", {})
    token = os.getenv(acfg.get("token_env", "OPENWATERS_TOKEN"), "")
    hdrs = headers(acfg)
    boxes = areas(cfg)
    http = session or requests
    now = datetime.now(timezone.utc)
    rows, credits, errors = {}, {}, []
    batches = _batches(boxes, AREA_CAP[bool(token)])
    for i, batch in enumerate(batches):
        if i:
            time.sleep(acfg.get("pause_s", 3.5))  # anonymous: 20 area queries a minute
        params = [("bbox", ",".join(f"{v:.3f}" for v in b["bbox"])) for b in batch]
        params += [("kind", "vessel"), ("type", acfg.get("types", "70-89")),
                   ("max_age", acfg.get("max_age", "6h"))]
        try:
            r = http.get(VESSELS_URL, params=params, headers=hdrs, timeout=timeout)
            if r.status_code == 429:  # penalties grow with each repeat: stop for this run
                errors.append(f"rate limited ({r.headers.get('Retry-After', '?')} s)")
                break
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001
            errors.append(str(e)[:150])
            continue
        credits.update(data.get("attribution") or {})
        if data.get("truncated"):
            log.warning("AIS answer truncated at 500 vessels - lower ais.max_age or the box sizes")
        for f in data.get("features", []):
            p, g = f.get("properties", {}), f.get("geometry") or {}
            if not g.get("coordinates"):
                continue
            lon, lat = g["coordinates"][:2]
            area = _assign(lat, lon, batch)
            if area is None:
                continue
            seen = pd.to_datetime(p.get("seen"), utc=True, errors="coerce")
            mmsi = p.get("mmsi", f.get("id"))
            rows[mmsi] = {
                "snapshot_at": now.isoformat(timespec="seconds"), "area": area["area"],
                "area_kind": area["area_kind"], "unlocode": area["unlocode"], "mmsi": mmsi,
                "name": (p.get("name") or "").strip(), "imo": p.get("imo"), "category": _category(p.get("type")),
                "ship_type": p.get("type"), "flag": p.get("flag"), "lat": round(lat, 5), "lon": round(lon, 5),
                "sog": p.get("sog"), "cog": p.get("cog"), "heading": p.get("heading"),
                "nav_status": NAV_STATUS.get(p.get("nav_status"), p.get("nav_status")), "state": _state(p),
                "destination": p.get("destination"), "eta": p.get("eta"), "draught": p.get("draught"),
                "length": p.get("length"), "seen": None if pd.isna(seen) else seen.isoformat(),
                "age_min": None if pd.isna(seen) else round((now - seen).total_seconds() / 60),
                "source": p.get("source"),
            }
    if errors and not rows and len(errors) >= len(batches):
        raise RuntimeError("Open Waters AIS: " + "; ".join(errors))
    for e in errors:
        log.warning("Open Waters AIS: %s", e)
    return pd.DataFrame(list(rows.values()), columns=COLUMNS), credits


def area_summary(snap: pd.DataFrame, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per area: cargo / tankers, under way, at anchor (a congestion signal), moored, plus any active event."""
    cols = ["area", "area_kind", "vessels", "cargo", "tankers", "under_way", "at_anchor", "moored", "stopped",
            "active_event"]
    if snap is None or snap.empty:
        return pd.DataFrame(columns=cols)
    g = snap.groupby(["area", "area_kind"])
    out = pd.DataFrame({
        "vessels": g.size(),
        "cargo": g["category"].apply(lambda s: int((s == "cargo").sum())),
        "tankers": g["category"].apply(lambda s: int((s == "tanker").sum())),
        "under_way": g["state"].apply(lambda s: int((s == "under way").sum())),
        "at_anchor": g["state"].apply(lambda s: int((s == "at anchor").sum())),
        "moored": g["state"].apply(lambda s: int((s == "moored").sum())),
        "stopped": g["state"].apply(lambda s: int((s == "stopped").sum())),
    }).reset_index()
    labels = active_events(events)
    out["active_event"] = [labels.get((k, a), "") for a, k in zip(out["area"], out["area_kind"])]
    return out.sort_values(["active_event", "at_anchor", "vessels"], ascending=[False, False, False])[cols]


def active_events(events: pd.DataFrame | None) -> dict[tuple[str, str], str]:
    """{(area_kind, area): 'S4 closure'}: the most severe unresolved event at each port and chokepoint."""
    out: dict[tuple[str, str], str] = {}
    if events is None or events.empty:
        return out
    act = events[events["status"] != "resolved"].sort_values("severity", ascending=False)
    for r in act.itertuples():
        for kind, place in (("port", r.port_name), ("chokepoint", r.chokepoint)):
            if isinstance(place, str) and place and (kind, place) not in out:
                out[(kind, place)] = f"S{r.severity} {str(r.event_type).replace('_', ' ')}"
    return out


def valid_imo(x) -> int | None:
    """IMO number as int if it is 7 digits with a correct check digit, else None.
    Accepts 9241061, '9241061', 'IMO 9241061', 9241061.0 (pandas float columns)."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = str(x).strip().upper().removeprefix("IMO").strip()
    s = s[:-2] if s.endswith(".0") else s
    if not (s.isdigit() and len(s) == 7):
        return None
    d = [int(c) for c in s]
    return int(s) if sum(v * w for v, w in zip(d[:6], range(7, 1, -1))) % 10 == d[6] else None


def scheduled_in_snapshot(snap: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Vessels from our schedule seen in a monitored area, matched by IMO number (schedule column `imo`).
    Schedule rows without a valid IMO are not matched. Adds `scheduled_as` (the schedule's vessel name)."""
    if snap is None or snap.empty or schedule is None or schedule.empty:
        return pd.DataFrame()
    if "imo" not in schedule.columns:
        log.info("Schedule has no imo column: scheduled vessels are not matched to AIS")
        return pd.DataFrame()
    ours = {}
    for vessel, imo in zip(schedule["vessel"], schedule["imo"]):
        if (n := valid_imo(imo)) is not None:
            ours.setdefault(n, str(vessel))
    missing = schedule.loc[[valid_imo(i) is None for i in schedule["imo"]], "vessel"].dropna().unique()
    if len(missing):
        log.info("No valid IMO in the schedule for %d vessel(s): %s", len(missing), ", ".join(map(str, missing[:10])))
    imos = snap["imo"].map(valid_imo)
    hits = snap[imos.isin(ours.keys())].copy()
    hits["scheduled_as"] = imos[hits.index].map(ours)
    return hits


OW_CREDIT = "Open Waters AIS (https://openwaters.io/ais/)"


def credit_line(credits: dict, snap: pd.DataFrame | None = None) -> str:
    """Credit lines for the sources the shown vessels came from (all given, if snap is None),
    with the shared 'Open Waters AIS' prefix said once."""
    if snap is not None and not snap.empty:
        used = {str(s).split(":")[0] for s in snap["source"].dropna()}
        credits = {k: v for k, v in credits.items() if k in used} or credits
    parts = []
    for v in sorted(set(credits.values())):
        rest = v.replace(OW_CREDIT, "").strip(" .")
        if rest and rest not in parts:
            parts.append(rest)
    return ". ".join([OW_CREDIT, *parts])
