"""End-to-end run: collect -> prefilter -> dedupe -> classify -> store -> impact -> digest/alerts."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from . import ingest
from .classify import classify_all, get_classifier
from .config import port_lookup
from .dedupe import assign_cluster, drop_seen
from .filters import prefilter
from .impact import exposed_vessels, find_impacted, load_schedule
from .report import build_digest, executive_summary, send_cyclone_alert, send_teams_alert, send_weather_alert
from .store import Store, write_bigquery

log = logging.getLogger(__name__)


def run(cfg: dict, demo: bool = False, use_llm: bool = True, schedule_path: str | None = None,
        send_alerts: bool = True) -> dict:
    store = Store(cfg["storage"]["sqlite_path"])
    ports = port_lookup(cfg)

    fetch_log: list[dict] = []
    raw = ingest.collect(cfg, demo=demo, fetch_log=fetch_log)
    out_dir = Path(cfg["storage"]["sqlite_path"]).parent
    (out_dir / "last_fetch.json").write_text(json.dumps(fetch_log, indent=2), encoding="utf-8")
    candidates = prefilter(raw, cfg)
    fresh = drop_seen(candidates, store.seen_uids())
    log.info("collected=%d  candidates=%d  new=%d", len(raw), len(candidates), len(fresh))

    if cfg["pipeline"]["fetch_fulltext"] and not demo:
        ingest.enrich_fulltext(fresh)

    classifier = get_classifier(cfg, use_llm)
    results = classify_all(fresh, classifier, cfg["llm"]["max_workers"])

    recent = store.recent_relevant(cfg["pipeline"]["dedupe_window_hours"])
    new_events = []
    for a, r in sorted(results, key=lambda x: x[0].published):
        port = ports.get(r.get("port_unlocode") or "")
        ev = {
            "uid": a.uid, "detected_at": datetime.now(timezone.utc).isoformat(),
            "published": a.published.isoformat(), "source": a.source, "title": a.title, "url": a.url,
            "relevant": int(bool(r["relevant"])),
            "port_unlocode": port["unlocode"] if port else None,
            "port_name": port["name"] if port else None, "country": port["country"] if port else None,
            "chokepoint": r.get("chokepoint"), "event_type": r["event_type"],
            "severity": int(r["severity"]), "status": r["status"],
            "expected_duration_days": r.get("expected_duration_days"),
            "operational_impact": r["operational_impact"], "summary": r["summary"],
            "confidence": float(r["confidence"]), "classifier": classifier.name, "alerted": 0,
        }
        ev["cluster_id"] = assign_cluster(ev, recent) if ev["relevant"] else ev["uid"]
        store.insert(ev)
        if ev["relevant"]:
            recent.append(ev)
            new_events.append(ev)

    if cfg["storage"]["bigquery"]["enabled"] and new_events:
        write_bigquery(new_events, cfg["storage"]["bigquery"]["table"])

    # ---- impact + digest
    events_df = store.events_df(days=7)
    schedule_path = schedule_path or str(Path(cfg["_root"]) / cfg["pipeline"]["schedule_path"])
    schedule = load_schedule(schedule_path)
    impacted = find_impacted(events_df, schedule, cfg["pipeline"]["impact_horizon_days"])
    out_dir = str(out_dir)
    horizon = cfg["pipeline"]["impact_horizon_days"]
    cyclones, cyclone_calls, cyclone_note = _cyclones(cfg, schedule, horizon, demo)
    weather, weather_calls, weather_note = _port_weather(cfg, schedule, demo)
    summary = executive_summary(events_df, impacted, cfg["llm"]["model"], cyclones, weather)
    digest = build_digest(events_df, impacted, summary, out_dir, cyclones, cyclone_calls, cyclone_note,
                          weather, weather_calls, weather_note)
    if not impacted.empty:
        impacted.to_csv(Path(out_dir) / "impacted_calls.csv", index=False)

    # ---- alerts: new cluster leaders above threshold
    # confidence gate only applies to Claude (the heuristic has a fixed low confidence)
    min_conf = cfg["llm"]["min_confidence"] if classifier.name == "claude" else 0.0
    alerts = [e for e in new_events if e["cluster_id"] == e["uid"]
              and e["severity"] >= cfg["alerts"]["severity_threshold"]
              and e["confidence"] >= min_conf]
    webhook = os.getenv(cfg["alerts"]["teams_webhook_env"], "")
    if send_alerts and webhook:
        sent = []
        for e in alerts:
            exp = impacted[impacted["event_uid"] == e["uid"]] if not impacted.empty else impacted
            v = exposed_vessels(exp)
            txt = f"{v} vessels in the next {cfg['pipeline']['impact_horizon_days']} days" if v else ""
            if send_teams_alert(e, webhook, txt):
                sent.append(e["uid"])
        store.mark_alerted(sent)
        cyclone_alerts = _alert_cyclones(cyclones, cyclone_calls, store, webhook, horizon)
        weather_alerted = _alert_weather(cfg, weather, weather_calls, store, webhook)
    else:
        cyclone_alerts = weather_alerted = 0

    stats = {"collected": len(raw), "candidates": len(candidates), "classified": len(results),
             "relevant_new": len(new_events),
             "distinct_new": len({e["cluster_id"] for e in new_events}),
             "alerts": len(alerts), "impacted_calls": len(impacted),
             "cyclones_near_ports": 0 if cyclones is None else len(cyclones), "cyclone_alerts": cyclone_alerts,
             "weather_alert_ports": 0 if weather is None else len(weather), "weather_alerts": weather_alerted,
             "classifier": classifier.name, "digest": str(digest), "summary": summary}
    return stats


def _cyclones(cfg: dict, schedule, horizon: int, demo: bool):
    """(storms in range, exposed calls, note). Storms is None when the section is off (or offline demo)."""
    tcfg = cfg.get("weather", {}).get("cyclones", {})
    if not tcfg.get("enabled") or demo:
        return None, None, ""
    from .weather import cyclone_exposure, cyclones_near_ports
    try:
        storms = cyclones_near_ports(cfg["ports"], tcfg.get("alert_radius_km", 1000), tcfg.get("close_radius_km", 300))
    except Exception as e:  # noqa: BLE001  a slow/down GDACS must not break the daily run
        log.warning("GDACS cyclone feed failed: %s", e)
        return None, None, f"GDACS cyclone feed unavailable this run ({e})."
    return storms, cyclone_exposure(storms, schedule, horizon), ""


def _alert_cyclones(storms, calls, store: Store, webhook: str, horizon: int) -> int:
    """One Teams card per storm, repeated only if its GDACS level changes or it moves within the close radius."""
    if storms is None or storms.empty:
        return 0
    sent = 0
    for _, r in storms.iterrows():
        key = f"tc:{r['eventid']}:{r['alert']}:{r['proximity']}"
        if store.alert_sent(key):
            continue
        mine = calls[calls["eventid"] == r["eventid"]] if calls is not None and not calls.empty else None
        exp = f"{mine['vessel'].nunique()} vessels calling in-range ports in the next {horizon} days" \
            if mine is not None and not mine.empty else ""
        if send_cyclone_alert(r.to_dict(), webhook, exp):
            store.mark_alert_sent(key)
            sent += 1
    return sent


def _port_weather(cfg: dict, schedule, demo: bool):
    """(ports on watch/warning, calls due there, note). None = section off (or offline demo)."""
    wcfg = cfg.get("weather", {})
    if not wcfg.get("enabled") or demo:
        return None, None, ""
    from .weather import fetch_port_weather, weather_alerts, weather_exposure
    try:
        alerts = weather_alerts(fetch_port_weather(cfg["ports"], wcfg.get("thresholds")), wcfg.get("thresholds"))
    except Exception as e:  # noqa: BLE001
        log.warning("Port weather failed: %s", e)
        return None, None, f"Port weather unavailable this run ({e})."
    return alerts, weather_exposure(alerts, schedule, wcfg.get("alerts", {}).get("exposure_hours", 48)), ""


def _alert_weather(cfg: dict, alerts, calls, store: Store, webhook: str) -> int:
    """One Teams card per run for ports newly at/above teams_min_risk; each port+level at most once a day."""
    if alerts is None or alerts.empty:
        return 0
    acfg = cfg.get("weather", {}).get("alerts", {})
    levels = ["warning"] if acfg.get("teams_min_risk", "warning") == "warning" else ["warning", "watch"]
    today = datetime.now(timezone.utc).date()
    new = alerts[alerts["risk"].isin(levels)]
    new = new[[not store.alert_sent(f"wx:{u}:{r}:{today}") for u, r in zip(new["unlocode"], new["risk"])]]
    if new.empty or not send_weather_alert(new, webhook, calls, acfg.get("exposure_hours", 48)):
        return 0
    for u, r in zip(new["unlocode"], new["risk"]):
        store.mark_alert_sent(f"wx:{u}:{r}:{today}")
    return len(new)
