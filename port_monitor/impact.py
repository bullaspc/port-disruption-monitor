"""Join disruption events with the vessel schedule -> which vessel calls are exposed."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd


def load_schedule(path: str) -> pd.DataFrame:
    """CSV columns: vessel, voyage, service, port_unlocode, port_name, eta | eta_offset_days,
    transits (semicolon list of chokepoints passed on the leg into this port), and optionally imo
    (7-digit IMO number, used to find the vessel in the AIS snapshot)."""
    df = pd.read_csv(path)
    if "eta" in df.columns:
        df["eta"] = pd.to_datetime(df["eta"], utc=True)
    else:  # demo file: ETAs relative to today
        now = pd.Timestamp.now(tz="UTC").normalize()
        df["eta"] = now + pd.to_timedelta(df["eta_offset_days"], unit="D") + pd.Timedelta(hours=8)
    df["transits"] = df.get("transits", "").fillna("")
    return df


def find_impacted(events: pd.DataFrame, schedule: pd.DataFrame, horizon_days: int = 10,
                  min_severity: int = 3) -> pd.DataFrame:
    now = datetime.now(timezone.utc)
    window = schedule[(schedule["eta"] >= now - timedelta(days=1)) &
                      (schedule["eta"] <= now + timedelta(days=horizon_days))]
    active = events[(events["severity"] >= min_severity) & (events["status"] != "resolved")]
    # one row per event cluster (avoid double counting duplicates)
    active = active.sort_values(["severity", "published"], ascending=[False, True]).drop_duplicates("cluster_id")

    hits = []
    for _, ev in active.iterrows():
        if pd.notna(ev["port_unlocode"]):
            m = window[window["port_unlocode"] == ev["port_unlocode"]].assign(exposure="port call")
            hits.append(m.assign(**_ev_cols(ev)))
        if pd.notna(ev["chokepoint"]):
            m = window[window["transits"].str.contains(ev["chokepoint"], case=False, regex=False)]
            hits.append(m.assign(exposure=f"transit {ev['chokepoint']}", **_ev_cols(ev)))
    if not hits:
        return pd.DataFrame()
    out = pd.concat(hits, ignore_index=True)
    out = out.drop_duplicates(["vessel", "voyage", "port_unlocode", "event_uid"])
    cols = ["severity", "event_type", "event_title", "exposure", "vessel", "voyage", "service",
            "port_name", "eta", "event_uid"]
    return out[cols].sort_values(["severity", "eta"], ascending=[False, True])


def exposed_vessels(impacted: pd.DataFrame) -> int:
    """Distinct vessels exposed, counting each vessel once even if hit by several events."""
    return 0 if impacted.empty else impacted["vessel"].nunique()


def _ev_cols(ev) -> dict:
    return {"event_uid": ev["cluster_id"], "event_title": ev["title"],
            "severity": ev["severity"], "event_type": ev["event_type"]}
