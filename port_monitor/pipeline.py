"""End-to-end run: collect -> prefilter -> dedupe -> classify -> store -> impact -> digest/alerts."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import ingest
from .classify import classify_all, get_classifier
from .config import port_lookup
from .dedupe import DedupeJudge, drop_seen, resolve
from .filters import drop_opinion, prefilter
from .impact import exposed_vessels, find_impacted, load_schedule
from .report import build_digest, executive_summary, send_cyclone_alert, send_teams_alert, send_weather_alert
from .store import Store, close_bigquery, write_bigquery

log = logging.getLogger(__name__)


# progress(stage, done, total, detail): stages run in this order. Each stage ends with done == total
# and a one-line summary as detail. total == 0 means the stage had nothing to do.
STAGES = ("collect", "filter", "classify", "report")
Progress = Callable[[str, int, int, str], None]


def run(cfg: dict, demo: bool = False, use_llm: bool = True, schedule_path: str | None = None,
        send_alerts: bool = True, progress: Progress | None = None) -> dict:
    progress = progress or (lambda *a: None)
    store = Store(cfg["storage"]["sqlite_path"])
    ports = port_lookup(cfg)

    fetch_log: list[dict] = []
    raw = ingest.collect(cfg, demo=demo, fetch_log=fetch_log, progress=progress)
    out_dir = Path(cfg["storage"]["sqlite_path"]).parent
    (out_dir / "last_fetch.json").write_text(json.dumps(fetch_log, indent=2), encoding="utf-8")
    failed = sum(1 for f in fetch_log if not str(f["status"]).startswith(("HTTP 2", "local")))
    progress("collect", len(fetch_log), len(fetch_log),
             f"{len(raw)} articles from {len(fetch_log)} source(s)" + (f", {failed} failed" if failed else ""))

    progress("filter", 0, 1, "Matching ports, chokepoints and disruption keywords")
    candidates, opinion = drop_opinion(prefilter(raw, cfg), cfg)
    for a, why in opinion:
        log.info("opinion piece skipped (%s): %s", why, a.title)
    fresh = drop_seen(candidates, store.seen_uids())
    log.info("collected=%d  candidates=%d  opinion=%d  new=%d", len(raw), len(candidates), len(opinion), len(fresh))
    progress("filter", 1, 1, f"{len(candidates)} mention a monitored port/chokepoint, {len(fresh)} not seen before"
             + (f", {len(opinion)} opinion piece(s) skipped" if opinion else ""))

    if cfg["pipeline"]["fetch_fulltext"] and not demo:
        ingest.enrich_fulltext(fresh)

    classifier = get_classifier(cfg, use_llm)
    progress("classify", 0, len(fresh), f"Classifying {len(fresh)} article(s) with {classifier.name}")
    results = classify_all(fresh, classifier, cfg["llm"]["max_workers"],
                           progress=lambda d, t, title: progress("classify", d, t, title))

    recent = store.recent_relevant(cfg["pipeline"]["dedupe_window_hours"])
    dcfg = cfg["pipeline"].get("dedupe", {})
    judge = DedupeJudge(cfg["llm"]["model"]) if classifier.name == "claude" and dcfg.get("llm", True) else None
    cand_kw = {k: dcfg[k] for k in ("max_candidates", "min_similarity", "cross_place_similarity") if k in dcfg}
    new_events, closures = [], {}  # closures: {closed cluster_id: uid of the resolving update}
    for a, r in sorted(results, key=lambda x: x[0].published):
        port = ports.get(r.get("port_unlocode") or "")
        article_type = r.get("article_type") or "news"
        ev = {
            "uid": a.uid, "detected_at": datetime.now(timezone.utc).isoformat(),
            "published": a.published.isoformat(), "source": a.source, "title": a.title, "url": a.url,
            "relevant": int(bool(r["relevant"]) and article_type != "opinion"),
            "article_type": article_type,
            "port_unlocode": port["unlocode"] if port else None,
            "port_name": port["name"] if port else None, "country": port["country"] if port else None,
            "chokepoint": r.get("chokepoint"), "event_type": r["event_type"],
            "severity": int(r["severity"]), "status": r["status"],
            "expected_duration_days": r.get("expected_duration_days"),
            "operational_impact": r["operational_impact"], "summary": r["summary"],
            "confidence": float(r["confidence"]), "classifier": classifier.name, "alerted": 0,
        }
        if ev["relevant"]:  # reasoning step: duplicate of a recent event, a material update, or new?
            resolve(ev, recent, judge, **cand_kw)
        else:
            ev["cluster_id"] = ev["uid"]
        store.insert(ev)
        if ev.get("dedupe_decision") == "update" and ev["status"] == "resolved":  # resumed -> close original
            cid = ev["related_cluster"]
            store.close_cluster(cid, ev["uid"])
            closures[cid] = ev["uid"]
            for row in recent:  # same rows as in new_events when the original came in this run
                if row["cluster_id"] == cid:
                    row["status"], row["closed_by"] = "resolved", ev["uid"]
        if ev["relevant"]:
            recent.append(ev)
            new_events.append(ev)

    distinct = len({e["cluster_id"] for e in new_events})
    dups = sum(e["dedupe_decision"] == "duplicate" for e in new_events)
    updates = sum(e["dedupe_decision"] == "update" for e in new_events)
    progress("classify", len(fresh), len(fresh),
             f"{len(new_events)} relevant ({distinct} distinct event(s), {dups} duplicate(s), {updates} update(s)) "
             f"out of {len(results)} classified"
             if fresh else "Nothing new to classify")

    if cfg["storage"]["bigquery"]["enabled"] and new_events:
        write_bigquery(new_events, cfg["storage"]["bigquery"]["table"])
    if cfg["storage"]["bigquery"]["enabled"]:
        close_bigquery(closures, cfg["storage"]["bigquery"]["table"])

    # ---- impact + digest
    webhook = os.getenv(cfg["alerts"]["teams_webhook_env"], "")
    steps = ["Vessel exposure", "Tropical cyclones (GDACS)", "Port weather (Open-Meteo)",
             "Vessel positions (Open Waters AIS)", "Executive summary", "HTML digest"] + (["Teams alerts"] if send_alerts and webhook else [])
    step = lambda i: progress("report", i, len(steps), steps[i])  # noqa: E731
    step(0)
    events_df = store.events_df(days=7)
    schedule_path = schedule_path or str(Path(cfg["_root"]) / cfg["pipeline"]["schedule_path"])
    schedule = load_schedule(schedule_path)
    impacted = find_impacted(events_df, schedule, cfg["pipeline"]["impact_horizon_days"])
    out_dir = str(out_dir)
    horizon = cfg["pipeline"]["impact_horizon_days"]
    step(1)
    cyclones, cyclone_calls, cyclone_note = _cyclones(cfg, schedule, horizon, demo)
    step(2)
    weather, weather_calls, weather_note = _port_weather(cfg, schedule, demo)
    step(3)
    ais = _ais_snapshot(cfg, store, events_df, schedule, out_dir, demo)
    step(4)
    summary = executive_summary(events_df, impacted, cfg["llm"]["model"], cyclones, weather)
    step(5)
    digest = build_digest(events_df, impacted, summary, out_dir, cyclones, cyclone_calls, cyclone_note,
                          weather, weather_calls, weather_note, ais=ais)
    if not impacted.empty:
        impacted.to_csv(Path(out_dir) / "impacted_calls.csv", index=False)

    # ---- alerts: new cluster leaders above threshold
    # confidence gate only applies to Claude (the heuristic has a fixed low confidence)
    min_conf = cfg["llm"]["min_confidence"] if classifier.name == "claude" else 0.0
    alerts = [e for e in new_events if e["cluster_id"] == e["uid"] and not e.get("closed_by")
              and e["severity"] >= cfg["alerts"]["severity_threshold"]
              and e["confidence"] >= min_conf]
    if send_alerts and webhook:
        step(6)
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
    progress("report", len(steps), len(steps), f"{len(impacted)} exposed vessel call(s), digest written")

    stats = {"collected": len(raw), "sources": len(fetch_log), "sources_failed": failed,
             "candidates": len(candidates), "opinion_skipped": len(opinion), "new": len(fresh), "classified": len(results),
             "relevant_new": len(new_events),
             "distinct_new": distinct, "duplicates_new": dups, "updates_new": updates,
             "closed_events": len(closures),
             "alerts": len(alerts), "impacted_calls": len(impacted),
             "cyclones_near_ports": 0 if cyclones is None else len(cyclones), "cyclone_alerts": cyclone_alerts,
             "weather_alert_ports": 0 if weather is None else len(weather), "weather_alerts": weather_alerted,
             "ais_vessels": 0 if ais is None else len(ais["snapshot"]),
             "classifier": classifier.name, "digest": str(digest), "summary": summary}
    return stats


def _ais_snapshot(cfg: dict, store: Store, events_df, schedule, out_dir: str, demo: bool) -> dict | None:
    """Fetch, store and summarise vessel positions. None = section off (or offline demo)."""
    acfg = cfg.get("ais", {})
    if not acfg.get("enabled") or demo:
        return None
    from .ais import area_summary, credit_line, fetch_snapshot, scheduled_in_snapshot
    try:
        snap, credits = fetch_snapshot(cfg)
    except Exception as e:  # noqa: BLE001  AIS is context, never a reason to fail the run
        log.warning("AIS snapshot failed: %s", e)
        return {"snapshot": [], "note": f"Vessel positions unavailable this run ({e})."}
    store.save_ais(snap, acfg.get("keep_days", 30))
    snap.to_csv(Path(out_dir) / "ais_snapshot.csv", index=False)
    bq = cfg["storage"]["bigquery"]
    if bq["enabled"] and bq.get("ais_table") and not snap.empty:
        try:
            write_bigquery(snap.astype(object).where(snap.notna(), None).to_dict("records"), bq["ais_table"])
        except Exception as e:  # noqa: BLE001
            log.warning("BigQuery AIS upload failed: %s", e)
    return {"snapshot": snap, "summary": area_summary(snap, events_df),
            "ours": scheduled_in_snapshot(snap, schedule), "credit": credit_line(credits, snap), "note": ""}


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
