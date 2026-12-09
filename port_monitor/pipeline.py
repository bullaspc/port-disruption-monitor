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
from .report import build_digest, executive_summary, send_teams_alert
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
    summary = executive_summary(events_df, impacted, cfg["llm"]["model"])
    digest = build_digest(events_df, impacted, summary, out_dir)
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

    stats = {"collected": len(raw), "candidates": len(candidates), "classified": len(results),
             "relevant_new": len(new_events),
             "distinct_new": len({e["cluster_id"] for e in new_events}),
             "alerts": len(alerts), "impacted_calls": len(impacted),
             "classifier": classifier.name, "digest": str(digest), "summary": summary}
    return stats
