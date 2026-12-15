"""Persistence: SQLite (default, zero setup) and optional BigQuery."""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = ["uid", "cluster_id", "detected_at", "published", "source", "title", "url",
           "relevant", "port_unlocode", "port_name", "country", "chokepoint", "event_type",
           "severity", "status", "expected_duration_days", "operational_impact", "summary",
           "confidence", "classifier", "alerted",
           "article_type", "dedupe_decision", "related_cluster", "dedupe_reason"]

# columns added after the first release: created on old databases at startup
_ADDED = {"article_type": "TEXT", "dedupe_decision": "TEXT", "related_cluster": "TEXT", "dedupe_reason": "TEXT"}

DDL = """CREATE TABLE IF NOT EXISTS events (
    uid TEXT PRIMARY KEY, cluster_id TEXT, detected_at TEXT, published TEXT, source TEXT,
    title TEXT, url TEXT, relevant INTEGER, port_unlocode TEXT, port_name TEXT, country TEXT,
    chokepoint TEXT, event_type TEXT, severity INTEGER, status TEXT, expected_duration_days INTEGER,
    operational_impact TEXT, summary TEXT, confidence REAL, classifier TEXT, alerted INTEGER DEFAULT 0,
    article_type TEXT, dedupe_decision TEXT, related_cluster TEXT, dedupe_reason TEXT
)"""


class Store:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path)
        self.con.row_factory = sqlite3.Row
        self.con.execute(DDL)
        have = {r[1] for r in self.con.execute("PRAGMA table_info(events)")}
        for col, typ in _ADDED.items():
            if col not in have:
                self.con.execute(f"ALTER TABLE events ADD COLUMN {col} {typ}")
        self.con.execute("CREATE TABLE IF NOT EXISTS sent_alerts (key TEXT PRIMARY KEY, sent_at TEXT)")

    def seen_uids(self) -> set[str]:
        return {r[0] for r in self.con.execute("SELECT uid FROM events")}

    def recent_relevant(self, hours: int) -> list[dict]:
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        rows = self.con.execute("SELECT * FROM events WHERE relevant=1 AND published>=? ORDER BY published",
                                (since,))
        return [dict(r) for r in rows]

    def insert(self, event: dict) -> None:
        vals = [event.get(c) for c in COLUMNS]
        self.con.execute(f"INSERT OR IGNORE INTO events ({','.join(COLUMNS)}) "
                         f"VALUES ({','.join('?' * len(COLUMNS))})", vals)
        self.con.commit()

    def mark_alerted(self, uids: list[str]) -> None:
        self.con.executemany("UPDATE events SET alerted=1 WHERE uid=?", [(u,) for u in uids])
        self.con.commit()

    def alert_sent(self, key: str) -> bool:
        """Cyclone / weather Teams alerts already posted (keys are prefixed 'tc:' / 'wx:')."""
        return self.con.execute("SELECT 1 FROM sent_alerts WHERE key=?", (key,)).fetchone() is not None

    def mark_alert_sent(self, key: str) -> None:
        self.con.execute("INSERT OR IGNORE INTO sent_alerts VALUES (?, ?)",
                         (key, datetime.now(timezone.utc).isoformat()))
        self.con.commit()

    def events_df(self, days: int = 7, relevant_only: bool = True) -> pd.DataFrame:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        q = "SELECT * FROM events WHERE published>=?" + (" AND relevant=1" if relevant_only else "")
        df = pd.read_sql_query(q + " ORDER BY severity DESC, published DESC", self.con, params=(since,))
        for c in ("published", "detected_at"):
            df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
        return df


def write_bigquery(events: list[dict], table: str) -> None:
    """Append events to BigQuery (needs google-cloud-bigquery + default credentials)."""
    if not events:
        return
    from google.cloud import bigquery
    client = bigquery.Client()
    job_cfg = bigquery.LoadJobConfig(
        write_disposition="WRITE_APPEND", autodetect=True,
        schema_update_options=[bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION])  # new dedupe columns
    client.load_table_from_json(events, table, job_config=job_cfg).result()
    log.info("BigQuery: appended %d rows to %s", len(events), table)
