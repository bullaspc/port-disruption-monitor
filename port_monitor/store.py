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
           "article_type", "dedupe_decision", "related_cluster", "dedupe_reason", "closed_by"]

# columns added after the first release: created on old databases at startup
_ADDED = {"article_type": "TEXT", "dedupe_decision": "TEXT", "related_cluster": "TEXT", "dedupe_reason": "TEXT",
          "closed_by": "TEXT"}

DDL = """CREATE TABLE IF NOT EXISTS events (
    uid TEXT PRIMARY KEY, cluster_id TEXT, detected_at TEXT, published TEXT, source TEXT,
    title TEXT, url TEXT, relevant INTEGER, port_unlocode TEXT, port_name TEXT, country TEXT,
    chokepoint TEXT, event_type TEXT, severity INTEGER, status TEXT, expected_duration_days INTEGER,
    operational_impact TEXT, summary TEXT, confidence REAL, classifier TEXT, alerted INTEGER DEFAULT 0,
    article_type TEXT, dedupe_decision TEXT, related_cluster TEXT, dedupe_reason TEXT, closed_by TEXT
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
        from .ais import COLUMNS as AIS_COLUMNS
        self.con.execute(f"CREATE TABLE IF NOT EXISTS ais_snapshots ({', '.join(AIS_COLUMNS)})")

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

    def close_cluster(self, cluster_id: str, by_uid: str) -> int:
        """A 'resumed/resolved' update closes the event it updates: every row of that cluster becomes
        status=resolved, with closed_by = the update's uid. Returns rows changed."""
        cur = self.con.execute("UPDATE events SET status='resolved', closed_by=? "
                               "WHERE cluster_id=? AND status!='resolved'", (by_uid, cluster_id))
        self.con.commit()
        return cur.rowcount

    def save_ais(self, snap: pd.DataFrame, keep_days: int = 30) -> None:
        """Append an AIS snapshot; drop snapshots older than keep_days."""
        from .ais import COLUMNS as AIS_COLUMNS
        if snap is not None and not snap.empty:
            snap[AIS_COLUMNS].astype(object).where(snap[AIS_COLUMNS].notna(), None).to_sql(
                "ais_snapshots", self.con, if_exists="append", index=False)
        since = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
        self.con.execute("DELETE FROM ais_snapshots WHERE snapshot_at < ?", (since,))
        self.con.commit()

    def latest_ais(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM ais_snapshots WHERE snapshot_at = "
                                 "(SELECT MAX(snapshot_at) FROM ais_snapshots)", self.con)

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


def close_bigquery(closures: dict[str, str], table: str) -> None:
    """Mirror close_cluster in BigQuery: {cluster_id: closing uid}. Best effort (logged on failure)."""
    if not closures:
        return
    try:
        from google.cloud import bigquery
        client = bigquery.Client()
        for cid, by in closures.items():
            client.query(
                f"UPDATE `{table}` SET status = 'resolved', closed_by = @by "
                "WHERE cluster_id = @cid AND status != 'resolved'",
                job_config=bigquery.QueryJobConfig(query_parameters=[
                    bigquery.ScalarQueryParameter("by", "STRING", by),
                    bigquery.ScalarQueryParameter("cid", "STRING", cid)])).result()
    except Exception as e:  # noqa: BLE001  e.g. closed_by column not created yet, or rows in streaming buffer
        log.warning("BigQuery: could not close %d event(s): %s", len(closures), e)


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
