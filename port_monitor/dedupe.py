"""Duplicate handling: exact (URL hash) and near-duplicate (same place + similar title)."""
from __future__ import annotations

import re

from .models import Article

_STOP = {"the", "a", "an", "at", "in", "on", "of", "to", "for", "after", "as", "and", "port", "from", "by", "with"}


def tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in _STOP and len(w) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def drop_seen(articles: list[Article], seen_uids: set[str]) -> list[Article]:
    out, batch = [], set()
    for a in articles:
        if a.uid in seen_uids or a.uid in batch:
            continue
        batch.add(a.uid)
        out.append(a)
    return out


def assign_cluster(event: dict, recent: list[dict], threshold: float = 0.3) -> str:
    """Return cluster_id of a matching recent event (same place + type + similar title), else own uid."""
    place = event.get("port_unlocode") or event.get("chokepoint")
    t = tokens(event["title"])
    for r in recent:
        same_place = place and place == (r.get("port_unlocode") or r.get("chokepoint"))
        if same_place and r["event_type"] == event["event_type"] and jaccard(t, tokens(r["title"])) >= threshold:
            return r["cluster_id"]
    return event["uid"]
