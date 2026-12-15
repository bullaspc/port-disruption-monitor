"""Duplicate handling.

1. Exact: URL hash (drop_seen) - an article is classified once.
2. Event level, when an event is saved (resolve): the new event is compared with recent events, grouped
   by cluster. Candidates are found cheaply (shared place, similar title/summary), then a reasoning step
   decides one of:
     duplicate - same incident, nothing materially new        -> joins that cluster (no new alert)
     update    - same incident, material new development       -> own cluster, linked via related_cluster
                 (escalation, resolution, new closure, casualties, changed duration)
     new       - a different incident                          -> own cluster
   The reasoning step is Claude (DedupeJudge) when available, else a rule-based judge.
"""
from __future__ import annotations

import logging
import re
from typing import Callable

from .models import Article

log = logging.getLogger(__name__)

_STOP = {"the", "a", "an", "at", "in", "on", "of", "to", "for", "after", "as", "and", "port", "from", "by",
         "with", "is", "are", "was", "were", "be", "has", "have", "its", "it", "this", "that", "amid", "over",
         "into", "near", "says", "said", "report", "reports", "new", "news", "update", "latest"}

# event types that often describe the same incident (an attack that closes a terminal, a storm that halts a port)
_RELATED_TYPES = [{"security", "closure", "accident"}, {"weather", "closure"}, {"labour_strike", "closure"},
                  {"congestion", "closure"}, {"cyber", "closure"}, {"accident", "closure"}]

DECISIONS = ("duplicate", "update", "new")


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP and len(w) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def normalize_title(title: str) -> str:
    """Lowercase, outlet suffix (' - Reuters', ' | Splash247') removed, punctuation collapsed."""
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())  # noqa: E731
    head = re.split(r"\s[|–—-]\s(?=[^|–—-]{2,40}$)", title or "")[0]
    # strip only a short tail after a long headline, so "Jebel Ali - fire halts berths" stays whole
    keep = head if len(words(head)) >= 6 and len(words(title)) - len(words(head)) <= 4 else (title or "")
    return " ".join(words(keep))


def drop_seen(articles: list[Article], seen_uids: set[str]) -> list[Article]:
    out, batch = [], set()
    for a in articles:
        if a.uid in seen_uids or a.uid in batch:
            continue
        batch.add(a.uid)
        out.append(a)
    return out


def _places(e: dict) -> set[str]:
    return {p for p in (e.get("port_unlocode"), e.get("chokepoint")) if p}


def _types_compatible(a: str, b: str) -> bool:
    return a == b or "other" in (a, b) or any(a in g and b in g for g in _RELATED_TYPES)


def similarity(a: dict, b: dict) -> float:
    """Best of title-vs-title and (title + summary) overlap."""
    t = jaccard(tokens(a["title"]), tokens(b["title"]))
    full = jaccard(tokens(f"{a['title']} {a.get('summary', '')}"), tokens(f"{b['title']} {b.get('summary', '')}"))
    return max(t, full)


def find_candidates(event: dict, recent: list[dict], max_candidates: int = 5,
                    min_similarity: float = 0.15, cross_place_similarity: float = 0.5) -> list[dict]:
    """Recent clusters that could be the same incident, best first. One entry per cluster:
    its leader row plus 'score', 'same_place', 'same_type', 'exact_title'."""
    place, norm = _places(event), normalize_title(event["title"])
    best: dict[str, dict] = {}
    leaders = {r["cluster_id"]: r for r in recent if r["cluster_id"] == r["uid"]}
    for r in recent:
        if r["uid"] == event["uid"]:
            continue
        exact = bool(norm) and normalize_title(r["title"]) == norm
        score = 1.0 if exact else similarity(event, r)
        same_place = bool(place & _places(r)) or (not place and not _places(r))
        if not exact and score < (min_similarity if same_place else cross_place_similarity):
            continue
        cid = r["cluster_id"]
        if cid not in best or score > best[cid]["score"]:
            best[cid] = {**leaders.get(cid, r), "cluster_id": cid, "score": round(score, 3),
                         "same_place": same_place, "exact_title": exact,
                         "same_type": _types_compatible(event["event_type"], r["event_type"])}
    return sorted(best.values(), key=lambda c: c["score"], reverse=True)[:max_candidates]


def rule_judge(event: dict, candidates: list[dict], threshold: float = 0.3) -> dict:
    """Offline reasoning step. Same place + compatible type + similar wording = same incident;
    then a status flip (e.g. to resolved) or a severity jump of 2+ makes it an update."""
    for c in candidates:
        if c["exact_title"]:
            return {"decision": "duplicate", "cluster_id": c["cluster_id"],
                    "reason": "Same headline as an earlier article (syndicated copy)."}
        if c["same_place"] and c["same_type"] and c["score"] >= threshold:
            changed = []
            if event["status"] != c["status"] and "resolved" in (event["status"], c["status"]):
                changed.append(f"status {c['status']} -> {event['status']}")
            if abs(int(event["severity"]) - int(c["severity"])) >= 2:
                changed.append(f"severity S{c['severity']} -> S{event['severity']}")
            if changed:
                return {"decision": "update", "cluster_id": c["cluster_id"],
                        "reason": "Same incident, material change: " + ", ".join(changed) + "."}
            return {"decision": "duplicate", "cluster_id": c["cluster_id"],
                    "reason": f"Same place and event type, similar wording (similarity {c['score']:.2f})."}
    return {"decision": "new", "cluster_id": None,
            "reason": "No recent event at this place with similar content." if not candidates else
                      f"Closest recent event differs (similarity {candidates[0]['score']:.2f})."}


DEDUPE_TOOL = {
    "name": "record_dedupe_decision",
    "description": "Record whether the NEW event is a duplicate, an update, or a new incident.",
    "input_schema": {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string",
                          "description": "2-3 sentences comparing who/what/where/when of the NEW event with the "
                                         "closest candidate, before deciding."},
            "decision": {"type": "string", "enum": list(DECISIONS)},
            "cluster_id": {"type": ["string", "null"],
                           "description": "cluster_id of the matching candidate for duplicate/update, else null."},
        },
        "required": ["reasoning", "decision", "cluster_id"],
    },
}

DEDUPE_SYSTEM = """You de-duplicate a maritime disruption feed for a shipping operations team.
Many outlets report the same incident with different wording, and follow-up stories repeat old facts.
Decide whether the NEW event is:
- duplicate: the same real-world incident as a candidate (same place, same cause, overlapping time) and it
  adds nothing operationally material. Different wording, outlet, numbers rounded differently, or a
  slightly different event_type label are still duplicates.
- update: the same incident as a candidate, but with a material development: it is resolved / operations
  resumed, it escalated (new attack, wider closure, more ships affected), casualties, a new expected
  duration, or an official advisory changing guidance.
- new: a different incident (a different attack/vessel/date, a different port, or an unrelated cause),
  even if at the same place.
Think step by step in `reasoning` first. Always answer by calling record_dedupe_decision."""


def _fmt(e: dict) -> str:
    place = " / ".join(x for x in (e.get("port_name") or e.get("port_unlocode"), e.get("chokepoint")) if x) or "n/a"
    return (f"published {str(e.get('published', ''))[:16]} | place {place} | type {e['event_type']} | "
            f"S{e['severity']} {e['status']}\n  title: {e['title']}\n  summary: {e.get('summary', '')}")


class DedupeJudge:
    """Claude reasoning step; falls back to the rule judge on any error."""
    name = "claude"

    def __init__(self, model: str, client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client, self.model = client, model

    def __call__(self, event: dict, candidates: list[dict]) -> dict:
        prompt = "NEW event:\n" + _fmt(event) + "\n\nCandidates (recent events):\n" + "\n".join(
            f"[cluster_id={c['cluster_id']}] (similarity {c['score']:.2f})\n" + _fmt(c) for c in candidates)
        try:
            msg = self.client.messages.create(
                model=self.model, max_tokens=400, system=DEDUPE_SYSTEM, tools=[DEDUPE_TOOL],
                tool_choice={"type": "tool", "name": "record_dedupe_decision"},
                messages=[{"role": "user", "content": prompt}])
            out = dict(next(b for b in msg.content if b.type == "tool_use").input)
        except Exception as e:  # noqa: BLE001  never lose an event over the dedupe call
            log.warning("dedupe judge failed for %s: %s - using rules", event["uid"], e)
            return rule_judge(event, candidates)
        ids = {c["cluster_id"] for c in candidates}
        decision = out.get("decision") if out.get("decision") in DECISIONS else "new"
        cid = out.get("cluster_id")
        if decision != "new" and cid not in ids:
            cid = candidates[0]["cluster_id"]  # model named no valid candidate: take the closest
        return {"decision": decision, "cluster_id": cid if decision != "new" else None,
                "reason": str(out.get("reasoning", "")).strip()}


Judge = Callable[[dict, list[dict]], dict]


def resolve(event: dict, recent: list[dict], judge: Judge | None = None, **cand_kw) -> dict:
    """Fill event['cluster_id'], 'dedupe_decision', 'related_cluster', 'dedupe_reason'."""
    judge = judge or rule_judge
    cands = find_candidates(event, recent, **cand_kw)
    if not cands:
        res = {"decision": "new", "cluster_id": None, "reason": "No similar recent event."}
    elif cands[0]["exact_title"]:
        res = rule_judge(event, cands)  # syndicated copy: no need to ask the model
    else:
        res = judge(event, cands)
    event["dedupe_decision"] = res["decision"]
    event["dedupe_reason"] = res["reason"]
    event["cluster_id"] = res["cluster_id"] if res["decision"] == "duplicate" else event["uid"]
    event["related_cluster"] = res["cluster_id"] if res["decision"] == "update" else None
    return event


def assign_cluster(event: dict, recent: list[dict], threshold: float = 0.3) -> str:
    """Rule-based cluster id (kept for callers/tests): matching recent cluster, else the event's own uid."""
    ev = {"summary": "", "status": "ongoing", "severity": 3, **event}
    rec = [{"summary": "", "status": "ongoing", "severity": 3, **r} for r in recent]
    res = rule_judge(ev, find_candidates(ev, rec), threshold)
    return res["cluster_id"] if res["decision"] == "duplicate" else event["uid"]
