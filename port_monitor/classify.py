"""Article -> structured disruption event. Claude (tool use) or an offline heuristic fallback."""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from .config import port_lookup
from .models import ARTICLE_TYPES, EVENT_TYPES, STATUSES, Article

log = logging.getLogger(__name__)

SEVERITY_RUBRIC = """Severity scale (impact on container vessel operations):
1 = informational / resolved, no expected impact
2 = minor: delays under 24h, localized (fog, short inspections)
3 = moderate: 1-3 day delays, partial suspension, berth/yard congestion, short strike
4 = major: port or main terminal closed, chokepoint transits disrupted, rerouting likely
5 = critical: attacks on merchant ships, prolonged closure or chokepoint effectively shut"""

TOOL = {
    "name": "record_disruption",
    "description": "Record the structured assessment of one news article.",
    "input_schema": {
        "type": "object",
        "properties": {
            "article_type": {"type": "string", "enum": ARTICLE_TYPES,
                             "description": "news = reports a concrete event; official_advisory = UKMTO/MARAD/"
                                            "authority notice; analysis = background/explainer/outlook with no new "
                                            "event; opinion = op-ed, editorial, column, commentary, letter."},
            "relevant": {"type": "boolean",
                         "description": "True only if the article reports an actual or expected disruption "
                                        "affecting a Middle East port or maritime chokepoint."},
            "port_unlocode": {"type": ["string", "null"], "description": "Primary affected port, from the candidate list."},
            "chokepoint": {"type": ["string", "null"], "description": "Affected chokepoint, from the candidate list."},
            "event_type": {"type": "string", "enum": EVENT_TYPES},
            "severity": {"type": "integer", "minimum": 1, "maximum": 5},
            "status": {"type": "string", "enum": STATUSES},
            "expected_duration_days": {"type": ["integer", "null"]},
            "operational_impact": {"type": "string",
                                   "description": "One sentence: concrete impact on vessel calls, berthing, transits."},
            "summary": {"type": "string", "description": "Neutral one-sentence summary of the event."},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["article_type", "relevant", "port_unlocode", "chokepoint", "event_type", "severity", "status",
                     "expected_duration_days", "operational_impact", "summary", "confidence"],
    },
}

SYSTEM = f"""You are a maritime operations risk analyst for a global container shipping line.
Assess news articles for disruptions at Middle East ports and chokepoints that could affect
cargo vessels: berthing delays, closures, transit risk, rerouting, cargo handling.
Business news (volumes, investments, appointments) is NOT a disruption -> relevant=false.
Opinion pieces (op-eds, editorials, columns, commentary, letters) -> article_type=opinion, relevant=false.
Analysis/explainers that only discuss background, risks or forecasts without reporting a new concrete
event -> article_type=analysis, relevant=false. Judge by the writing, not just the headline: first-person
argument, "should"/"must" recommendations and an author's view mean opinion.
Use only facts in the article; do not speculate beyond it.
{SEVERITY_RUBRIC}
Always answer by calling the record_disruption tool."""


class ClaudeClassifier:
    name = "claude"

    def __init__(self, cfg: dict):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = cfg["llm"]["model"]
        self.ports = port_lookup(cfg)

    def __call__(self, a: Article) -> dict:
        cands = [f"{c} = {self.ports[c]['name']} ({self.ports[c]['country']})" for c in a.matched_ports]
        prompt = (f"Candidate ports: {', '.join(cands) or 'none'}\n"
                  f"Candidate chokepoints: {', '.join(a.matched_chokepoints) or 'none'}\n"
                  f"Published: {a.published:%Y-%m-%d %H:%M} UTC | Source: {a.source}\n\n"
                  f"TITLE: {a.title}\n\nTEXT:\n{a.text[:5000] or '(title only)'}")
        msg = self.client.messages.create(
            model=self.model, max_tokens=600, system=SYSTEM, tools=[TOOL],
            tool_choice={"type": "tool", "name": "record_disruption"},
            messages=[{"role": "user", "content": prompt}],
        )
        block = next(b for b in msg.content if b.type == "tool_use")
        return dict(block.input)


class HeuristicClassifier:
    """Offline fallback so the demo runs without an API key. Rule-based, deliberately simple."""
    name = "heuristic"
    RULES = [  # (keywords, event_type, base severity) - first match wins, most specific first
        ({"attack", "attacks", "attacked", "missile", "drone", "drones", "seized", "seizure", "blockade"}, "security", 5),
        ({"jamming", "interference"}, "security", 3),
        ({"cyclone", "storm", "sandstorm", "shamal", "flood"}, "weather", 4),
        ({"fog"}, "weather", 2),
        ({"fire", "explosion", "collision", "grounding", "grounded"}, "accident", 4),
        ({"cyberattack", "outage"}, "cyber", 4),
        ({"strike", "strikes", "protest", "dockworkers"}, "labour_strike", 3),
        ({"closure", "closed", "suspended", "halt", "halted", "shutdown"}, "closure", 4),
        ({"congestion", "congested", "backlog", "waiting"}, "congestion", 3),
        ({"inspection", "customs", "sanctions", "rules"}, "regulatory", 2),
    ]

    def __init__(self, cfg: dict):
        self.ports = port_lookup(cfg)

    def __call__(self, a: Article) -> dict:
        kw = set(a.matched_keywords) | set(a.title.lower().split())
        event_type, severity = "other", 2
        for words, etype, sev in self.RULES:
            if kw & words:
                event_type, severity = etype, sev
                break
        status = "resolved" if "resumes" in kw else ("expected" if {"warning", "prepares"} & kw else "ongoing")
        if status == "resolved":
            severity = 1
        port = a.matched_ports[0] if a.matched_ports else None
        where = self.ports[port]["name"] if port else (a.matched_chokepoints[0] if a.matched_chokepoints else "area")
        return {
            "article_type": "news", "relevant": True, "port_unlocode": port,
            "chokepoint": a.matched_chokepoints[0] if a.matched_chokepoints else None,
            "event_type": event_type, "severity": severity, "status": status,
            "expected_duration_days": None,
            "operational_impact": f"Possible {event_type.replace('_', ' ')} impact on vessel operations at {where}.",
            "summary": a.title, "confidence": 0.4,
        }


def get_classifier(cfg: dict, use_llm: bool = True):
    if use_llm and os.getenv("ANTHROPIC_API_KEY"):
        return ClaudeClassifier(cfg)
    if use_llm:
        log.warning("ANTHROPIC_API_KEY not set - using heuristic classifier")
    return HeuristicClassifier(cfg)


def classify_all(articles: list[Article], classifier, max_workers: int = 4,
                 progress: Callable[[int, int, str], None] | None = None) -> list[tuple[Article, dict]]:
    """Results keep the input order. progress(done, total, title) runs on the calling thread
    (Streamlit can only update the page from there), once per finished article."""
    def safe(a: Article):
        try:
            return a, classifier(a)
        except Exception as e:
            log.error("classification failed for %s: %s", a.url, e)
            return a, None

    workers = max_workers if isinstance(classifier, ClaudeClassifier) else 1
    results: list = [None] * len(articles)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(safe, a): i for i, a in enumerate(articles)}
        for done, fut in enumerate(as_completed(futures), 1):
            results[futures[fut]] = fut.result()
            if progress:
                progress(done, len(articles), fut.result()[0].title)
    return [(a, r) for a, r in results if r is not None]
