"""Cheap deterministic pre-filter: only geo + shipping + disruption matches reach the LLM."""
from __future__ import annotations

import re

from .models import Article


def _pattern(terms: list[str]) -> re.Pattern:
    terms = sorted({t for t in terms if t}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)


class Gazetteer:
    def __init__(self, cfg: dict):
        self.ports = [(p["unlocode"], _pattern([p["name"], *p.get("aliases", [])])) for p in cfg["ports"]]
        self.chokepoints = [(c["name"], _pattern([c["name"], *c.get("aliases", [])])) for c in cfg["chokepoints"]]
        self.context = _pattern(cfg["context_keywords"])
        self.disruption = _pattern(cfg["disruption_keywords"])

    def tag(self, a: Article) -> Article:
        blob = f"{a.title}\n{a.text}"
        a.matched_ports = [code for code, pat in self.ports if pat.search(blob)]
        a.matched_chokepoints = [name for name, pat in self.chokepoints if pat.search(blob)]
        a.matched_keywords = sorted({m.lower() for m in self.disruption.findall(blob)})
        return a

    def is_candidate(self, a: Article) -> bool:
        self.tag(a)
        blob = f"{a.title}\n{a.text}"
        has_place = bool(a.matched_ports or a.matched_chokepoints)
        if a.query_qualified:  # e.g. GDELT: title only, context/disruption checked by the query
            return has_place
        # a chokepoint mention is already a shipping context
        has_context = bool(a.matched_chokepoints) or bool(self.context.search(blob))
        return has_place and has_context and bool(a.matched_keywords)


def prefilter(articles: list[Article], cfg: dict) -> list[Article]:
    gz = Gazetteer(cfg)
    return [a for a in articles if a.title and gz.is_candidate(a)]
