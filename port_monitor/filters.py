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
        if a.query_qualified:  # GDELT/UKMTO: context/disruption guaranteed by the source
            return has_place
        # a chokepoint mention is already a shipping context
        has_context = bool(a.matched_chokepoints) or bool(self.context.search(blob))
        return has_place and has_context and bool(a.matched_keywords)


class OpinionFilter:
    """Op-eds, editorials, columns, letters, podcasts: commentary, not reports of a disruption."""

    def __init__(self, cfg: dict):
        oc = cfg.get("opinion_filter") or {}
        self.enabled = oc.get("enabled", True)
        comp = lambda key: [re.compile(p, re.IGNORECASE) for p in oc.get(key, [])]  # noqa: E731
        self.url, self.title, self.section = comp("url"), comp("title"), comp("section")

    def reason(self, a: Article) -> str | None:
        """Why the article looks like opinion, or None."""
        if not self.enabled:
            return None
        for pats, field_, values in ((self.url, "url", [a.url]), (self.title, "title", [a.title]),
                                     (self.section, "section", [s.strip() for s in a.sections])):
            for v in values:
                if any(p.search(v or "") for p in pats):
                    return f"{field_}: {v}"
        return None


def drop_opinion(articles: list[Article], cfg: dict) -> tuple[list[Article], list[tuple[Article, str]]]:
    """(kept, [(dropped article, reason)])."""
    f = OpinionFilter(cfg)
    kept, dropped = [], []
    for a in articles:
        r = f.reason(a)
        (dropped.append((a, r)) if r else kept.append(a))
    return kept, dropped


def prefilter(articles: list[Article], cfg: dict) -> list[Article]:
    gz = Gazetteer(cfg)
    return [a for a in articles if a.title and gz.is_candidate(a)]
