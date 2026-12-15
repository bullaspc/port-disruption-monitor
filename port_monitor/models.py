from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Article:
    title: str
    url: str
    published: datetime            # timezone-aware UTC
    source: str
    text: str = ""
    matched_ports: list[str] = field(default_factory=list)        # UN/LOCODEs
    matched_chokepoints: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    query_qualified: bool = False  # source query already required shipping context + disruption
    sections: list[str] = field(default_factory=list)  # RSS categories/tags (used to spot opinion pieces)

    @property
    def uid(self) -> str:
        return hashlib.sha1(self.url.strip().lower().encode()).hexdigest()[:16]


EVENT_TYPES = ["security", "weather", "labour_strike", "congestion", "closure",
               "accident", "regulatory", "cyber", "other"]
STATUSES = ["ongoing", "expected", "resolved", "unclear"]
ARTICLE_TYPES = ["news", "official_advisory", "analysis", "opinion"]
