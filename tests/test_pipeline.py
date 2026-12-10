from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from port_monitor.classify import ClaudeClassifier, HeuristicClassifier
from port_monitor.config import load_config
from port_monitor.dedupe import assign_cluster
from port_monitor.filters import Gazetteer
from port_monitor.models import Article
from port_monitor.pipeline import run


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["storage"]["sqlite_path"] = str(tmp_path / "test.db")
    return c


def art(title, text=""):
    return Article(title=title, url=f"https://x/{hash(title)}", published=datetime.now(timezone.utc),
                   source="t", text=text)


def test_filter_keeps_disruption_and_drops_noise(cfg):
    gz = Gazetteer(cfg)
    assert gz.is_candidate(art("Fire halts operations at Jebel Ali container terminal"))
    assert not gz.is_candidate(art("Hamad Port reports record container volumes"))      # no disruption
    assert not gz.is_candidate(art("Haifa startup expects delays in hiring"))            # no shipping context
    a = art("Drone attacks near Bab el-Mandeb")                                          # chokepoint = context
    assert gz.is_candidate(a) and a.matched_chokepoints == ["Bab el-Mandeb"]


def test_cluster_near_duplicates():
    first = {"uid": "a", "cluster_id": "a", "port_unlocode": "AEJEA", "chokepoint": None,
             "event_type": "accident", "title": "Jebel Ali terminal suspended after fire at container yard"}
    dup = {"uid": "b", "port_unlocode": "AEJEA", "chokepoint": None, "event_type": "accident",
           "title": "Fire halts operations at Jebel Ali container terminal"}
    other = {**dup, "uid": "c", "port_unlocode": "SAJED"}
    assert assign_cluster(dup, [first]) == "a"
    assert assign_cluster(other, [first]) == "c"


def test_claude_classifier_parses_tool_call(cfg, monkeypatch):
    payload = {"relevant": True, "port_unlocode": "AEJEA", "chokepoint": None, "event_type": "accident",
               "severity": 4, "status": "ongoing", "expected_duration_days": 2,
               "operational_impact": "Berthing halted 48h.", "summary": "Yard fire.", "confidence": 0.9}
    fake = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", input=payload)])))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    clf = ClaudeClassifier(cfg)
    clf.client = fake
    a = Gazetteer(cfg).tag(art("Fire at Jebel Ali terminal"))
    assert clf(a)["severity"] == 4


def test_demo_run_end_to_end(cfg, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stats = run(cfg, demo=True, use_llm=False, send_alerts=False)
    assert stats["candidates"] == 10 and stats["distinct_new"] == 9
    assert stats["impacted_calls"] > 0
    # second run: everything already seen
    assert run(cfg, demo=True, use_llm=False, send_alerts=False)["relevant_new"] == 0


def test_heuristic_resolved_is_low_severity(cfg):
    a = Gazetteer(cfg).tag(art("Aqaba port resumes normal operations after weekend closure"))
    assert HeuristicClassifier(cfg)(a)["severity"] == 1


def test_send_email_builds_html_message(monkeypatch):
    from unittest.mock import MagicMock, patch
    from port_monitor.report import send_email, smtp_configured
    for k, v in {"SMTP_HOST": "smtp.test", "SMTP_USER": "me@test", "SMTP_PASSWORD": "x"}.items():
        monkeypatch.setenv(k, v)
    assert smtp_configured()
    with patch("smtplib.SMTP") as smtp:
        server = MagicMock()
        smtp.return_value.__enter__.return_value = server
        send_email("<h1>hi</h1>", "Digest", ["a@test", "b@test"])
    smtp.assert_called_once_with("smtp.test", 587, timeout=30)
    server.starttls.assert_called_once()
    sent = server.send_message.call_args[0][0]
    assert sent["To"] == "a@test, b@test" and "<h1>hi</h1>" in sent.as_string()


def test_gdelt_title_only_needs_just_a_place(cfg):
    gz = Gazetteer(cfg)
    a = art("Houthi claim on vessel off Hodeidah")             # no disruption word in title
    assert not gz.is_candidate(a)
    a.query_qualified = True
    assert gz.is_candidate(a)
    b = art("Shipping rates climb")                            # still needs a place
    b.query_qualified = True
    assert not gz.is_candidate(b)


def test_gdelt_queries_include_aliases_and_themes(cfg):
    from urllib.parse import unquote_plus
    from port_monitor.ingest import gdelt_requests
    urls = " ".join(unquote_plus(u) for _, u in gdelt_requests(cfg))
    assert '"Shahid Rajaee"' in urls and '"Hudaydah"' in urls and '"Hormuz"' in urls
    assert "theme:MARITIME_INCIDENT" in urls and "maxrecords=250" in urls


def test_google_news_feeds_per_site_and_query(cfg):
    from port_monitor.ingest import rss_feeds
    gn = cfg["sources"]["google_news"]
    feeds = [f for f in rss_feeds(cfg) if f.get("google_news")]
    assert len(feeds) == (len(gn["sites"]) + 1) * len(gn["queries"]) + len(gn.get("open_web_queries", {}))
    assert any(f["name"].startswith("Open web") and "site%3A" not in f["url"] for f in feeds)


def test_official_advisories_feed_and_filter(cfg):
    from port_monitor.ingest import rss_feeds
    adv = [f for f in rss_feeds(cfg) if f["name"].startswith("Official advisories")]
    assert len(adv) == 1 and "UKMTO" in adv[0]["url"] and "site%3A" not in adv[0]["url"]
    # UKMTO itself counts as shipping context
    assert Gazetteer(cfg).is_candidate(art("UKMTO reports explosion near Hodeidah"))
