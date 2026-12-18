from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from port_monitor.classify import ClaudeClassifier, HeuristicClassifier
from port_monitor.config import load_config
from port_monitor.dedupe import assign_cluster
from port_monitor.filters import Gazetteer
from port_monitor.models import Article
from port_monitor.pipeline import run


@pytest.fixture
def cfg(tmp_path):
    c = load_config(use_overrides=False)   # ignore Sources admin settings saved on this machine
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


UKMTO_ROW = {  # shape of https://sccd.royalnavy.mod.uk/api/ukmto/all
    "incidentIssuer": "UKMTO", "incidentNumber": 1, "sitecoreId": "68dea391-d20c-485f-9f86-e290c118f993",
    "utcDateCreated": "2026-02-03T11:16:51Z", "utcDateOfIncident": "2026-02-03T11:11:00Z",
    "pinColour": "Yellow", "incidentTypeName": "Suspicious Activity", "incidentTypeLevel": 1,
    "locationLatitude": 26.6, "locationLongitude": 56.516666666666666, "region": "IO",
    "place": "Strait of Hormuz", "vesselName": ".", "vesselType": "Tanker ",
    "otherDetails": "UKMTO ADVISORY 001-26- SUSPICIOUS ACTIVITY\r\nReport Date: 03 Feb 2026",
    "pdf": "https://www.ukmto.org/-/media/ukmto/products/20260203-ukmto-_advisory_001.pdf",
    "reportingArea": "UKMTO VRA",
}


def test_ukmto_parse_and_filter(cfg):
    from port_monitor.ingest import parse_ukmto
    since = datetime(2026, 2, 1, tzinfo=timezone.utc)
    far = {**UKMTO_ROW, "sitecoreId": "x", "pdf": None, "place": "Gulf of Guinea",
           "locationLatitude": 3.0, "locationLongitude": 5.0}
    old = {**UKMTO_ROW, "utcDateCreated": "2026-01-01T00:00:00Z"}
    arts = parse_ukmto([UKMTO_ROW, far, old], cfg, since)
    assert len(arts) == 2                                   # 'old' is before the look-back
    a = arts[0]
    assert a.title == "UKMTO Suspicious Activity: Tanker near Strait of Hormuz"
    assert a.url.endswith(".pdf") and a.source == "UKMTO" and "ADVISORY 001-26" in a.text
    gz = Gazetteer(cfg)
    assert gz.is_candidate(a) and a.matched_chokepoints == ["Strait of Hormuz"]
    assert not gz.is_candidate(arts[1])                     # outside the monitored region


def test_ukmto_blocked_is_logged_not_fatal(cfg, monkeypatch):
    import requests
    from port_monitor import ingest
    resp = requests.Response(); resp.status_code = 403
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: resp)
    log = []
    assert ingest.fetch_ukmto(cfg, datetime.now(timezone.utc), log) == []
    assert log[0]["status"] == "HTTP 403" and log[0]["type"] == "Official"


# ---------------------------------------------------------------- weather & cyclones
class _Resp:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


def test_port_weather_risk_levels(monkeypatch):
    from port_monitor import weather

    calm = {"time": "t", "temperature_2m": 24, "weather_code": 0, "wind_speed_10m": 8,
            "wind_gusts_10m": 12, "wind_direction_10m": 300, "visibility": 20000}
    gale = {**calm, "wind_speed_10m": 36, "wind_gusts_10m": 45}
    dust = {**calm, "weather_code": 3, "visibility": 1500}

    def fake_get(url, **kw):
        if "marine" in url:
            return _Resp([{"current": {"wave_height": h}} for h in (0.5, 4.0, None)])
        return _Resp([{"current": c} for c in (calm, gale, dust)])

    monkeypatch.setattr(weather.requests, "get", fake_get)
    places = [{"name": n, "lat": 25, "lon": 55} for n in ("A", "B", "C")]
    df = weather.fetch_port_weather(places)
    assert df["risk"].tolist() == ["ok", "warning", "watch"]
    assert df.loc[2, "visibility_km"] == 1.5


def test_cyclones_keep_current_storms_with_nearest_port(monkeypatch):
    from port_monitor import weather

    def storm(name, current, lon, lat):
        return {"geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {"eventname": name, "eventid": 1, "episodeid": 2, "iscurrent": current,
                               "alertlevel": "Orange", "severitydata": {"severity": 185.2,
                                                                         "severitytext": "Category 3"}}}

    monkeypatch.setattr(weather.requests, "get", lambda url, **kw: _Resp({"features": [
        storm("OLD-26", "false", 60, 15), storm("SHAHEEN-26", "true", 58.5, 20.0)]}))
    tc = weather.fetch_cyclones([{"name": "Duqm", "lat": 19.667, "lon": 57.7},
                                 {"name": "Jeddah", "lat": 21.467, "lon": 39.167}])
    assert tc["name"].tolist() == ["SHAHEEN-26"]
    assert tc.iloc[0]["nearest"] == "Duqm" and tc.iloc[0]["distance_km"] < 100
    assert tc.iloc[0]["wind_kn"] == 100


def _storm_df(alert="Orange", lat=18.5, lon=58.5):
    import pandas as pd
    return pd.DataFrame([{"name": "SHAHEEN-26", "eventid": 7, "episodeid": 1, "lat": lat, "lon": lon,
                          "alert": alert, "wind_kmh": 185, "wind_kn": 100, "category": "Category 3",
                          "nearest": "Duqm", "distance_km": 150, "updated": "t",
                          "report": "https://www.gdacs.org/report"}])


def test_cyclone_digest_and_teams_dedup(cfg, monkeypatch):
    from port_monitor import pipeline, weather

    level = {"alert": "Orange"}
    monkeypatch.setattr(weather, "fetch_cyclones", lambda places: _storm_df(level["alert"]))
    cards = []
    monkeypatch.setattr(pipeline, "send_cyclone_alert", lambda storm, url, exp="": cards.append((storm, exp)) or True)
    monkeypatch.setattr(pipeline, "send_teams_alert", lambda *a, **k: True)
    monkeypatch.setenv(cfg["alerts"]["teams_webhook_env"], "https://example.invalid/hook")

    def live_run():  # demo news (offline) but with the cyclone step switched on
        orig = pipeline._cyclones
        monkeypatch.setattr(pipeline, "_cyclones", lambda c, s, h, demo: orig(c, s, h, False))
        return run(cfg, demo=True, use_llm=False)

    stats = live_run()
    assert stats["cyclones_near_ports"] == 1 and stats["cyclone_alerts"] == 1
    storm, exposure = cards[0]
    assert storm["nearest"] == "Duqm" and "Duqm" in [p["name"] for p in storm["ports_in_range"]]
    html_doc = open(stats["digest"], encoding="utf-8").read()
    assert "Tropical cyclones near monitored ports" in html_doc and "SHAHEEN-26" in html_doc
    assert "SHAHEEN-26" in stats["summary"]

    assert live_run()["cyclone_alerts"] == 0        # same storm, same level: no repeat
    level["alert"] = "Red"
    assert live_run()["cyclone_alerts"] == 1        # escalation: alert again


def test_cyclone_feed_down_keeps_run_going(cfg, monkeypatch):
    from port_monitor import pipeline, weather

    def boom(places):
        raise TimeoutError("GDACS timed out")
    monkeypatch.setattr(weather, "fetch_cyclones", boom)
    storms, calls, note = pipeline._cyclones(cfg, None, 10, demo=False)
    assert storms is None and "unavailable" in note


def test_weather_emoji():
    from port_monitor.weather import weather_emoji
    assert weather_emoji(0) == "☀️" and weather_emoji(95) == "⛈️" and weather_emoji(63) == "🌧️"
    assert weather_emoji(0, visibility_km=1.0) == "🌫️"      # clear sky but dust/haze
    assert weather_emoji(None) == "❔"


def _wx_df():
    import pandas as pd
    from port_monitor import weather
    rows = [
        {"name": "Jebel Ali", "unlocode": "AEJEA", "lat": 25.0, "lon": 55.1, "conditions": "Clear",
         "weather_code": 0, "temp_c": 31.0, "wind_kn": 38.0, "gust_kn": 47.0, "wind_dir": 320,
         "wave_m": 2.6, "visibility_km": 4.0, "observed": "t"},                     # warning (shamal)
        {"name": "Dammam", "unlocode": "SADMM", "lat": 26.5, "lon": 50.2, "conditions": "Overcast",
         "weather_code": 3, "temp_c": 22.0, "wind_kn": 10.0, "gust_kn": 14.0, "wind_dir": 0,
         "wave_m": 0.4, "visibility_km": 1.2, "observed": "t"},                     # watch (dust)
        {"name": "Jeddah", "unlocode": "SAJED", "lat": 21.5, "lon": 39.2, "conditions": "Clear",
         "weather_code": 0, "temp_c": 29.0, "wind_kn": 8.0, "gust_kn": 12.0, "wind_dir": 0,
         "wave_m": 0.5, "visibility_km": 20.0, "observed": "t"},                    # ok
    ]
    df = pd.DataFrame(rows)
    df["risk"] = df.apply(lambda r: weather.weather_risk(r, weather.DEFAULT_THRESHOLDS), axis=1)
    df["emoji"] = [weather.weather_emoji(c, v) for c, v in zip(df["weather_code"], df["visibility_km"])]
    return df


def test_weather_alerts_reasons():
    from port_monitor.weather import weather_alerts
    a = weather_alerts(_wx_df())
    assert a["name"].tolist() == ["Jebel Ali", "Dammam"]                 # ok port dropped, warning first
    assert a.iloc[0]["reasons"] == "wind 38 kn ≥ 34, gusts 47 kn ≥ 41"
    assert a.iloc[1]["reasons"] == "visibility 1.2 km < 2"


def test_weather_digest_and_teams_once_per_day(cfg, monkeypatch):
    from port_monitor import pipeline, weather

    monkeypatch.setattr(weather, "fetch_port_weather", lambda places, thresholds=None: _wx_df())
    cards = []
    monkeypatch.setattr(pipeline, "send_weather_alert", lambda a, url, calls=None, hours=48: cards.append((a, calls)) or True)
    monkeypatch.setattr(pipeline, "send_teams_alert", lambda *a, **k: True)
    monkeypatch.setenv(cfg["alerts"]["teams_webhook_env"], "https://example.invalid/hook")
    cfg["weather"]["cyclones"]["enabled"] = False
    orig = pipeline._port_weather
    monkeypatch.setattr(pipeline, "_port_weather", lambda c, s, demo: orig(c, s, False))

    stats = run(cfg, demo=True, use_llm=False)
    assert stats["weather_alert_ports"] == 2 and stats["weather_alerts"] == 1   # only the warning goes to Teams
    alerts, calls = cards[0]
    assert alerts["name"].tolist() == ["Jebel Ali"]
    assert set(calls["port_unlocode"]) <= {"AEJEA", "SADMM"} and not calls.empty   # demo schedule: calls in 48h
    doc = open(stats["digest"], encoding="utf-8").read()
    assert "Severe weather at ports" in doc and "Dammam" in doc and "visibility 1.2 km" in doc
    assert "Weather warning at Jebel Ali" in stats["summary"]

    assert run(cfg, demo=True, use_llm=False)["weather_alerts"] == 0          # same day, same level: no repeat


# ---------------------------------------------------------------- sources admin + progress
def test_disabled_sources_are_skipped(cfg):
    from port_monitor.ingest import rss_feeds
    gn = cfg["sources"]["google_news"]
    cfg["sources"]["rss"][0]["enabled"] = False
    gn["sites"][0]["enabled"] = False
    first = next(iter(gn["queries"]))
    gn["queries"][first] = {"query": gn["queries"][first], "enabled": False}
    names = [f["name"] for f in rss_feeds(cfg)]
    assert cfg["sources"]["rss"][0]["name"] not in names
    assert not any(n.startswith(gn["sites"][0]["name"] + " - ") for n in names)
    assert not any(f" - {first} (" in n for n in names)
    sites, queries = len(gn["sites"]), len(gn["queries"])  # one site off, plus the open-web run = sites
    assert len(names) == (len(cfg["sources"]["rss"]) - 1) + sites * (queries - 1) + len(gn["open_web_queries"])


def test_admin_sources_saved_merged_and_reset(tmp_path):
    import yaml
    from port_monitor.config import ROOT, reset_sources, save_sources
    raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["storage"]["sqlite_path"] = str(tmp_path / "x.db")      # absolute: overrides file lands in tmp_path
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    base = load_config(path)
    assert "_sources_saved_at" not in base

    save_sources(base, {"gdelt": {"enabled": False}, "rss": [{"name": "Mine", "url": "https://x/feed"}],
                        "google_news": {"queries": {"Only": "port strike"}}})
    c = load_config(path)
    src = c["sources"]
    assert src["gdelt"]["enabled"] is False and src["gdelt"]["themes"] == raw["sources"]["gdelt"]["themes"]
    assert src["rss"] == [{"name": "Mine", "url": "https://x/feed"}]
    assert src["google_news"]["queries"] == {"Only": "port strike"}          # replaced, not merged
    assert src["google_news"]["sites"] == raw["sources"]["google_news"]["sites"]
    assert c["_sources_saved_at"]
    assert load_config(path, use_overrides=False)["sources"] == raw["sources"]

    reset_sources(c)
    assert load_config(path)["sources"] == raw["sources"]


def test_corrupt_admin_file_is_ignored(cfg):
    from port_monitor.config import load_saved_sources, sources_path
    sources_path(cfg).write_text("{not json", encoding="utf-8")
    assert load_saved_sources(cfg) is None


def test_classify_all_progress_keeps_order():
    from port_monitor.classify import classify_all
    arts = [art(f"t{i}") for i in range(5)]
    calls = []
    clf = lambda a: None if a.title == "t2" else {"t": a.title}  # noqa: E731
    out = classify_all(arts, clf, progress=lambda d, t, title: calls.append((d, t)))
    assert [r["t"] for _, r in out] == ["t0", "t1", "t3", "t4"]
    assert calls == [(i, 5) for i in range(1, 6)]


def test_demo_run_reports_progress_by_stage(cfg, monkeypatch):
    from port_monitor.pipeline import STAGES
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    calls = []
    stats = run(cfg, demo=True, use_llm=False, send_alerts=False, progress=lambda *a: calls.append(a))
    order = list(dict.fromkeys(c[0] for c in calls))
    assert order == list(STAGES)
    last = {c[0]: c for c in calls}
    assert all(last[s][1] == last[s][2] for s in STAGES)          # every stage ends complete
    assert last["classify"][2] == stats["new"] == 10
    assert stats["sources"] == 1 and stats["sources_failed"] == 0


def test_live_collect_counts_every_request(cfg, monkeypatch):
    import requests
    from port_monitor import ingest
    resp = requests.Response(); resp.status_code = 403
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: resp)
    monkeypatch.setattr(ingest, "GDELT_PAUSE_S", 0)
    calls, log = [], []
    assert ingest.collect(cfg, fetch_log=log, progress=lambda *a: calls.append(a)) == []
    # GDELT files all fail -> DOC API fallback runs too
    total = len(ingest.rss_feeds(cfg)) + 1 + len(ingest.gdelt_file_urls(cfg)) + len(ingest.gdelt_requests(cfg))
    assert len(log) == total
    assert calls[-1][1:3] == (total, total)
    assert sum(1 for c in calls if c[3].startswith("Fetching")) == total   # one "before" per request


def _gkg_zip(rows: list[list[str]]) -> bytes:
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.gkg.csv", "\n".join("\t".join(r) for r in rows))
    return buf.getvalue()


def _gkg_row(title: str, url: str, themes: str, loc: str = "") -> list[str]:
    r = [""] * 27
    r[1], r[3], r[4], r[7], r[10] = "20261214090000", "example.com", url, themes, loc
    r[26] = f"<PAGE_TITLE>{title}</PAGE_TITLE>"
    return r


def test_gdelt_files_preferred_over_api(cfg, monkeypatch, tmp_path):
    import requests
    from port_monitor import ingest
    cfg["storage"]["sqlite_path"] = str(tmp_path / "db.sqlite")
    rows = [_gkg_row("Drone attack on tanker near Fujairah", "https://a/1", "MARITIME_INCIDENT;TERROR"),
            _gkg_row("Port strike halts cargo", "https://a/2", "STRIKE", "4#Jebel Ali, Dubai, AE#AE#AE03##25#55#x#1"),
            _gkg_row("Fujairah tanker attack", "https://a/3", "ECON_STOCKMARKET"),      # no listed theme
            _gkg_row("Football in Dubai", "https://a/4", "STRIKE")]                     # no place
    resp = requests.Response(); resp.status_code = 200; resp._content = _gkg_zip(rows)
    urls = []
    monkeypatch.setattr(ingest.requests, "get", lambda u, **k: urls.append(u) or resp)
    arts = ingest.fetch_gdelt_preferred(cfg)
    assert sorted(a.url for a in arts) == ["https://a/1", "https://a/2"]       # deduped across files
    assert all("data.gdeltproject.org" in u for u in urls)                    # API never called
    n = len(urls)
    ingest.fetch_gdelt_preferred(cfg)
    assert len(urls) == n                                                     # second run from cache


def test_gdelt_file_urls_cover_lookback(cfg):
    from datetime import datetime, timezone
    from port_monitor.ingest import gdelt_file_urls
    urls = gdelt_file_urls(cfg, now=datetime(2026, 12, 14, 9, 7, tzinfo=timezone.utc))
    assert len(urls) == cfg["pipeline"]["lookback_hours"] * 4
    assert urls[0][0] == "20261214084500" and urls[0][1].startswith("https://")


def test_admin_page_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../views/admin.py", default_timeout=30).run()
    assert not at.exception
    assert [t.label for t in at.toggle] == ["GDELT", "UKMTO incidents", "Google News searches",
                                            "Also search the open web"]


def test_gdelt_files_notify_only_on_calling_thread(cfg, monkeypatch, tmp_path):
    """Streamlit raises NoSessionContext if progress is reported from a worker thread."""
    import threading
    import requests
    from port_monitor import ingest
    cfg["storage"]["sqlite_path"] = str(tmp_path / "db.sqlite")
    resp = requests.Response(); resp.status_code = 200; resp._content = _gkg_zip([])
    monkeypatch.setattr(ingest.requests, "get", lambda u, **k: resp)
    main, threads = threading.current_thread(), set()
    ingest.fetch_gdelt_files(cfg, notify=lambda row: threads.add(threading.current_thread()))
    assert threads == {main}


# ---------------------------------------------------------------- opinion pieces + dedupe reasoning
def _ev(uid, title, **kw):
    base = {"uid": uid, "cluster_id": uid, "title": title, "summary": "", "port_unlocode": "AEJEA",
            "port_name": "Jebel Ali", "chokepoint": None, "event_type": "accident", "severity": 4,
            "status": "ongoing", "published": "2026-12-15T08:00:00+00:00"}
    return {**base, **kw}


def test_opinion_pieces_are_dropped(cfg):
    from port_monitor.filters import drop_opinion
    news = art("Houthi drone hits tanker near Bab el-Mandeb")
    oped = [art("Opinion: The Red Sea crisis shows shipping must rethink risk"),
            art("Why the Strait of Hormuz still matters for container lines?"),
            Article(title="Red Sea attacks and the cost of insurance", url="https://x.com/opinion/red-sea-cost",
                    published=datetime.now(timezone.utc), source="t"),
            Article(title="Hormuz is a test for the shipping industry", url="https://x.com/2026/hormuz",
                    published=datetime.now(timezone.utc), source="t", sections=["Commentary"])]
    kept, dropped = drop_opinion([news, *oped], cfg)
    assert kept == [news] and len(dropped) == 4


def test_classifier_opinion_label_is_not_relevant(cfg, monkeypatch):
    import port_monitor.pipeline as pl
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    orig = HeuristicClassifier.__call__
    monkeypatch.setattr(HeuristicClassifier, "__call__", lambda self, a: {
        **orig(self, a), "article_type": "opinion" if "Haifa" in a.title else "news"})
    stats = pl.run(cfg, demo=True, use_llm=False, send_alerts=False)
    df = pl.Store(cfg["storage"]["sqlite_path"]).events_df(days=7, relevant_only=False)
    haifa = df[df["title"].str.contains("Haifa")]
    assert not haifa.empty and (haifa["relevant"] == 0).all() and (haifa["article_type"] == "opinion").all()
    assert stats["distinct_new"] == 8


def test_resolve_reworded_story_with_other_type_is_duplicate():
    from port_monitor.dedupe import resolve
    first = _ev("a", "Jebel Ali terminal operations suspended after fire at container yard")
    dup = _ev("b", "Container yard fire suspends operations at Jebel Ali terminal", event_type="closure")
    resolve(dup, [first])
    assert dup["cluster_id"] == "a" and dup["dedupe_decision"] == "duplicate" and dup["related_cluster"] is None


def test_resolve_resolution_is_a_meaningful_update():
    from port_monitor.dedupe import resolve
    first = _ev("a", "Jebel Ali terminal operations suspended after fire at container yard")
    upd = _ev("b", "Jebel Ali terminal resumes operations after container yard fire", status="resolved", severity=1)
    resolve(upd, [first])
    assert upd["dedupe_decision"] == "update" and upd["cluster_id"] == "b" and upd["related_cluster"] == "a"


def test_resolve_other_port_and_syndicated_copy():
    from port_monitor.dedupe import resolve
    first = _ev("a", "Jebel Ali terminal operations suspended after fire at container yard - Reuters")
    other = resolve(_ev("b", "Fire at container yard suspends Jeddah terminal", port_unlocode="SAJED"), [first])
    assert other["dedupe_decision"] == "new" and other["cluster_id"] == "b"
    # same wire story, classifier tagged it with no port: exact headline still matches
    copy = resolve(_ev("c", "Jebel Ali terminal operations suspended after fire at container yard | Splash247",
                       port_unlocode=None), [first])
    assert copy["dedupe_decision"] == "duplicate" and copy["cluster_id"] == "a"
    # a short "Place - what" headline is not mistaken for an outlet suffix
    from port_monitor.dedupe import normalize_title
    assert normalize_title("Jebel Ali - fire halts berths") == "jebel ali fire halts berths"


def test_dedupe_judge_uses_claude_decision_and_falls_back():
    from port_monitor.dedupe import DedupeJudge, find_candidates
    first = _ev("a", "Houthi drones attack container ship in Red Sea", port_unlocode=None, chokepoint="Red Sea",
                event_type="security", severity=5)
    new = _ev("b", "Second vessel struck by drone off Yemen in Red Sea", port_unlocode=None, chokepoint="Red Sea",
              event_type="security", severity=5)
    cands = find_candidates(new, [first])
    assert cands and cands[0]["cluster_id"] == "a"

    def client(payload=None, boom=False):
        def create(**kw):
            if boom:
                raise RuntimeError("API down")
            assert "cluster_id=a" in kw["messages"][0]["content"]
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=payload)])
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    res = DedupeJudge("m", client({"reasoning": "Different vessel, new attack.", "decision": "new",
                                   "cluster_id": None}))(new, cands)
    assert res == {"decision": "new", "cluster_id": None, "reason": "Different vessel, new attack."}
    res = DedupeJudge("m", client({"reasoning": "Same.", "decision": "duplicate", "cluster_id": "zzz"}))(new, cands)
    assert res["cluster_id"] == "a"                      # invalid id -> closest candidate
    assert DedupeJudge("m", client(boom=True))(new, cands)["decision"] in ("duplicate", "update", "new")


def test_store_migrates_old_database(tmp_path):
    import sqlite3
    from port_monitor.store import Store
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE events (uid TEXT PRIMARY KEY, cluster_id TEXT, published TEXT, relevant INTEGER)")
    con.commit()
    con.close()
    cols = {r[1] for r in Store(str(path)).con.execute("PRAGMA table_info(events)")}
    assert {"article_type", "dedupe_decision", "related_cluster", "dedupe_reason"} <= cols


def test_resumed_update_closes_original_event(cfg, monkeypatch):
    import port_monitor.pipeline as pl
    from port_monitor.impact import find_impacted, load_schedule
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    store = pl.Store(cfg["storage"]["sqlite_path"])
    now = datetime.now(timezone.utc).isoformat()
    store.insert(_ev("orig", "Jeddah Islamic Port terminal closed after fire at container yard", port_unlocode="SAJED",
                     port_name="Jeddah", event_type="closure", published=now, relevant=1, confidence=0.9,
                     url="https://x/jeddah-fire", source="t", operational_impact="Berths closed."))
    cfg["weather"]["enabled"] = cfg["weather"]["cyclones"]["enabled"] = cfg["ais"]["enabled"] = False  # no network
    monkeypatch.setattr(pl.ingest, "collect", lambda *a, **k: [Article(
        title="Jeddah Islamic Port terminal resumes operations after container yard fire",
        url="https://x/jeddah-resumes", published=datetime.now(timezone.utc), source="t")])
    stats = pl.run(cfg, use_llm=False, send_alerts=False)
    assert stats["updates_new"] == 1 and stats["closed_events"] == 1
    df = store.events_df(days=7)
    orig = df[df["uid"] == "orig"].iloc[0]
    assert orig["status"] == "resolved" and orig["closed_by"] == df[df["uid"] != "orig"].iloc[0]["uid"]
    sched = load_schedule(str(pl.Path(cfg["_root"]) / cfg["pipeline"]["schedule_path"]))
    imp = find_impacted(df, sched)
    assert imp.empty or "orig" not in set(imp["event_uid"])


# ---------------------------------------------------------------- AIS snapshot (Open Waters)
def _ais_feature(mmsi, lat, lon, **p):
    return {"type": "Feature", "id": mmsi, "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"mmsi": mmsi, "kind": "vessel", "seen": datetime.now(timezone.utc).isoformat(), **p}}


def test_ais_snapshot_assigns_areas_and_summarises(cfg, monkeypatch):
    from port_monitor import ais
    calls = []
    payload = {"type": "FeatureCollection", "attribution": {"aishub": "Open Waters AIS. AISHub"}, "features": [
        _ais_feature(1, 25.02, 55.05, name="MSC TEST", type=71, nav_status=1, sog=0.1, imo=9241061),      # Jebel Ali, at anchor
        _ais_feature(2, 25.00, 55.10, name="TANKER ONE", type=80, nav_status=5, sog=0),      # Jebel Ali, moored
        _ais_feature(3, 26.50, 56.30, name="TRANSIT", type=70, nav_status=0, sog=12.5),      # Hormuz, under way
        _ais_feature(4, 0.0, 0.0, name="FAR AWAY", type=70)]}                                # outside every box

    def get(url, params=None, headers=None, timeout=None):
        calls.append((params, headers))
        return SimpleNamespace(status_code=200, headers={}, json=lambda: payload, raise_for_status=lambda: None)

    monkeypatch.delenv("OPENWATERS_TOKEN", raising=False)
    snap, credits = ais.fetch_snapshot(cfg, session=SimpleNamespace(get=get))
    assert len(calls) == 1                                       # every box fits the 100 sq deg anonymous cap
    params, headers = calls[0]
    assert ("type", "70-89") in params and "Authorization" not in headers
    assert headers["User-Agent"].startswith("port-disruption-monitor/")
    assert set(snap["mmsi"]) == {1, 2, 3}
    assert snap.set_index("mmsi").loc[3, "area"] == "Strait of Hormuz"
    events = pd.DataFrame([{"port_name": "Jebel Ali", "chokepoint": None, "status": "ongoing", "severity": 4,
                            "event_type": "closure"}])
    summ = ais.area_summary(snap, events).set_index("area")
    assert summ.loc["Jebel Ali", "at_anchor"] == 1 and summ.loc["Jebel Ali", "tankers"] == 1
    assert summ.loc["Jebel Ali", "active_event"] == "S4 closure"
    creds = {"aishub": "Open Waters AIS (https://openwaters.io/ais/). AISHub (https://www.aishub.net)",
             "barentswatch": "Open Waters AIS (https://openwaters.io/ais/). Data delivered by BarentsWatch."}
    snap["source"] = "aishub"
    assert ais.credit_line(creds, snap) == "Open Waters AIS (https://openwaters.io/ais/). AISHub (https://www.aishub.net)"
    # matched by IMO, not name: the schedule calls it something else, and a same-named ship is ignored
    sched = pd.DataFrame({"vessel": ["OUR SHIP", "TANKER ONE", "BAD"], "imo": ["IMO 9241061", None, 9241062]})
    hit = ais.scheduled_in_snapshot(snap, sched)
    assert list(hit["mmsi"]) == [1] and list(hit["scheduled_as"]) == ["OUR SHIP"]
    assert ais.scheduled_in_snapshot(snap, pd.DataFrame({"vessel": ["TANKER ONE"]})).empty   # no imo column
    assert ais.valid_imo(9241061.0) == 9241061 and ais.valid_imo("9241062") is None and ais.valid_imo("123") is None


def test_ais_batches_respect_area_cap_and_rate_limit(cfg, monkeypatch):
    from port_monitor import ais
    boxes = [{"area": str(i), "bbox": (0, 0, 6, 6)} for i in range(5)]   # 36 sq deg each
    assert [len(b) for b in ais._batches(boxes, 100)] == [2, 2, 1]
    monkeypatch.setattr(ais.time, "sleep", lambda s: None)
    resp = SimpleNamespace(status_code=429, headers={"Retry-After": "60"})
    with pytest.raises(RuntimeError, match="rate limited"):
        ais.fetch_snapshot(cfg, session=SimpleNamespace(get=lambda *a, **k: resp))


def test_ais_in_pipeline_saved_and_in_digest(cfg, monkeypatch):
    import port_monitor.pipeline as pl
    from port_monitor import ais
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg["weather"]["enabled"] = cfg["weather"]["cyclones"]["enabled"] = False
    snap = pd.DataFrame([{c: None for c in ais.COLUMNS} | {
        "snapshot_at": datetime.now(timezone.utc).isoformat(), "area": "Jebel Ali", "area_kind": "port",
        "mmsi": 1, "name": "MSC TEST", "category": "cargo", "state": "at anchor", "lat": 25.0, "lon": 55.0}])
    monkeypatch.setattr(ais, "fetch_snapshot", lambda c: (snap, {"udp": "Open Waters AIS (https://openwaters.io/ais/)"}))
    monkeypatch.setattr(pl.ingest, "collect", lambda *a, **k: [])
    stats = pl.run(cfg, use_llm=False, send_alerts=False)
    assert stats["ais_vessels"] == 1
    assert len(pl.Store(cfg["storage"]["sqlite_path"]).latest_ais()) == 1
    doc = open(stats["digest"], encoding="utf-8").read()
    assert "Vessels in monitored areas" in doc and "Open Waters AIS" in doc and "Jebel Ali" in doc


def test_admin_ports_saved_filtered_and_reset(tmp_path):
    import yaml
    from port_monitor.config import ROOT, port_lookup, reset_ports, save_ports
    raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["storage"]["sqlite_path"] = str(tmp_path / "x.db")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    base = load_config(path)
    assert base["ports"] == raw["ports"] and "_ports_saved_at" not in base

    ports = [{**raw["ports"][0], "enabled": False}, *raw["ports"][1:3],
             {"unlocode": "EGSOK", "name": "Sokhna", "country": "Egypt", "lat": 29.6, "lon": 32.35, "aliases": []}]
    save_ports(base, ports, [raw["chokepoints"][0]["name"]])
    c = load_config(path)
    assert [p["unlocode"] for p in c["ports"]] == [p["unlocode"] for p in ports[1:]]
    assert raw["chokepoints"][0]["name"] not in {x["name"] for x in c["chokepoints"]}
    assert len(c["chokepoints"]) == len(raw["chokepoints"]) - 1
    assert raw["ports"][0]["unlocode"] in port_lookup(c)          # switched-off port still resolves old events
    assert c["_ports_saved_at"]
    assert load_config(path, use_overrides=False)["ports"] == raw["ports"]

    reset_ports(c)
    assert load_config(path)["ports"] == raw["ports"]


# ---------------------------------------------------------------- vessel tracking (Open Waters)
def _track_feature(mmsi=636000001):
    t0 = datetime(2026, 12, 17, 6, tzinfo=timezone.utc)
    return {"type": "Feature", "id": mmsi,
            "attribution": {"udp": "Open Waters AIS (https://openwaters.io/ais/)"},
            "geometry": {"type": "LineString", "coordinates": [[56.30, 26.50], [56.00, 26.00], [55.50, 25.45],
                                                               [55.06, 25.02], [55.07, 25.01]]},
            "properties": {"mmsi": mmsi, "times": [(t0 + pd.Timedelta(hours=h)).isoformat() for h in (0, 2, 4, 6, 9)],
                           "sog": [12.5, 12.0, 11.0, 0.2, None], "cog": [250, 245, 240, None, None],
                           "heading": [251, 246, 241, None, None], "nav_status": [0, 0, 0, 1, None],
                           "breaks": [2], "interval": 900, "points": 5, "truncated": False}}


def _fake_ais_api(calls, track=None, status=200, hdrs=None):
    """requests stand-in: search (?q=), details (/{mmsi}) and track (/{mmsi}/track)."""
    def get(url, params=None, headers=None, timeout=None):
        calls.append((url, params, headers))
        if url.endswith("/track"):
            body = track or _track_feature()
        elif url.endswith("/vessels"):
            body = {"type": "FeatureCollection", "attribution": {}, "features": [
                _ais_feature(636000001, 25.01, 55.07, name="DEMO TRACKER ", type=71, imo=9241061, nav_status=1),
                _ais_feature(636000002, 1.2, 104.0, name="DEMO TRACKER II", type=80, imo=9987304, sog=14)]}
        else:
            body = {**_ais_feature(636000001, 25.01, 55.07, name="DEMO TRACKER", type=71, imo=9241061, nav_status=1,
                                   particulars={"year_built": 2010, "registry": "Liberia"},
                                   provenance={"year_built": "wikidata"},
                                   sources={"wikidata": {"credit": "Wikidata", "license": "CC0-1.0"}}),
                    "attribution": {"udp": "Open Waters AIS (https://openwaters.io/ais/)"}}
        return SimpleNamespace(status_code=status, headers=hdrs or {}, json=lambda: body, text="")
    return SimpleNamespace(get=get)


def test_tracking_search_details_track_and_passes(cfg):
    from port_monitor import tracking
    calls = []
    api = _fake_ais_api(calls)
    hits, _ = tracking.search_vessels(cfg, " demo tracker ", around=(23, 45), session=api)
    assert calls[-1][1] == {"q": "demo tracker", "kind": "vessel", "around": "23.0000,45.0000"}
    assert calls[-1][2]["User-Agent"].startswith("port-disruption-monitor/")
    assert list(hits["name"]) == ["DEMO TRACKER", "DEMO TRACKER II"]
    assert list(hits["type_label"]) == ["cargo", "tanker"] and hits["state"].iloc[0] == "at anchor"
    assert list(tracking.match_imo(hits, "IMO 9241061")["mmsi"]) == [636000001]   # same name, other IMO: dropped
    with pytest.raises(ValueError):
        tracking.search_vessels(cfg, "x", session=api)

    det, credits = tracking.vessel_details(cfg, 636000001, session=api)
    assert calls[-1][0].endswith("/v1/vessels/636000001") and det["particulars"]["registry"] == "Liberia"
    assert "udp" in credits
    tracking.vessel_details(cfg, "2573104", session=api)                    # coast station: keeps 9 digits
    assert calls[-1][0].endswith("/v1/vessels/002573104")

    start = datetime(2026, 12, 11, tzinfo=timezone.utc)
    tr, meta, _ = tracking.vessel_track(cfg, 636000001, start, interval="15m", session=api)
    assert calls[-1][1] == {"from": "2026-12-11T00:00:00Z", "interval": "15m"}
    assert len(tr) == 5 and list(tr["segment"]) == [0, 0, 1, 1, 1] and meta["interval"] == 900
    assert list(tr["state"]) == ["under way", "under way", "under way", "at anchor", "unknown"]

    passes = tracking.areas_on_track(tr, cfg)
    assert list(passes["area"]) == ["Strait of Hormuz", "Jebel Ali"]
    jea = passes.set_index("area").loc["Jebel Ali"]
    assert jea["positions"] == 2 and jea["hours"] == 3.0 and bool(jea["stopped"]) and jea["min_sog"] == 0.2
    assert not passes.set_index("area").loc["Strait of Hormuz", "stopped"]

    gpx = tracking.track_gpx(tr, "DEMO <TRACKER>", "Open Waters AIS (https://openwaters.io/ais/)")
    assert gpx.count("<trkseg>") == 2 and gpx.count("<trkpt") == 5 and "DEMO &lt;TRACKER&gt;" in gpx
    lat, lon, zoom = tracking.fit_view(tr["lat"], tr["lon"])
    assert 25 < lat < 26 and 55 < lon < 57 and 5 < zoom < 11
    assert tracking.fit_view([], []) == (23.0, 45.0, 3.0)


def test_track_dates_and_sampling():
    from datetime import date, timedelta
    from port_monitor import tracking
    now = datetime(2026, 12, 18, 13, 30, tzinfo=timezone.utc)
    t0, t1, clipped = tracking.date_window(date(2026, 12, 11), date(2026, 12, 18), now)
    assert (t0, t1, clipped) == (datetime(2026, 12, 11, tzinfo=timezone.utc), now, False)   # today: up to now
    t0, t1, _ = tracking.date_window(date(2026, 12, 5), date(2026, 12, 1), now)             # either order
    assert (t0.day, t1.day) == (1, 6)                                                       # whole days
    t0, t1, clipped = tracking.date_window(date(2024, 1, 1), date(2026, 12, 18), now)
    assert clipped and t1 - t0 == timedelta(days=tracking.MAX_TRACK_DAYS)
    assert [tracking.pick_interval(timedelta(days=d)) for d in (1, 3, 7, 30, 90, 366)] == \
           ["2m", "5m", "15m", "1h", "3h", "12h"]


def test_tracking_refusals(cfg):
    from port_monitor import tracking
    with pytest.raises(tracking.AISError, match="try again in 60 s"):
        tracking.vessel_track(cfg, 636000001, datetime.now(timezone.utc),
                              session=_fake_ais_api([], status=429, hdrs={"Retry-After": "60"}))
    det, credits = tracking.vessel_details(cfg, 636000009, session=_fake_ais_api([], status=404))
    assert det is None and credits == {}
    with pytest.raises(ValueError):
        tracking.vessel_details(cfg, "12345678901")


def test_active_events_label_most_severe_unresolved():
    from port_monitor.ais import active_events
    ev = pd.DataFrame([
        {"port_name": "Jebel Ali", "chokepoint": None, "status": "ongoing", "severity": 3, "event_type": "congestion"},
        {"port_name": "Jebel Ali", "chokepoint": None, "status": "ongoing", "severity": 4, "event_type": "port_closure"},
        {"port_name": None, "chokepoint": "Bab el-Mandeb", "status": "resolved", "severity": 5, "event_type": "attack"}])
    assert active_events(ev) == {("port", "Jebel Ali"): "S4 port closure"}
    assert active_events(None) == {}


def _land_file(tmp_path):
    """GeoJSON with a small island on the first leg of _track_feature, and a big round 'continent' (2,400
    vertices, so it is cut into tiles) far away."""
    import json
    import math
    island = [[56.10, 26.20], [56.20, 26.20], [56.20, 26.30], [56.10, 26.30], [56.10, 26.20]]
    ring = [[30 + 4 * math.cos(a), 20 + 4 * math.sin(a)] for a in (2 * math.pi * i / 2400 for i in range(2400))]
    feats = [{"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [poly]}}
             for poly in (island, ring + ring[:1])]
    path = tmp_path / "land.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return path


def test_track_legs_over_land_are_flagged(cfg, tmp_path):
    from port_monitor import tracking
    land = tracking.load_land(str(_land_file(tmp_path)), str(tmp_path))
    assert len(land[1]) > 2                                                   # the big ring was tiled
    tr, _, _ = tracking.vessel_track(cfg, 636000001, datetime.now(timezone.utc), session=_fake_ais_api([]))
    over = tracking.legs_over_land(tr, land)
    assert list(over) == [True, False, False, False]                          # leg 2 -> 3 is a coverage gap
    legs = tracking.track_legs(tr, over)
    assert list(legs["over_land"]) == [True, False] and [len(p) for p in legs["path"]] == [2, 3]
    assert legs["hours"].iloc[0] == 2.0 and 60 < legs["km"].iloc[0] < 66
    assert list(tracking.legs_over_land(tr, land, min_km=20)) == [False] * 4   # ~13 km over the island
    assert list(tracking.legs_over_land(tr, None)) == [False] * 4              # no coastline: all solid
    cross = pd.DataFrame({"lat": [20.0, 20.0], "lon": [24.0, 36.0], "segment": [0, 0]})   # through the continent
    assert list(tracking.legs_over_land(cross, land)) == [True]
    coast = pd.DataFrame({"lat": [26.199, 26.199], "lon": [56.0, 56.3], "segment": [0, 0]})  # misses the island
    assert list(tracking.legs_over_land(coast, land)) == [False]
    # a berth inside the coastline: the land a leg starts or ends on does not count, land in between does
    berth = pd.DataFrame({"lat": [26.25, 26.25, 20.0, 20.0], "lon": [55.5, 56.15, 22.0, 30.0],
                          "segment": [0, 0, 1, 1]})
    assert list(tracking.legs_over_land(berth, land)) == [False, False, False]
    out_of_port = pd.DataFrame({"lat": [20.0, 20.0], "lon": [30.0, 36.0], "segment": [0, 0]})
    assert list(tracking.legs_over_land(out_of_port, land)) == [False]          # starts on land, then sea
    across = pd.DataFrame({"lat": [26.25, 20.0], "lon": [56.15, 36.0], "segment": [0, 0]})
    assert list(tracking.legs_over_land(across, land)) == [False]               # from the berth, out to sea
    two = pd.DataFrame({"lat": [26.25, 26.25], "lon": [56.0, 56.3], "segment": [0, 0]})
    assert list(tracking.legs_over_land(two, land)) == [True]                   # sea, island, sea


def test_vessels_page_renders(monkeypatch, tmp_path):
    import json
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    from port_monitor import tracking
    st.cache_data.clear()
    st.cache_resource.clear()
    real_load, land_file = tracking.load_land, _land_file(tmp_path)
    monkeypatch.setattr(tracking, "load_land", lambda src, cache: real_load(str(land_file), str(tmp_path)))
    at = AppTest.from_file("../views/vessels.py", default_timeout=30).run()    # nothing picked: no API call
    assert not at.exception
    assert at.radio[0].options == ["Name or MMSI", "In a monitored area now", "From my schedule"]
    at.radio[0].set_value("From my schedule").run()                            # demo schedule has no imo column
    assert not at.exception and "imo" in at.info[0].value
    at.radio[0].set_value("In a monitored area now").run()
    assert not at.exception

    calls = []
    monkeypatch.setattr(tracking, "requests", _fake_ais_api(calls))
    at = AppTest.from_file("../views/vessels.py", default_timeout=30)
    at.query_params["mmsi"] = "636000001"                                      # deep link to a vessel
    at.run()
    assert not at.exception
    assert any("DEMO TRACKER" in s.value for s in at.subheader)
    assert at.date_input[0].label == "Track dates (UTC)" and len(at.date_input[0].value) == 2   # last 7 days
    assert [m.value for m in at.metric][:2] == ["at anchor", "–"]
    assert any(u.endswith("/636000001/track") for u, _, _ in calls)
    assert "Open Waters AIS" in "".join(m.value for m in at.markdown)          # credit line shown with the map
    deck = json.loads(at.get("deck_gl_json_chart")[0].proto.json)
    paths = [d["path"] for layer in deck["layers"] if layer["@@type"] == "PathLayer" for d in layer["data"]]
    assert paths == [[[55.5, 25.45], [55.06, 25.02], [55.07, 25.01]]]          # the leg over the island is not drawn
    assert "1 stretch(es) not joined" in "".join(c.value for c in at.caption)
    from datetime import timedelta
    d0 = datetime.now(timezone.utc).date() - timedelta(days=17)
    at.date_input[0].set_value((d0, d0 + timedelta(days=1))).run()               # pick a range on the calendar
    assert not at.exception
    params = [p for u, p, _ in calls if u.endswith("/track")][-1]
    assert params == {"from": f"{d0:%Y-%m-%d}T00:00:00Z", "to": f"{d0 + timedelta(days=2):%Y-%m-%d}T00:00:00Z",
                      "interval": "5m"}
