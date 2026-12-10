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


# ---------------------------------------------------------------- GDELT GKG (files / BigQuery)
def _gkg_loc(name, lat, lon, typ="4"):
    return f"{typ}#{name}#XX#XX##{lat}#{lon}#0#10"


def test_gkg_filter_location_theme_and_context(cfg):
    from port_monitor.gdelt_gkg import GkgFilter
    f = GkgFilter(cfg)
    jebel = _gkg_loc("Jebel Ali, Dubayy, United Arab Emirates", 25.02, 55.07)
    a = f.article("20261210101500", "x.com", "https://x.com/port-congestion", "MARITIME_INCIDENT,5;",
                  jebel, "Ships wait outside Dubai terminal")
    assert a and a.query_qualified and a.title == "Ships wait outside Dubai terminal"
    assert "Jebel Ali" in a.text and Gazetteer(cfg).is_candidate(a)      # place reaches the pre-filter
    assert not f.article("20261210101500", "x.com", "https://x.com/a", "TAX_FNCACT_CONDUCTOR,1;",
                         jebel, "Ships wait")                              # no disruption theme
    assert not f.article("20261210101500", "x.com", "https://x.com/a", "STRIKE,1;",
                         _gkg_loc("Paris, France", 48.85, 2.35), "Ships wait")  # nowhere near
    assert not f.article("20261210101500", "x.com", "https://x.com/a", "STRIKE,1;",
                         jebel, "Teachers walk out")                       # no shipping context
    country = _gkg_loc("United Arab Emirates", 25.02, 55.07, typ="1")      # country centroid: too coarse
    assert not f.article("20261210101500", "x.com", "https://x.com/port", "STRIKE,1;", country, "Port news")
    assert not f.article("20261210101500", "x.com", "https://x.com/port", "STRIKE,1;", jebel,
                         "Port news", translation="srclc:ara")             # english only by default


def test_gkg_named_chokepoint_is_context(cfg):
    from port_monitor.gdelt_gkg import GkgFilter
    a = GkgFilter(cfg).article("20261210101500", "x.com", "https://x.com/a", "TERROR,1;", "",
                               "Attacks near Hormuz to persist")
    assert a and "Strait of Hormuz" in Gazetteer(cfg).tag(a).matched_chokepoints


def test_gkg_file_urls_and_parse(cfg):
    import io, zipfile
    from datetime import datetime, timezone
    from port_monitor.gdelt_gkg import GkgFilter, _parse_file, file_urls
    urls = file_urls(cfg, now=datetime(2026, 12, 10, 11, 22, tzinfo=timezone.utc))
    assert len(urls) == 96 and urls[0].endswith("/20261210110000.gkg.csv.zip")
    assert urls[1].endswith("/20261210104500.gkg.csv.zip")
    row = [""] * 27
    row[1], row[3], row[4] = "20261210110000", "x.com", "https://x.com/port-strike"
    row[8], row[10] = "STRIKE,3;", _gkg_loc("Jebel Ali, Dubayy, United Arab Emirates", 25.02, 55.07)
    row[26] = "<PAGE_TITLE>Dockworkers strike at Jebel Ali</PAGE_TITLE>"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.gkg.csv", "\t".join(row) + "\n")
    arts = _parse_file(buf.getvalue(), GkgFilter(cfg))
    assert [a.title for a in arts] == ["Dockworkers strike at Jebel Ali"]


def test_gkg_bigquery_sql(cfg):
    from port_monitor.gdelt_gkg import bigquery_sql
    sql = bigquery_sql(cfg)
    assert "gdelt-bq.gdeltv2.gkg_partitioned" in sql and "_PARTITIONTIME" in sql
    assert "MARITIME_INCIDENT" in sql and "@hours" in sql and "TranslationInfo" in sql
