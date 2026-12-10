"""Streamlit dashboard:  streamlit run app.py"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from port_monitor.config import chokepoint_lookup, load_config, port_lookup
from port_monitor.impact import exposed_vessels, find_impacted, load_schedule
import json

from port_monitor.gdelt_gkg import file_urls as gkg_file_urls
from port_monitor.ingest import gdelt_requests, rss_feeds
from port_monitor.pipeline import _cyclones, _port_weather, run
from port_monitor.report import build_digest, executive_summary, send_email, smtp_configured
from port_monitor.store import Store
from port_monitor.weather import fetch_cyclone_geometry, fetch_cyclones, fetch_port_weather

st.set_page_config(page_title="ME Port Disruption Monitor", page_icon="⚓", layout="wide")
# Streamlit Cloud: expose root-level secrets as env vars (normally automatic; this is a fallback)
try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:  # no secrets.toml locally
    pass

cfg = load_config()
SEV_RGB = {1: [107, 114, 128], 2: [37, 99, 235], 3: [217, 119, 6], 4: [220, 38, 38], 5: [127, 29, 29]}

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚓ Port Disruption Monitor")
    demo = st.toggle("Demo mode (sample news)", value=True)
    use_llm = st.toggle("Classify with Claude", value=bool(os.getenv("ANTHROPIC_API_KEY")),
                        help="Needs ANTHROPIC_API_KEY. Off = rule-based heuristic.")
    if st.button("▶ Run pipeline now", type="primary", width="stretch"):
        with st.spinner("Collecting and classifying news..."):
            stats = run(cfg, demo=demo, use_llm=use_llm, send_alerts=False)
        st.success(f"{stats['relevant_new']} new relevant items · {stats['distinct_new']} distinct events "
                   f"· classifier: {stats['classifier']}")
    if st.button("Reset database", width="stretch"):
        Path(cfg["storage"]["sqlite_path"]).unlink(missing_ok=True)
        st.rerun()
    st.divider()
    days = st.slider("Look back (days)", 1, 30, 7)
    min_sev = st.slider("Minimum severity", 1, 5, 2)
    wcfg = cfg.get("weather", {})
    show_wx = st.toggle("Live port weather", value=wcfg.get("enabled", False))
    show_tc = st.toggle("Live tropical cyclones", value=wcfg.get("cyclones", {}).get("enabled", False))

# ---------------------------------------------------------------- sources
def show_sources():
    with st.expander("🔎 Sources searched"):
        last = Path(cfg["storage"]["sqlite_path"]).parent / "last_fetch.json"
        if last.exists():
            st.markdown("**Last run**")
            log_df = pd.DataFrame(json.loads(last.read_text(encoding="utf-8")))
            st.dataframe(log_df[["type", "name", "status", "items", "url", "fetched_at"]],
                         column_config={"url": st.column_config.LinkColumn("url")},
                         hide_index=True, width="stretch")
        st.markdown("**Configured for live mode**")
        configured = [{"type": "Google News" if f.get("google_news") else "RSS", "name": f["name"], "url": f["url"]}
                      for f in rss_feeds(cfg)]
        if cfg["sources"].get("ukmto", {}).get("enabled"):
            configured.append({"type": "Official", "name": "UKMTO incidents", "url": cfg["sources"]["ukmto"]["url"]})
        gmode = cfg["sources"]["gdelt"].get("mode", "api")
        if cfg["sources"]["gdelt"]["enabled"] and gmode == "api":
            configured += [{"type": "GDELT", "name": label, "url": url} for label, url in
                           gdelt_requests(cfg)]
        elif cfg["sources"]["gdelt"]["enabled"] and gmode == "files":
            urls = gkg_file_urls(cfg)
            configured.append({"type": "GDELT", "name": f"GKG raw files ({len(urls)} x 15 min)",
                               "url": "https://data.gdeltproject.org/gdeltv2/lastupdate.txt"})
        elif cfg["sources"]["gdelt"]["enabled"]:
            configured.append({"type": "GDELT", "name": "GKG via BigQuery",
                               "url": "https://console.cloud.google.com/bigquery?p=gdelt-bq&d=gdeltv2&t=gkg_partitioned&page=table"})
        st.dataframe(pd.DataFrame(configured), column_config={"url": st.column_config.LinkColumn("url")},
                     hide_index=True, width="stretch")
        st.caption("Feeds and ports are edited in config.yaml. Article links are in the Events table.")


DEMO_URL = "https://example.com/demo/"   # sample articles live under this prefix


def load_events():
    ev = Store(cfg["storage"]["sqlite_path"]).events_df(days=days)
    is_demo = ev["url"].str.startswith(DEMO_URL)
    return ev[is_demo] if demo else ev[~is_demo]   # never mix demo and live news


events = load_events()
if events.empty and demo:  # fresh container (Streamlit Cloud storage is ephemeral): seed demo data
    with st.spinner("First load: running demo pipeline..."):
        run(cfg, demo=True, use_llm=use_llm, send_alerts=False)
    events = load_events()
if events.empty:
    st.info("No live events yet. Click **Run pipeline now** in the sidebar to fetch live news "
            "(last 24h). If it still shows nothing, check **Sources searched** below."
            if not demo else "No events found.")
    show_sources()
    st.stop()

types = st.sidebar.multiselect("Event type", sorted(events["event_type"].unique()))
view = events[events["severity"] >= min_sev]
if types:
    view = view[view["event_type"].isin(types)]
leaders = view.drop_duplicates("cluster_id")
schedule = load_schedule(str(Path(cfg["_root"]) / cfg["pipeline"]["schedule_path"]))
impacted = find_impacted(view, schedule, cfg["pipeline"]["impact_horizon_days"])
n_vessels = exposed_vessels(impacted)

# ---------------------------------------------------------------- KPIs
st.title("Middle East port & chokepoint disruptions")
k = st.columns(3)
k[0].metric("Distinct events", len(leaders))
k[1].metric("Severity ≥ 4", int((leaders["severity"] >= 4).sum()))
k[2].metric("Vessels exposed", n_vessels)

# ---------------------------------------------------------------- email digest
with st.expander("📧 Email this digest"):
    to = st.text_input("Recipients (comma-separated)", value=os.getenv("EMAIL_TO", ""))
    if not smtp_configured():
        st.caption("Email not configured: add SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD "
                   "(and optionally EMAIL_FROM, EMAIL_TO) to the app secrets.")
    if st.button("Send email", disabled=not smtp_configured()):
        recipients = [r.strip() for r in to.split(",") if r.strip()]
        if not recipients:
            st.warning("Add at least one recipient.")
        else:
            try:
                with st.spinner("Building and sending digest..."):
                    storms, storm_calls, storm_note = _cyclones(  # live storms even in demo mode
                        cfg, schedule, cfg["pipeline"]["impact_horizon_days"], demo=False)
                    wx_alerts, wx_calls, wx_note = _port_weather(cfg, schedule, demo=False)
                    summary = executive_summary(view, impacted, cfg["llm"]["model"], storms, wx_alerts)
                    path = build_digest(view, impacted, summary,
                                        str(Path(cfg["storage"]["sqlite_path"]).parent),
                                        storms, storm_calls, storm_note, wx_alerts, wx_calls, wx_note)
                    send_email(path.read_text(encoding="utf-8"),
                               f"Port disruption digest - {pd.Timestamp.now():%d %b %Y}", recipients)
                st.success(f"Sent to {', '.join(recipients)}")
            except Exception as e:
                st.error(f"Email failed: {e}")

# ---------------------------------------------------------------- map
ports, chokes = port_lookup(cfg), chokepoint_lookup(cfg)


def coords(r):
    loc = ports.get(r["port_unlocode"]) if pd.notna(r["port_unlocode"]) else chokes.get(r["chokepoint"])
    return (loc["lat"], loc["lon"]) if loc else (None, None)


m = leaders.copy()
m[["lat", "lon"]] = m.apply(lambda r: pd.Series(coords(r)), axis=1)
m = m.dropna(subset=["lat"])
m["color"] = m["severity"].map(SEV_RGB)
m["radius"] = m["severity"] * 25000
m["place"] = m["port_name"].fillna(m["chokepoint"])
m["tip"] = m["place"] + " · S" + m["severity"].astype(str) + "\n" + m["title"]
view_state = pdk.ViewState(latitude=23, longitude=46, zoom=3.6)
if len(m) > 1:  # centre and zoom on the events shown
    view_state = pdk.data_utils.compute_view(m[["lon", "lat"]], view_proportion=1)
    view_state.zoom = min(view_state.zoom - 0.4, 6)  # margin so edge markers are not clipped
elif len(m) == 1:
    view_state = pdk.ViewState(latitude=m["lat"].iloc[0], longitude=m["lon"].iloc[0], zoom=5)

# ---------------------------------------------------------------- live weather + cyclones
WX_TTL = 60 * wcfg.get("refresh_minutes", 30)
WX_RGB = {"ok": [22, 163, 74], "watch": [245, 158, 11], "warning": [220, 38, 38]}
TC_RGB = {"Green": [22, 163, 74], "Orange": [249, 115, 22], "Red": [185, 28, 28]}


@st.cache_data(ttl=WX_TTL, show_spinner=False)
def port_weather():
    """(DataFrame, error). Failures are cached too, so a dead API does not slow every rerun."""
    try:
        return fetch_port_weather(cfg["ports"], wcfg.get("thresholds")), None
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), str(e)


@st.cache_data(ttl=WX_TTL, show_spinner=False)
def cyclone_list():
    try:
        return fetch_cyclones(cfg["ports"]), None
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), str(e)


@st.cache_data(ttl=WX_TTL, show_spinner=False)
def cyclone_shape(eventid, episodeid) -> dict:
    """Cached per storm/episode. Raises on failure, and Streamlit does not cache exceptions,
    so a slow GDACS answer no longer hides the track until the next refresh."""
    return fetch_cyclone_geometry(eventid, episodeid)


TRACK_RETRY_S = 300   # after a failed track download, wait this long before blocking a rerun again


def cyclones():
    tc, err = cyclone_list()
    if err or tc.empty:
        return tc, [], err, []
    failed_at = st.session_state.setdefault("tc_track_failed", {})
    now = time.time()
    todo = [r for _, r in tc.iterrows()
            if now - failed_at.get((r["eventid"], r["episodeid"]), 0) > TRACK_RETRY_S]

    def one(r):
        try:
            return r, cyclone_shape(r["eventid"], r["episodeid"]), None
        except Exception as e:  # noqa: BLE001  (track is a nice-to-have; the storm centre is still shown)
            return r, None, e

    todo_keys = {(r["eventid"], r["episodeid"]) for r in todo}
    shapes = []
    missing = [r["name"] for _, r in tc.iterrows() if (r["eventid"], r["episodeid"]) not in todo_keys]
    with st.spinner("Loading cyclone tracks from GDACS..."), ThreadPoolExecutor(max_workers=4) as pool:
        for r, shape, e in pool.map(one, todo):
            if shape is not None:
                failed_at.pop((r["eventid"], r["episodeid"]), None)
                shapes.append({"name": r["name"], **shape})
            else:
                failed_at[(r["eventid"], r["episodeid"])] = now
                missing.append(r["name"])
    return tc, shapes, None, missing


layers = []
wx, wx_err = port_weather() if show_wx else (pd.DataFrame(), None)
tc, tc_shapes, tc_err, tc_missing = cyclones() if show_tc else (pd.DataFrame(), [], None, [])

for shape in tc_shapes:  # wind buffers, then forecast cone, then track - all below the markers
    winds = pd.DataFrame([{"ring": p["ring"], "tip": f"{shape['name']} · {p['kind']}",
                           "color": TC_RGB.get(p["level"], [107, 114, 128]) + [22]} for p in shape["winds"]])
    cones = pd.DataFrame([{"ring": p["ring"], "tip": f"{shape['name']} · {p['kind']}"} for p in shape["cones"]])
    paths = pd.DataFrame([{"path": p, "tip": f"{shape['name']} track"} for p in shape["paths"]])
    if not winds.empty:
        layers.append(pdk.Layer("PolygonLayer", winds, get_polygon="ring", get_fill_color="color",
                                stroked=False, pickable=True))
    if not cones.empty:
        layers.append(pdk.Layer("PolygonLayer", cones, get_polygon="ring", get_fill_color=[239, 68, 68, 40],
                                get_line_color=[239, 68, 68, 160], line_width_min_pixels=1.5, pickable=True))
    if not paths.empty:
        layers.append(pdk.Layer("PathLayer", paths, get_path="path", get_color=[127, 29, 29],
                                width_min_pixels=2, pickable=True))

layers.append(pdk.Layer("ScatterplotLayer", m[["lat", "lon", "color", "radius", "tip"]],
                        get_position="[lon, lat]", get_fill_color="color", get_radius="radius",
                        opacity=0.6, pickable=True))

if not wx.empty:
    w = wx.copy()
    w["color"] = w["risk"].map(WX_RGB)
    w["tip"] = (w["emoji"] + " " + w["name"] + " · " + w["temp_c"].astype(str) + "°C · " + w["conditions"]
                + "\nWind " + w["wind_kn"].astype(str) + " kn, gusts " + w["gust_kn"].astype(str)
                + " kn · waves " + w["wave_m"].astype(str) + " m · vis " + w["visibility_km"].astype(str) + " km"
                + "\nWeather risk: " + w["risk"])
    layers.append(pdk.Layer("ScatterplotLayer", w, get_position="[lon, lat]", get_fill_color="color",
                            get_radius=1, radius_min_pixels=6, radius_max_pixels=6, stroked=True,
                            get_line_color=[255, 255, 255], line_width_min_pixels=1.5, pickable=True))

if not tc.empty:
    t = tc.copy()
    t["color"] = t["alert"].map(TC_RGB).apply(lambda c: c if isinstance(c, list) else [107, 114, 128])
    t["tip"] = (t["name"] + " · GDACS " + t["alert"].fillna("") + "\n" + t["category"].fillna("")
                + "\n" + t["distance_km"].astype(str) + " km from " + t["nearest"])
    layers.append(pdk.Layer("ScatterplotLayer", t, get_position="[lon, lat]", get_fill_color="color",
                            get_radius=1, radius_min_pixels=10, radius_max_pixels=10, stroked=True, get_line_color=[0, 0, 0],
                            line_width_min_pixels=2, pickable=True))
    layers.append(pdk.Layer("TextLayer", t, get_position="[lon, lat]", get_text="name", get_size=13,
                            get_color=[127, 29, 29], get_pixel_offset=[0, 20]))

def map_legend(weather: bool, cyclones: bool) -> str:
    """Legend under the map: one row per layer shown."""
    def rgb(c):
        return f"rgb({c[0]},{c[1]},{c[2]})"

    def dot(c, size=10, ring="#fff", alpha=1.0):
        return (f'<span style="display:inline-block;width:{size}px;height:{size}px;border-radius:50%;'
                f'background:{rgb(c)};opacity:{alpha};border:1.5px solid {ring};vertical-align:middle;'
                f'margin:0 3px 0 10px"></span>')

    rows = ["<b>Disruptions</b> (big circles, size = severity)"
            + "".join(dot(SEV_RGB[k], 8 + 2 * k, rgb(SEV_RGB[k]), 0.6) + f"S{k}" for k in range(1, 6))]
    if weather:
        t = wcfg.get("thresholds", {})
        w, x = t.get("watch", {}), t.get("warning", {})
        rows.append("<b>Port weather</b> (small dots, hover for details)"
                    + dot(WX_RGB["ok"]) + "ok" + dot(WX_RGB["watch"])
                    + f"watch: wind ≥{w.get('wind_kn')} kn, waves ≥{w.get('wave_m')} m, vis &lt;{w.get('visibility_km')} km or thunderstorm"
                    + dot(WX_RGB["warning"])
                    + f"warning: wind ≥{x.get('wind_kn')} kn, waves ≥{x.get('wave_m')} m, vis &lt;{x.get('visibility_km')} km")
    if cyclones:
        rows.append("<b>Tropical cyclones</b> (GDACS alert)"
                    + "".join(dot(TC_RGB[k], 12, "#000") + k for k in ("Green", "Orange", "Red"))
                    + '<span style="display:inline-block;width:18px;border-top:2px solid rgb(127,29,29);'
                      'vertical-align:middle;margin:0 3px 0 10px"></span>track'
                    + '<span style="display:inline-block;width:14px;height:10px;background:rgba(239,68,68,.15);'
                      'border:1px solid rgba(239,68,68,.5);vertical-align:middle;margin:0 3px 0 10px"></span>forecast cone'
                    + '<span style="display:inline-block;width:14px;height:10px;background:rgba(249,115,22,.12);'
                      'vertical-align:middle;margin:0 3px 0 10px"></span>wind buffers (alert colour)')
    return ('<div style="font-size:12px;line-height:1.9;color:#374151">'
            + "<br>".join(rows) + '<br><span style="color:#6b7280">Weather: Open-Meteo · cyclones: GDACS</span></div>')


_, map_col, _ = st.columns([1, 3, 1])
with map_col:
    st.pydeck_chart(pdk.Deck(map_style=None, initial_view_state=view_state, layers=layers,
                             tooltip={"text": "{tip}"}), height=300)
    st.markdown(map_legend(show_wx, show_tc), unsafe_allow_html=True)
    if show_wx and wx_err:
        st.caption(f"⚠️ Port weather unavailable: {wx_err}")

if show_tc:
    radius = wcfg.get("cyclones", {}).get("alert_radius_km", 1000)
    st.subheader("Active tropical cyclones")
    if tc_err:
        st.warning(f"GDACS cyclone feed unavailable ({tc_err}). Retrying in {WX_TTL // 60} min.")
    elif tc.empty:
        st.write("No active tropical cyclones worldwide (GDACS).")
    if tc_missing:
        st.caption(f"⚠️ Track and forecast cone not loaded for {', '.join(tc_missing)}: GDACS did not answer "
                   f"in time. Retried automatically after {TRACK_RETRY_S // 60} min.")
    else:
        close = tc[tc["distance_km"] <= radius]
        for _, r in close.iterrows():
            st.error(f"🌀 **{r['name']}** is {r['distance_km']:,} km from **{r['nearest']}** "
                     f"— {r['category']} (GDACS {r['alert']})")
        st.dataframe(tc[["name", "alert", "wind_kn", "category", "nearest", "distance_km", "updated", "report"]],
                     column_config={"report": st.column_config.LinkColumn("GDACS", display_text="open"),
                                    "distance_km": st.column_config.NumberColumn("km to nearest port"),
                                    "wind_kn": st.column_config.NumberColumn("max wind (kn)")},
                     hide_index=True, width="stretch")

if show_wx and not wx.empty:
    with st.expander(f"🌤️ Port weather now — {int((wx['risk'] != 'ok').sum())} port(s) on watch/warning"):
        order = {"warning": 0, "watch": 1, "ok": 2}
        st.dataframe(wx.sort_values("risk", key=lambda s: s.map(order))[
                         ["risk", "emoji", "name", "conditions", "temp_c", "wind_kn", "gust_kn", "wind_dir", "wave_m",
                          "visibility_km", "observed"]],
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- tables
def full_height(n_rows: int) -> int:
    """Table height that shows every row, so the table itself never scrolls."""
    return (n_rows + 1) * 35 + 3


st.subheader("Events")
st.dataframe(
    leaders.assign(location=leaders["port_name"].fillna(leaders["chokepoint"]))[
        ["severity", "location", "event_type", "status", "title", "operational_impact", "published", "url"]],
    column_config={"url": st.column_config.LinkColumn("source", display_text="open"),
                   "severity": st.column_config.NumberColumn(format="S%d", width="small"),
                   "title": st.column_config.TextColumn(width="medium"),
                   "operational_impact": st.column_config.TextColumn(width="medium"),
                   "published": st.column_config.DatetimeColumn(format="DD MMM HH:mm")},
    hide_index=True, width="stretch", height=full_height(len(leaders)))

st.subheader("Exposed vessel calls")
if impacted.empty:
    st.write("No scheduled calls exposed.")
else:
    st.dataframe(impacted[["severity", "vessel", "voyage", "port_name", "eta", "exposure"]],
                 column_config={"eta": st.column_config.DatetimeColumn(format="DD MMM"),
                                "severity": st.column_config.NumberColumn(format="S%d")},
                 hide_index=True, width="stretch", height=full_height(len(impacted)))

with st.expander("All items incl. duplicates (audit trail)"):
    st.dataframe(view[["cluster_id", "uid", "source", "title", "severity", "confidence", "classifier"]],
                 hide_index=True, width="stretch")

show_sources()
