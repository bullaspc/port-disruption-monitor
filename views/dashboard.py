"""Dashboard page (opened from app.py:  streamlit run app.py)"""
import html
import os
import time
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from port_monitor.config import chokepoint_lookup, load_config, port_lookup
from port_monitor.impact import exposed_vessels, find_impacted, load_schedule
import json

from port_monitor.ingest import gdelt_file_urls, gdelt_mode, gdelt_requests, rss_feeds
from port_monitor.pipeline import STAGES, _cyclones, _port_weather, run
from port_monitor.report import build_digest, executive_summary, send_email, smtp_configured
from port_monitor.store import Store
from port_monitor.weather import fetch_cyclone_geometry, fetch_cyclones, fetch_port_weather

cfg = load_config()
SEV_RGB = {1: [107, 114, 128], 2: [37, 99, 235], 3: [217, 119, 6], 4: [220, 38, 38], 5: [127, 29, 29]}

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚓ Port Disruption Monitor")
    demo = st.toggle("Demo mode (sample news)", value=True)
    use_llm = st.toggle("Classify with Claude", value=bool(os.getenv("ANTHROPIC_API_KEY")),
                        help="Needs ANTHROPIC_API_KEY. Off = rule-based heuristic.")
    run_now = st.button("▶ Run pipeline now", type="primary", width="stretch")
    if st.button("Reset database", width="stretch"):
        Path(cfg["storage"]["sqlite_path"]).unlink(missing_ok=True)
        st.rerun()
    st.divider()
    days = st.slider("Look back (days)", 1, 30, 7)
    min_sev = st.slider("Minimum severity", 1, 5, 2)
    wcfg = cfg.get("weather", {})
    show_wx = st.toggle("Live port weather", value=wcfg.get("enabled", False))
    show_tc = st.toggle("Live tropical cyclones", value=wcfg.get("cyclones", {}).get("enabled", False))
    acfg = cfg.get("ais", {})
    show_ais = st.toggle("Live vessel positions (AIS)", value=acfg.get("enabled", False),
                         help="Cargo ships and tankers around each port and chokepoint, from Open Waters AIS.")
    if show_ais:
        with st.expander("🚢 Vessel filters"):
            f_state = st.multiselect("State", ["under way", "at anchor", "moored", "stopped", "aground", "unknown"],
                                     placeholder="All")
            f_cat = st.multiselect("Type", ["cargo", "tanker", "other", "unknown"], placeholder="All")
            f_area = st.multiselect("Area", [x["name"] for x in cfg["ports"] + cfg["chokepoints"]], placeholder="All")
            f_text = st.text_input("Name, MMSI or IMO contains")
            f_ours = st.checkbox("Only vessels in my schedule (by IMO)")
            show_names = st.toggle("Vessel names on map", value=True,
                                   help="Small labels that appear as you zoom in to a port.")

# ---------------------------------------------------------------- search progress
STAGE_LABEL = {"collect": "Searching sources", "filter": "Pre-filtering", "classify": "Classifying",
               "report": "Exposure, weather & digest"}
STAGE_WEIGHT = {"collect": 0.55, "filter": 0.03, "classify": 0.27, "report": 0.15}  # share of the bar


def run_with_progress(demo: bool, title: str):
    """Run the pipeline with a live, stage-by-stage progress panel. Returns run stats, or None on failure."""
    started = time.monotonic()
    state: dict[str, tuple[int, int, str]] = {}
    with st.status(title, expanded=True) as box:
        bar = st.progress(0.0, text="Starting...")
        checklist = st.empty()

        def on_progress(stage: str, done: int, total: int, detail: str = ""):
            state[stage] = (done, total, detail)
            frac = sum(STAGE_WEIGHT[k] * (state[k][0] / state[k][1] if state[k][1] else 1)
                       for k in STAGES if k in state)
            count = f" {done}/{total}" if total > 1 else ""
            short = detail if len(detail) <= 90 else detail[:87] + "..."
            bar.progress(min(frac, 1.0), text=f"**{STAGE_LABEL[stage]}{count}** · {short}")
            rows = []
            for k in STAGES:
                if k not in state:
                    rows.append(f"- ▫️ {STAGE_LABEL[k]}")
                    continue
                d, t, det = state[k]
                current = k == stage and d < t
                rows.append(f"- {'⏳' if current else '✅'} **{STAGE_LABEL[k]}**"
                            f"{f' ({d}/{t})' if current and t > 1 else ''} — {det}")
            checklist.markdown("\n".join(rows))

        try:
            stats = run(cfg, demo=demo, use_llm=use_llm, send_alerts=False, progress=on_progress)
        except Exception as e:  # noqa: BLE001  show it instead of a blank page
            box.update(label=f"Search failed: {e}", state="error", expanded=True)
            st.exception(e)
            return None
        secs = time.monotonic() - started
        bar.progress(1.0, text=f"Done in {secs:.0f} s")
        failed = f" · {stats['sources_failed']} source(s) failed, see Sources searched" if stats["sources_failed"] else ""
        box.update(label=f"Search complete in {secs:.0f} s: {stats['relevant_new']} new relevant item(s), "
                         f"{stats['distinct_new']} distinct event(s) · classifier: {stats['classifier']}{failed}",
                   state="complete", expanded=False)
    return stats


if run_now:
    run_with_progress(demo, "Searching demo news..." if demo else "Searching live news...")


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
        st.markdown("**Enabled for live mode**")
        configured = [{"type": "Google News" if f.get("google_news") else "RSS", "name": f["name"], "url": f["url"]}
                      for f in rss_feeds(cfg)]
        if cfg["sources"].get("ukmto", {}).get("enabled"):
            configured.append({"type": "Official", "name": "UKMTO incidents", "url": cfg["sources"]["ukmto"]["url"]})
        if cfg["sources"]["gdelt"]["enabled"]:
            files = gdelt_mode(cfg) == "files"
            if files:
                urls = gdelt_file_urls(cfg)
                configured.append({"type": "GDELT", "name": f"GDELT GKG files ({len(urls)} x 15 min)",
                                   "url": urls[0][1]})
            if not files or cfg["sources"]["gdelt"].get("api_fallback", True):
                configured += [{"type": "GDELT", "name": label + (" (API fallback)" if files else ""), "url": url}
                               for label, url in gdelt_requests(cfg)]
        st.dataframe(pd.DataFrame(configured), column_config={"url": st.column_config.LinkColumn("url")},
                     hide_index=True, width="stretch")
        st.page_link("views/admin.py", label="Switch sources on/off or add feeds in Sources admin", icon="⚙️")
        st.caption("Ports and keywords are edited in config.yaml. Article links are in the Events table.")


DEMO_URL = "https://example.com/demo/"   # sample articles live under this prefix


def load_events():
    ev = Store(cfg["storage"]["sqlite_path"]).events_df(days=days)
    is_demo = ev["url"].str.startswith(DEMO_URL)
    return ev[is_demo] if demo else ev[~is_demo]   # never mix demo and live news


events = load_events()
if events.empty and demo:  # fresh container (Streamlit Cloud storage is ephemeral): seed demo data
    run_with_progress(True, "First load: running the demo pipeline...")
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
m["fill"] = m["color"].apply(lambda c: [*c, 45])     # translucent: what is underneath stays readable
m["radius"] = 8 + 4 * m["severity"]                  # pixels, so circles do not swallow a zoomed-in port
m["place"] = m["port_name"].fillna(m["chokepoint"])
m["tip"] = m["place"] + " · S" + m["severity"].astype(str) + "\n" + m["title"]
# NB pydeck evaluates bare string arguments as JS expressions: literal strings need inner quotes ('"pixels"').
# Opens on the configured region, never re-centred on the events shown; "Map focus" zooms to one place
mv = cfg.get("map", {})
focus_opts = {"Whole region": None, **{f"⚓ {p['name']}": (p["lat"], p["lon"], 9.5) for p in cfg["ports"]},
              **{f"🌊 {c['name']}": (c["lat"], c["lon"], 6.5) for c in cfg["chokepoints"]}}
focus = focus_opts[st.selectbox("Map focus", list(focus_opts), help="Zoom to a port to see the vessels there.")]
view_state = (pdk.ViewState(latitude=focus[0], longitude=focus[1], zoom=focus[2]) if focus else
              pdk.ViewState(latitude=mv.get("latitude", 23), longitude=mv.get("longitude", 45), zoom=mv.get("zoom", 3.0)))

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
def cyclones():
    try:
        tc = fetch_cyclones(cfg["ports"])
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), [], str(e)
    shapes = []
    for _, r in tc.iterrows():
        try:
            shapes.append({"name": r["name"], **fetch_cyclone_geometry(r["eventid"], r["episodeid"])})
        except Exception:  # noqa: BLE001  (track is a nice-to-have; the storm centre is still shown)
            pass
    return tc, shapes, None


AIS_TTL = 60 * acfg.get("refresh_minutes", 15)
AIS_RGB = {"under way": [2, 132, 199], "at anchor": [217, 70, 239], "moored": [30, 41, 59],
           "stopped": [234, 179, 8], "aground": [190, 18, 60], "unknown": [148, 163, 184]}


@st.cache_data(ttl=AIS_TTL, show_spinner=False)
def ais_snapshot():
    """(vessels, credit line, error). Each live fetch is also saved to the snapshot history."""
    from port_monitor.ais import credit_line, fetch_snapshot
    try:
        snap, credits = fetch_snapshot(cfg)
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), "", str(e)
    Store(cfg["storage"]["sqlite_path"]).save_ais(snap, acfg.get("keep_days", 30))
    return snap, credit_line(credits, snap), None


def filter_vessels(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the sidebar vessel filters (empty selection = all)."""
    if df.empty:
        return df
    keep = pd.Series(True, index=df.index)
    for col, sel in (("state", f_state), ("category", f_cat), ("area", f_area)):
        if sel:
            keep &= df[col].isin(sel)
    if f_text.strip():
        q = f_text.strip().upper()
        keep &= (df["name"].fillna("").str.upper().str.contains(q, regex=False)
                 | df["mmsi"].astype(str).str.contains(q, regex=False)
                 | df["imo"].astype("Int64").astype(str).str.contains(q, regex=False))
    if f_ours:
        from port_monitor.ais import scheduled_in_snapshot
        keep &= df.index.isin(scheduled_in_snapshot(df, schedule).index)
    return df[keep]


layers = []
ais, ais_credit, ais_err = ais_snapshot() if show_ais else (pd.DataFrame(), "", None)
ais_total = len(ais)
ais = filter_vessels(ais) if show_ais else ais
wx, wx_err = port_weather() if show_wx else (pd.DataFrame(), None)
tc, tc_shapes, tc_err = cyclones() if show_tc else (pd.DataFrame(), [], None)

for shape in tc_shapes:  # cone / wind field / track below the markers
    polys = pd.DataFrame([{"ring": p["ring"], "tip": f"{shape['name']} · {p['kind']}"} for p in shape["polygons"]])
    paths = pd.DataFrame([{"path": p, "tip": f"{shape['name']} track"} for p in shape["paths"]])
    if not polys.empty:
        layers.append(pdk.Layer("PolygonLayer", polys, get_polygon="ring", get_fill_color=[239, 68, 68, 25],
                                get_line_color=[239, 68, 68, 120], line_width_min_pixels=1, pickable=True))
    if not paths.empty:
        layers.append(pdk.Layer("PathLayer", paths, get_path="path", get_color=[127, 29, 29],
                                width_min_pixels=2, pickable=True))

layers.append(pdk.Layer("ScatterplotLayer", m[["lat", "lon", "color", "fill", "radius", "tip"]],
                        get_position="[lon, lat]", get_fill_color="fill", get_line_color="color",
                        get_radius="radius", radius_units='"pixels"', stroked=True, line_width_min_pixels=2.5,
                        pickable=True))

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

if not ais.empty:  # on top of everything but the cyclone markers; grows a little as you zoom in
    a = ais.copy()
    a["color"] = a["state"].map(AIS_RGB).apply(lambda c: c if isinstance(c, list) else AIS_RGB["unknown"])
    a["tip"] = ("🚢 " + a["name"].replace("", "unnamed") + " · " + a["category"] + " · " + a["state"]
                + "\n" + a["sog"].fillna(0).astype(str) + " kn · to " + a["destination"].fillna("?").astype(str)
                + " · seen " + a["age_min"].fillna(-1).astype(int).astype(str) + " min ago")
    layers.append(pdk.Layer("ScatterplotLayer", a[["lat", "lon", "color", "tip"]], get_position="[lon, lat]",
                            get_fill_color="color", get_radius=400, radius_min_pixels=3.5, radius_max_pixels=8,
                            stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1, pickable=True))
    if show_names:  # size in metres: invisible at region scale, ~10 px when zoomed to a port
        a["label"] = a["name"].where(a["name"].fillna("") != "", a["mmsi"].astype(str))
        layers.append(pdk.Layer("TextLayer", a[["lat", "lon", "label"]], get_position="[lon, lat]",
                                get_text="label", get_size=2000, size_units='"meters"', size_max_pixels=13,
                                font_weight='"bold"',
                                get_color=[15, 23, 42], get_pixel_offset=[0, -12], get_alignment_baseline="'bottom'",
                                font_settings={"sdf": True}, outline_width=2, outline_color=[255, 255, 255]))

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

def map_legend(weather: bool, cyclones: bool, vessels: bool = False) -> str:
    """Legend under the map: one row per layer shown."""
    def rgb(c):
        return f"rgb({c[0]},{c[1]},{c[2]})"

    def dot(c, size=10, ring="#fff", alpha=1.0):
        return (f'<span style="display:inline-block;width:{size}px;height:{size}px;border-radius:50%;'
                f'background:{rgb(c)};opacity:{alpha};border:1.5px solid {ring};vertical-align:middle;'
                f'margin:0 3px 0 10px"></span>')

    def ring(c, size):
        return (f'<span style="display:inline-block;width:{size}px;height:{size}px;border-radius:50%;'
                f'background:rgba({c[0]},{c[1]},{c[2]},.18);border:2.5px solid {rgb(c)};vertical-align:middle;'
                f'margin:0 3px 0 10px"></span>')

    rows = ["<b>Disruptions</b> (rings, size = severity)"
            + "".join(ring(SEV_RGB[k], 8 + 2 * k) + f"S{k}" for k in range(1, 6))]
    if weather:
        t = wcfg.get("thresholds", {})
        w, x = t.get("watch", {}), t.get("warning", {})
        rows.append("<b>Port weather</b> (small dots, hover for details)"
                    + dot(WX_RGB["ok"]) + "ok" + dot(WX_RGB["watch"])
                    + f"watch: wind ≥{w.get('wind_kn')} kn, waves ≥{w.get('wave_m')} m, vis &lt;{w.get('visibility_km')} km or thunderstorm"
                    + dot(WX_RGB["warning"])
                    + f"warning: wind ≥{x.get('wind_kn')} kn, waves ≥{x.get('wave_m')} m, vis &lt;{x.get('visibility_km')} km")
    if vessels:
        rows.append("<b>Vessels (AIS)</b> (cargo ships &amp; tankers; pick a port in Map focus)"
                    + "".join(dot(AIS_RGB[k], 9) + k for k in ("under way", "at anchor", "moored", "stopped")))
    if cyclones:
        rows.append("<b>Tropical cyclones</b> (GDACS alert)"
                    + "".join(dot(TC_RGB[k], 12, "#000") + k for k in ("Green", "Orange", "Red"))
                    + '<span style="display:inline-block;width:18px;border-top:2px solid rgb(127,29,29);'
                      'vertical-align:middle;margin:0 3px 0 10px"></span>track'
                    + '<span style="display:inline-block;width:14px;height:10px;background:rgba(239,68,68,.15);'
                      'border:1px solid rgba(239,68,68,.5);vertical-align:middle;margin:0 3px 0 10px"></span>forecast cone')
    return ('<div style="font-size:12px;line-height:1.9;color:#374151">'
            + "<br>".join(rows) + '<br><span style="color:#6b7280">Weather: Open-Meteo · cyclones: GDACS'
            + (f" · AIS: {html.escape(ais_credit)}" if vessels and ais_credit else "") + "</span></div>")


_, map_col, _ = st.columns([1, 3, 1])
with map_col:
    st.pydeck_chart(pdk.Deck(map_style=None, initial_view_state=view_state, layers=layers,
                             tooltip={"text": "{tip}"}), height=450 if focus else 300)
    st.markdown(map_legend(show_wx, show_tc, show_ais and not ais.empty), unsafe_allow_html=True)
    if show_wx and wx_err:
        st.caption(f"⚠️ Port weather unavailable: {wx_err}")
    if show_ais and ais_err:
        st.caption(f"⚠️ Vessel positions unavailable: {ais_err}")
    elif show_ais and ais_total and ais.empty:
        st.caption(f"No vessels match the sidebar filters ({ais_total} in the snapshot).")

if show_tc:
    radius = wcfg.get("cyclones", {}).get("alert_radius_km", 1000)
    st.subheader("Active tropical cyclones")
    if tc_err:
        st.warning(f"GDACS cyclone feed unavailable ({tc_err}). Retrying in {WX_TTL // 60} min.")
    elif tc.empty:
        st.write("No active tropical cyclones worldwide (GDACS).")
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

if show_ais and not ais.empty:
    from port_monitor.ais import area_summary, scheduled_in_snapshot
    summ = area_summary(ais, view)
    with st.expander(f"🚢 Vessels in monitored areas now — {len(ais)} cargo ships & tankers"
                     + (f" (filtered from {ais_total})" if len(ais) < ais_total else "")
                     + f", {int(summ['at_anchor'].sum())} at anchor"):
        st.caption("At-anchor counts off a port are a congestion signal. Snapshot taken "
                   f"{pd.to_datetime(ais['snapshot_at'].iloc[0]):%d %b %H:%M} UTC, refreshed every "
                   f"{AIS_TTL // 60} min. Coverage has gaps (no receivers in parts of the Red Sea and Gulf). "
                   f"Source: {ais_credit}. Not for navigation.")
        st.dataframe(summ, hide_index=True, width="stretch")
        ours = scheduled_in_snapshot(ais, schedule)
        if "imo" not in schedule.columns:
            st.caption("Add an `imo` column to the vessel schedule to spot your vessels in this snapshot.")
        elif not ours.empty:
            st.markdown("**Scheduled vessels seen:** " + ", ".join(
                f"{r.scheduled_as} (IMO {r.imo}) @ {r.area} ({r.state})" for r in ours.itertuples()))
        st.dataframe(ais[["area", "name", "category", "state", "sog", "destination", "eta", "draught", "flag",
                          "age_min", "mmsi", "imo"]].sort_values(["area", "state"]),
                     hide_index=True, width="stretch")
        st.page_link("views/vessels.py", label="See where one of these vessels has been in Vessel tracking", icon="🚢")

# ---------------------------------------------------------------- tables
def full_height(n_rows: int) -> int:
    """Table height that shows every row, so the table itself never scrolls."""
    return (n_rows + 1) * 35 + 3


def sev_label(df: pd.DataFrame) -> pd.DataFrame:
    """Severity as text ("S4"): it is an ordinal label, and a NumberColumn lets viewers reformat it as currency."""
    return df.assign(severity="S" + df["severity"].astype(int).astype(str))


st.subheader("Events")
st.dataframe(
    sev_label(leaders).assign(location=leaders["port_name"].fillna(leaders["chokepoint"]))[
        ["severity", "location", "event_type", "status", "title", "operational_impact", "published", "url"]],
    column_config={"url": st.column_config.LinkColumn("source", display_text="open"),
                   "severity": st.column_config.TextColumn(width="small"),
                   "title": st.column_config.TextColumn(width="medium"),
                   "operational_impact": st.column_config.TextColumn(width="medium"),
                   "published": st.column_config.DatetimeColumn(format="DD MMM HH:mm")},
    hide_index=True, width="stretch", height=full_height(len(leaders)))

st.subheader("Exposed vessel calls")
if impacted.empty:
    st.write("No scheduled calls exposed.")
else:
    st.dataframe(sev_label(impacted)[["severity", "vessel", "voyage", "port_name", "eta", "exposure"]],
                 column_config={"eta": st.column_config.DatetimeColumn(format="DD MMM"),
                                "severity": st.column_config.TextColumn(width="small")},
                 hide_index=True, width="stretch", height=full_height(len(impacted)))

with st.expander("All items incl. duplicates (audit trail)"):
    cols = ["cluster_id", "dedupe_decision", "dedupe_reason", "related_cluster", "closed_by", "uid", "source", "title",
            "severity", "confidence", "classifier", "article_type"]
    st.dataframe(sev_label(view)[[c for c in cols if c in view.columns]].sort_values("cluster_id"),
                 hide_index=True, width="stretch")

show_sources()
