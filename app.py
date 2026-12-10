"""Streamlit dashboard:  streamlit run app.py"""
import os
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from port_monitor.config import chokepoint_lookup, load_config, port_lookup
from port_monitor.impact import exposed_vessels, find_impacted, load_schedule
import json

from port_monitor.ingest import gdelt_requests, rss_feeds
from port_monitor.pipeline import run
from port_monitor.report import build_digest, executive_summary, send_email, smtp_configured
from port_monitor.store import Store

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
        if cfg["sources"]["gdelt"]["enabled"]:
            configured += [{"type": "GDELT", "name": label, "url": url} for label, url in
                           gdelt_requests(cfg)]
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
                    summary = executive_summary(view, impacted, cfg["llm"]["model"])
                    path = build_digest(view, impacted, summary,
                                        str(Path(cfg["storage"]["sqlite_path"]).parent))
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
view_state = pdk.ViewState(latitude=23, longitude=46, zoom=3.6)
if len(m) > 1:  # centre and zoom on the events shown
    view_state = pdk.data_utils.compute_view(m[["lon", "lat"]], view_proportion=1)
    view_state.zoom = min(view_state.zoom - 0.4, 6)  # margin so edge markers are not clipped
elif len(m) == 1:
    view_state = pdk.ViewState(latitude=m["lat"].iloc[0], longitude=m["lon"].iloc[0], zoom=5)
_, map_col, _ = st.columns([1, 3, 1])
with map_col:
    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=view_state,
        layers=[pdk.Layer("ScatterplotLayer", m[["lat", "lon", "color", "radius", "place", "title", "severity"]],
                          get_position="[lon, lat]", get_fill_color="color", get_radius="radius",
                          opacity=0.6, pickable=True)],
        tooltip={"text": "{place} · S{severity}\n{title}"}), height=300)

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
