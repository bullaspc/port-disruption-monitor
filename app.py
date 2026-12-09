"""Streamlit dashboard:  streamlit run app.py"""
import os
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from port_monitor.config import chokepoint_lookup, load_config, port_lookup
from port_monitor.impact import exposure_totals, find_impacted, load_schedule
from port_monitor.pipeline import run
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

events = Store(cfg["storage"]["sqlite_path"]).events_df(days=days)
if events.empty:  # fresh container (Streamlit Cloud storage is ephemeral): seed with demo data
    with st.spinner("First load: running demo pipeline..."):
        run(cfg, demo=True, use_llm=use_llm, send_alerts=False)
    events = Store(cfg["storage"]["sqlite_path"]).events_df(days=days)
    if events.empty:
        st.info("No events found.")
        st.stop()

types = st.sidebar.multiselect("Event type", sorted(events["event_type"].unique()))
view = events[events["severity"] >= min_sev]
if types:
    view = view[view["event_type"].isin(types)]
leaders = view.drop_duplicates("cluster_id")
schedule = load_schedule(str(Path(cfg["_root"]) / cfg["pipeline"]["schedule_path"]))
impacted = find_impacted(view, schedule, cfg["pipeline"]["impact_horizon_days"])
n_vessels, n_containers = exposure_totals(impacted)

# ---------------------------------------------------------------- KPIs
st.title("Middle East port & chokepoint disruptions")
k = st.columns(4)
k[0].metric("Distinct events", len(leaders))
k[1].metric("Severity ≥ 4", int((leaders["severity"] >= 4).sum()))
k[2].metric("Vessels exposed", n_vessels)
k[3].metric("Containers exposed", f"{n_containers:,}")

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
st.pydeck_chart(pdk.Deck(
    map_style=None,
    initial_view_state=pdk.ViewState(latitude=23, longitude=46, zoom=3.6),
    layers=[pdk.Layer("ScatterplotLayer", m[["lat", "lon", "color", "radius", "place", "title", "severity"]],
                      get_position="[lon, lat]", get_fill_color="color", get_radius="radius",
                      opacity=0.6, pickable=True)],
    tooltip={"text": "{place} · S{severity}\n{title}"}), height=420)

# ---------------------------------------------------------------- tables
left, right = st.columns([3, 2])
with left:
    st.subheader("Events")
    st.dataframe(
        leaders.assign(location=leaders["port_name"].fillna(leaders["chokepoint"]))[
            ["severity", "location", "event_type", "status", "title", "operational_impact", "published", "url"]],
        column_config={"url": st.column_config.LinkColumn("source", display_text="open"),
                       "severity": st.column_config.NumberColumn(format="S%d"),
                       "published": st.column_config.DatetimeColumn(format="DD MMM HH:mm")},
        hide_index=True, width="stretch")
with right:
    st.subheader("Exposed vessel calls")
    if impacted.empty:
        st.write("No scheduled calls exposed.")
    else:
        st.dataframe(impacted[["severity", "vessel", "voyage", "port_name", "eta", "exposure", "containers"]],
                     column_config={"eta": st.column_config.DatetimeColumn(format="DD MMM"),
                                    "severity": st.column_config.NumberColumn(format="S%d")},
                     hide_index=True, width="stretch")

with st.expander("All items incl. duplicates (audit trail)"):
    st.dataframe(view[["cluster_id", "uid", "source", "title", "severity", "confidence", "classifier"]],
                 hide_index=True, width="stretch")
