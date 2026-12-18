"""Vessel tracking page: find a ship (by name or MMSI, among the vessels in a monitored area now, or from the
vessel schedule), see its last known state and registered particulars, and where it has been (Open Waters AIS).

The tracked vessel's MMSI is kept in the URL (?mmsi=...), so a view can be bookmarked or shared.
"""
import html
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from port_monitor.ais import active_events, areas, credit_line, valid_imo
from port_monitor.config import load_config
from port_monitor.impact import load_schedule
from port_monitor.store import Store
from port_monitor.tracking import (LAND_URL, MAX_TRACK_DAYS, areas_on_track, date_window, fit_view, legs_over_land,
                                   load_land, match_imo, pick_interval, search_vessels, track_gpx, track_legs,
                                   vessel_details, vessel_track)

cfg = load_config()
acfg = cfg.get("ais", {})
REGION = (cfg.get("map", {}).get("latitude", 23), cfg.get("map", {}).get("longitude", 45))
DEMO_URL = "https://example.com/demo/"   # sample articles (as on the Dashboard): never shown next to real ships
STATE_RGB = {"under way": [2, 132, 199], "at anchor": [217, 70, 239], "moored": [30, 41, 59],   # as on the
             "stopped": [234, 179, 8], "aground": [190, 18, 60], "unknown": [148, 163, 184]}    # Dashboard map
TRACK_RGB = [29, 78, 216]
FIND = ["Name or MMSI", "In a monitored area now", "From my schedule"]

st.title("🚢 Vessel tracking")
st.caption("Find a ship and see where it has been: last known position, registered particulars, track history "
           "and the monitored ports and chokepoints it passed. Data from Open Waters AIS, free for personal, "
           "non-commercial use. Coverage has gaps (no receivers in parts of the Red Sea and Gulf). Not for navigation.")


# ---------------------------------------------------------------- cached API calls
# Failures are cached too (as on the Dashboard): calling again during a rate-limit penalty makes it longer.
@st.cache_data(ttl=120, show_spinner="Searching Open Waters AIS...")
def find(q: str):
    try:
        return *search_vessels(cfg, q, around=REGION), None
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), {}, str(e)


@st.cache_data(ttl=120, show_spinner="Loading vessel details...")
def details(mmsi: str):
    try:
        return *vessel_details(cfg, mmsi), None
    except Exception as e:  # noqa: BLE001
        return None, {}, str(e)


@st.cache_data(ttl=600, show_spinner="Loading track...")
def track(mmsi: str, start: date, end: date):
    t0, t1, _ = date_window(start, end)
    try:
        return *vessel_track(cfg, mmsi, t0, t1, interval=pick_interval(t1 - t0)), None
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), {}, {}, str(e)


@st.cache_resource(show_spinner="Loading coastline...")
def land():
    """(Natural Earth land polygons, error): positions are not joined where the straight line crosses land."""
    try:
        return load_land(acfg.get("land_url", LAND_URL), str(Path(cfg["storage"]["sqlite_path"]).parent / "land")), None
    except Exception as e:  # noqa: BLE001  (offline, or shapely missing: every leg is drawn solid)
        return None, str(e)


def pick_row(df: pd.DataFrame, cols: list[str], key: str, config: dict | None = None):
    """Table where clicking a row picks that vessel; returns its MMSI or None."""
    ev = st.dataframe(df[cols], on_select="rerun", selection_mode="single-row", hide_index=True, width="stretch",
                      key=key, column_config=config or {})
    rows = ev.selection.rows if ev is not None else []
    return str(df.iloc[rows[0]]["mmsi"]) if rows else None


def ago(minutes) -> str:
    if minutes is None or pd.isna(minutes):
        return "–"
    m = int(minutes)
    return f"{m} min ago" if m < 90 else f"{m / 60:.0f} h ago" if m < 48 * 60 else f"{m / 1440:.0f} days ago"


def num(x, fmt: str, unit: str = "") -> str:
    return "–" if x is None or pd.isna(x) else f"{x:{fmt}}{unit}"


schedule = load_schedule(str(Path(cfg["_root"]) / cfg["pipeline"]["schedule_path"]))
HIT_COLS = ["name", "mmsi", "imo", "flag", "type_label", "state", "near", "destination", "last_heard"]
HIT_CFG = {"type_label": st.column_config.TextColumn("type"), "last_heard": st.column_config.TextColumn("last heard"),
           "mmsi": st.column_config.NumberColumn(format="%d"), "imo": st.column_config.NumberColumn(format="%d")}

# ---------------------------------------------------------------- find a vessel
how = st.radio("Find a vessel", FIND, horizontal=True)
picked = None
if how == FIND[0]:
    q = st.text_input("Vessel name or MMSI", placeholder="e.g. MSC ANNA or 636025449",
                      help="Name prefix (any case) or the first digits of the MMSI; ships nearest the Middle East "
                           "come first. Looking up by IMO number needs an Open Waters feeder token.")
    if q.strip():
        hits, _, err = find(q.strip())
        if err:
            st.error(err)
        elif hits.empty:
            st.info(f"No vessel named or numbered '{q.strip()}' has been heard by Open Waters.")
        else:
            st.caption(f"{len(hits)} vessel(s) (at most 50). Click a row to track it.")
            picked = pick_row(hits.assign(last_heard=hits["age_min"].map(ago)), HIT_COLS, f"hits_{q.strip().upper()}", HIT_CFG)

elif how == FIND[1]:
    snap = Store(cfg["storage"]["sqlite_path"]).latest_ais()
    if snap.empty:
        st.info("No vessel snapshot yet: open the Dashboard with **Live vessel positions (AIS)** on, "
                "or run the pipeline, then come back.")
    else:
        taken = pd.to_datetime(snap["snapshot_at"].iloc[0], utc=True)
        f_area = st.multiselect("Area", sorted(snap["area"].unique()), placeholder="All monitored areas")
        shown = snap[snap["area"].isin(f_area)] if f_area else snap
        st.caption(f"{len(shown)} cargo ship(s) and tanker(s) in the last snapshot, {taken:%d %b %H:%M} UTC "
                   f"({ago((datetime.now(timezone.utc) - taken).total_seconds() / 60)}). Click a row to track it.")
        picked = pick_row(shown.sort_values(["area", "state", "name"]).reset_index(drop=True),
                          ["area", "name", "category", "state", "sog", "destination", "mmsi", "imo"],
                          f"snap_{'|'.join(f_area)}", HIT_CFG)

else:
    if "imo" not in schedule.columns:
        st.info("Add an `imo` column (7-digit IMO number) to the vessel schedule to pick your vessels here.")
    else:
        ours = schedule.assign(imo_ok=schedule["imo"].map(valid_imo)).dropna(subset=["imo_ok"])
        ours = ours.drop_duplicates("imo_ok")
        if ours.empty:
            st.info("No vessel in the schedule has a valid IMO number.")
        else:
            label = {f"{r.vessel} (IMO {int(r.imo_ok)})": (r.vessel, int(r.imo_ok)) for r in ours.itertuples()}
            choice = st.selectbox("Vessel from my schedule", list(label), index=None, placeholder="Choose a vessel")
            if choice:
                name, imo = label[choice]
                hits, _, err = find(str(name))
                same = match_imo(hits, imo) if not err else hits
                if err:
                    st.error(err)
                elif len(same) == 1:
                    picked = str(same.iloc[0]["mmsi"])
                elif len(same) > 1:   # a ship that changed flag keeps its IMO under a new MMSI
                    st.caption(f"{len(same)} MMSIs report IMO {imo}: pick one (most recently heard first).")
                    same = same.sort_values("age_min").reset_index(drop=True)
                    picked = pick_row(same.assign(last_heard=same["age_min"].map(ago)), HIT_COLS,
                                      f"ours_{imo}", HIT_CFG)
                else:
                    st.warning(f"No vessel named '{name}' with IMO {imo} has been heard by Open Waters"
                               + (f" ({len(hits)} with that name but another IMO)." if len(hits) else ".")
                               + " Try searching by name or MMSI.")

if picked and st.query_params.get("mmsi") != picked:
    st.query_params["mmsi"] = picked
mmsi = picked or st.query_params.get("mmsi")
if not mmsi:
    st.stop()

# ---------------------------------------------------------------- the vessel
st.divider()
det, det_credits, err = details(str(mmsi))
if err:
    st.error(err)
    st.stop()
if det is None:
    st.warning(f"Open Waters has never heard MMSI {mmsi}.")
    st.stop()

head, per = st.columns([2, 1], vertical_alignment="bottom")
head.subheader(f"{det['name'] or 'Unnamed vessel'} · MMSI {det['mmsi']}")
today = datetime.now(timezone.utc).date()
first_heard = pd.to_datetime(det["first_seen"], utc=True, errors="coerce")
earliest = min(first_heard.date() if pd.notna(first_heard) else today - timedelta(days=5 * 365), today)
days = per.date_input("Track dates (UTC)", value=(max(today - timedelta(days=7), earliest), today),
                      min_value=earliest, max_value=today, format="DD/MM/YYYY", key=f"dates_{mmsi}",
                      help=f"Any range from the day the vessel was first heard, up to {MAX_TRACK_DAYS} days. "
                           "Longer ranges are sampled more sparsely (at most ~1,000 positions).")
start_day, end_day = (days[0], days[-1]) if days else (today, today)   # one date picked so far: that day
t0, t1, clipped = date_window(start_day, end_day)
last_day = (t1 - timedelta(seconds=1)).date()
period = f"{t0:%d %b %Y}" + (f" – {last_day:%d %b %Y}" if last_day != t0.date() else "")
if clipped:
    st.caption(f"Tracks cover at most {MAX_TRACK_DAYS} days: showing {period}.")

k = st.columns(5)
k[0].metric("State", det["state"], help=f"AIS navigational status: {det['nav_status'] or 'not sent'}")
k[1].metric("Speed", num(det["sog"], ".1f", " kn"))
k[2].metric("Course", num(det["cog"], ".0f", "°"))
k[3].metric("Destination", det["destination"] or "–",
            help=f"{det['destination'] or 'Not sent'}, as typed by the crew. "
                 f"ETA {det['eta'] or 'not sent'} (month-day, no year).")
k[4].metric("Last heard", ago(det["age_min"]), help=det["seen"])
facts = [f"IMO {det['imo']}" if det["imo"] else "no IMO sent", f"call sign {det['callsign']}" if det["callsign"] else "",
         f"flag {det['flag']}" if det["flag"] else "", f"{det['type_label']} (type {det['ship_type']})"
         if det["ship_type"] is not None else "", f"{det['length']} × {det['beam']} m" if det["length"] else "",
         f"draught {det['draught']} m" if det["draught"] else "", f"near {det['near']}" if det["near"] else "",
         f"first heard {det['first_seen'][:10]}" if det["first_seen"] else ""]
st.caption(" · ".join(f for f in facts if f))

# in our schedule? (by IMO, as on the Dashboard)
if det["imo"] and "imo" in schedule.columns:
    calls = schedule[schedule["imo"].map(valid_imo) == valid_imo(det["imo"])]
    if not calls.empty:
        st.success(f"In your schedule as **{calls['vessel'].iloc[0]}**: {len(calls)} call(s).")
        st.dataframe(calls[["voyage", "service", "port_name", "eta", "transits"]].sort_values("eta"),
                     column_config={"eta": st.column_config.DatetimeColumn(format="DD MMM HH:mm")},
                     hide_index=True, width="stretch")

if det["particulars"]:
    with st.expander("📋 Registered particulars"):
        srcs = det["sources"]
        rows = []
        for field, value in det["particulars"].items():
            v = str(value)
            v = f"[link]({v})" if v.startswith("http") else v.replace("|", "/")
            src = det["provenance"].get(field, "")
            rows.append(f"| {field.replace('_', ' ')} | {v} | {srcs.get(src, {}).get('credit', src)} |")
        st.markdown("| Field | Value | Source |\n|---|---|---|\n" + "\n".join(rows))
        st.caption("Registered values can differ from what the ship reports on AIS (the AIS draught is this "
                   "voyage's). Sources: " + "; ".join(
                       f"[{s.get('credit', k)}]({s['url']}) ({s.get('license', 'see source')})" if s.get("url")
                       else f"{s.get('credit', k)} ({s.get('license', 'see source')})" for k, s in srcs.items()))

# ---------------------------------------------------------------- track
tr, meta, tr_credits, err = track(str(mmsi), start_day, end_day)
credit = credit_line({**det_credits, **tr_credits})
if err:
    st.error(f"Track unavailable: {err}")
    tr = pd.DataFrame()
elif tr.empty:
    st.info(f"No positions heard from this vessel in {period}. "
            f"Last heard {ago(det['age_min'])}" + (f" near {det['near']}." if det["near"] else "."))

passes = areas_on_track(tr, cfg) if not tr.empty else pd.DataFrame()
layers = []
if not passes.empty:  # boxes of the monitored areas it passed, under everything else
    bbox = {b["area"]: b["bbox"] for b in areas(cfg)}   # (minLat, minLon, maxLat, maxLon)
    polys = pd.DataFrame([{"ring": [[b[1], b[0]], [b[3], b[0]], [b[3], b[2]], [b[1], b[2]]],
                           "tip": f"{a} (monitored area)"} for a in passes["area"].unique() for b in [bbox[a]]])
    layers.append(pdk.Layer("PolygonLayer", polys, get_polygon="ring", get_fill_color=[29, 78, 216, 18],
                            get_line_color=[29, 78, 216, 90], line_width_min_pixels=1, pickable=True))

places = pd.DataFrame([{"lat": p["lat"], "lon": p["lon"], "label": p["name"], "tip": f"⚓ {p['name']}"} for p in cfg["ports"]]
                      + [{"lat": c["lat"], "lon": c["lon"], "label": c["name"], "tip": f"🌊 {c['name']}"}
                         for c in cfg["chokepoints"]])
layers.append(pdk.Layer("ScatterplotLayer", places, get_position="[lon, lat]", get_fill_color=[107, 114, 128, 160],
                        get_radius=1, radius_min_pixels=3, radius_max_pixels=3, pickable=True))
layers.append(pdk.Layer("TextLayer", places, get_position="[lon, lat]", get_text="label", get_size=3000,
                        size_units='"meters"', size_max_pixels=12, get_color=[75, 85, 99], get_pixel_offset=[0, 10],
                        font_settings={"sdf": True}, outline_width=2, outline_color=[255, 255, 255]))

if not tr.empty:
    t = tr.copy()
    t["color"] = t["state"].map(STATE_RGB).apply(lambda c: c if isinstance(c, list) else STATE_RGB["unknown"])
    t["tip"] = (t["time"].dt.strftime("%d %b %H:%M UTC").fillna("time unknown") + " · " + t["state"] + "\n"
                + t["sog"].map(lambda s: num(s, ".1f", " kn")) + " · course " + t["cog"].map(lambda s: num(s, ".0f", "°")))
    # positions joined only where the line could have been sailed: not across a coverage gap, nor where the
    # straight line between two reports crosses land (the vessel went around, or a position is wrong)
    land_idx, land_err = land()
    legs = track_legs(t, legs_over_land(t, land_idx, acfg.get("land_min_km", 1.0)))
    sea, over_land = legs[~legs["over_land"].astype(bool)], legs[legs["over_land"].astype(bool)]
    if not sea.empty:
        layers.append(pdk.Layer("PathLayer", sea[["path"]].assign(tip=f"{det['name']} track"), get_path="path",
                                get_color=TRACK_RGB, width_min_pixels=2, pickable=True))
    layers.append(pdk.Layer("ScatterplotLayer", t[["lat", "lon", "color", "tip"]], get_position="[lon, lat]",
                            get_fill_color="color", get_radius=1, radius_min_pixels=5, radius_max_pixels=5,
                            stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1, pickable=True))
    first = t.iloc[[0]].assign(tip="Start of period · " + t["tip"].iloc[0])
    layers.append(pdk.Layer("ScatterplotLayer", first, get_position="[lon, lat]", get_fill_color=[255, 255, 255],
                            get_line_color=TRACK_RGB, stroked=True, line_width_min_pixels=2, get_radius=1,
                            radius_min_pixels=7, radius_max_pixels=7, pickable=True))

if det["lat"] is not None:  # last known position, on top
    now_pt = pd.DataFrame([{"lat": det["lat"], "lon": det["lon"], "label": det["name"] or str(det["mmsi"]),
                            "color": STATE_RGB.get(det["state"], STATE_RGB["unknown"]),
                            "tip": f"🚢 {det['name']} · {det['state']} · {num(det['sog'], '.1f', ' kn')}\n"
                                   f"Last heard {ago(det['age_min'])}"}])
    layers.append(pdk.Layer("ScatterplotLayer", now_pt, get_position="[lon, lat]", get_fill_color="color",
                            get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=2, get_radius=1,
                            radius_min_pixels=10, radius_max_pixels=10, pickable=True))
    layers.append(pdk.Layer("TextLayer", now_pt, get_position="[lon, lat]", get_text="label", get_size=13,
                            font_weight='"bold"', get_color=[15, 23, 42], get_pixel_offset=[0, -16],
                            font_settings={"sdf": True}, outline_width=2, outline_color=[255, 255, 255]))

# frame the picked dates' track; the last known position only when they hold none (it may be months later)
if not tr.empty:
    lat, lon, zoom = fit_view(list(tr["lat"]), list(tr["lon"]))
else:
    lat, lon, zoom = fit_view([det["lat"]], [det["lon"]])
st.pydeck_chart(pdk.Deck(map_style=None, initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                         layers=layers, tooltip={"text": "{tip}"}), height=450, key=f"map_{mmsi}_{start_day}_{end_day}")


def dot(c, size=9, ring="#fff"):
    return (f'<span style="display:inline-block;width:{size}px;height:{size}px;border-radius:50%;'
            f'background:rgb({c[0]},{c[1]},{c[2]});border:1.5px solid {ring};vertical-align:middle;'
            f'margin:0 3px 0 10px"></span>')


def line():
    return (f'<span style="display:inline-block;width:18px;border-top:2px solid rgb({",".join(map(str, TRACK_RGB))});'
            'vertical-align:middle;margin:0 3px 0 10px"></span>')


st.markdown('<div style="font-size:12px;line-height:1.9;color:#374151"><b>Track</b>' + line() + "path heard"
            + " (not joined across land or coverage gaps: only the reported positions are shown)"
            + dot([255, 255, 255], 10, f"rgb({','.join(map(str, TRACK_RGB))})") + "start of period"
            + dot(STATE_RGB.get(det["state"], STATE_RGB["unknown"]), 13) + "last known position"
            + "<br><b>Positions</b> (hover for time and speed)"
            + "".join(dot(STATE_RGB[s]) + s for s in ("under way", "at anchor", "moored", "stopped"))
            + dot([107, 114, 128], 7) + "monitored port / chokepoint"
            + f'<br><span style="color:#6b7280">AIS: {html.escape(credit)}. Coastline: Natural Earth. '
              'Not for navigation.</span></div>',
            unsafe_allow_html=True)

if not tr.empty:
    every = meta.get("interval")
    st.caption(f"{len(tr)} position(s) from {tr['time'].min():%d %b %H:%M} to {tr['time'].max():%d %b %H:%M} UTC"
               + (f", at most one every {every // 60} min" if every else "")
               + (f", {tr['segment'].max()} coverage gap(s) left undrawn" if tr["segment"].max() else "")
               + (f", {len(over_land)} stretch(es) not joined where the line between reports would cross land"
                  if len(over_land) else "")
               + (f" (land check unavailable: {land_err})" if land_err else "")
               + (". Cap reached: only the newest positions are shown, pick a shorter range for the start."
                  if meta.get("truncated") else "."))

    st.subheader("Monitored ports & chokepoints on this track")
    if passes.empty:
        st.write(f"None in {period}.")
    else:
        ev = Store(cfg["storage"]["sqlite_path"]).events_df(days=30)
        labels = active_events(ev[~ev["url"].str.startswith(DEMO_URL)])
        passes["active_event"] = [labels.get((k, a), "") for a, k in zip(passes["area"], passes["area_kind"])]
        st.dataframe(passes.sort_values("entered", ascending=False),
                     column_config={"entered": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
                                    "left": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
                                    "area_kind": st.column_config.TextColumn("kind"),
                                    "stopped": st.column_config.CheckboxColumn("stopped there"),
                                    "min_sog": st.column_config.NumberColumn("min speed (kn)"),
                                    "active_event": st.column_config.TextColumn("active disruption (live news)")},
                     hide_index=True, width="stretch")
        st.caption("First and last position heard inside each area's box (the same boxes as the Dashboard's vessel "
                   "snapshot). A pass shorter than the sampling interval can be missed.")

    st.subheader("Speed over ground")
    st.line_chart(tr, x="time", y="sog", x_label="Time (UTC)", y_label="Speed (kn)", color="#1d4ed8", height=220)

    with st.expander("Track positions"):
        st.dataframe(tr.drop(columns="segment").sort_values("time", ascending=False),
                     column_config={"time": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm")},
                     hide_index=True, width="stretch")
        name = (det["name"] or str(det["mmsi"])).replace(" ", "_")
        c1, c2 = st.columns(2)
        c1.download_button("Download CSV", tr.to_csv(index=False).encode(), f"{name}_track.csv", "text/csv")
        c2.download_button("Download GPX", track_gpx(tr, det["name"] or str(det["mmsi"]), credit).encode(),
                           f"{name}_track.gpx", "application/gpx+xml",
                           help="For Google Earth, OpenCPN or any GPS tool.")
