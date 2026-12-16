"""Admin: switch news sources on/off and add, edit or remove feeds, outlets and queries; choose the
monitored ports and chokepoints and add or edit ports.

Saved to output/sources_admin.json and output/ports_admin.json and applied over config.yaml by
load_config(), so both the dashboard and the scheduled `python run.py` use them. Demo mode always uses
the offline sample articles.
"""
import hmac
import os
import re
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st
import yaml

from port_monitor.config import (apply_sources_overlay, load_config, ports_path, reset_ports, reset_sources, save_ports,
                                 save_sources, sources_path)
from port_monitor.ingest import fetch_rss, gdelt_file_urls, gdelt_mode, gdelt_requests, rss_feeds

EDITORS = ("ed_rss", "ed_sites", "ed_queries")  # data_editor keys, cleared after save/reset
SCOPES = {"outlets + open web": "queries", "open web only": "open_web_queries"}

st.title("⚙️ Admin")

# ---------------------------------------------------------------- access
password = os.getenv("ADMIN_PASSWORD", "")
if password and not st.session_state.get("admin_ok"):
    entered = st.text_input("Admin password", type="password")
    if entered and hmac.compare_digest(entered.encode(), password.encode()):
        st.session_state.admin_ok = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    st.stop()

cfg = load_config()
defaults = load_config(use_overrides=False)["sources"]
src = cfg["sources"]
gn = src.get("google_news", {})

if msg := st.session_state.pop("admin_msg", None):
    st.success(msg)
saved_at = cfg.get("_sources_saved_at")
st.caption(
    (f"Using settings saved here on {pd.Timestamp(saved_at):%d %b %Y %H:%M} UTC." if saved_at
     else "Using the defaults from config.yaml.")
    + " Applies to live mode (dashboard and the scheduled `run.py`); demo mode always uses the sample articles."
    + ("" if password else " Anyone with the app link can open this page: set `ADMIN_PASSWORD` in the app "
                           "secrets to restrict it."))

# ---------------------------------------------------------------- groups
st.subheader("Source groups")
c = st.columns(4)
gdelt_on = c[0].toggle("GDELT", value=src["gdelt"].get("enabled", False),
                       help="Raw GKG 15-minute files first (titles + themes + locations); the DOC API (1 query every 5 s) is the fallback. Set sources.gdelt.mode in config.yaml.")
ukmto_on = c[1].toggle("UKMTO incidents", value=src.get("ukmto", {}).get("enabled", False),
                       help="Official UKMTO JSON API. Cloudflare blocks most cloud hosts (HTTP 403).")
gn_on = c[2].toggle("Google News searches", value=gn.get("enabled", False),
                    help="Search feeds for outlets without RSS (Reuters, Lloyd's List, ...) and the open web.")
open_web = c[3].toggle("Also search the open web", value=gn.get("open_web", True),
                       help="Run each query once more without a site: restriction.")


# ---------------------------------------------------------------- tables
def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()


def _flag(v) -> bool:
    return True if v is None or (isinstance(v, float) and pd.isna(v)) else bool(v)


ON = st.column_config.CheckboxColumn("on", default=True, width="small")

st.subheader("RSS feeds")
rss_df = pd.DataFrame([{"on": f.get("enabled", True), "name": f["name"], "url": f["url"]} for f in src.get("rss", [])],
                      columns=["on", "name", "url"])
rss_ed = st.data_editor(rss_df, key="ed_rss", num_rows="dynamic", hide_index=True, width="stretch",
                        column_config={"on": ON, "name": st.column_config.TextColumn(required=True),
                                       "url": st.column_config.TextColumn("feed URL", required=True, width="large")})

st.subheader("Google News: outlets")
st.caption("Each query below runs once per enabled outlet as a `site:` search. Titles and a short snippet only.")
sites_df = pd.DataFrame([{"on": x.get("enabled", True), "name": x["name"], "domain": x["domain"]}
                         for x in gn.get("sites", [])], columns=["on", "name", "domain"])
sites_ed = st.data_editor(sites_df, key="ed_sites", num_rows="dynamic", hide_index=True, width="stretch",
                          column_config={"on": ON, "name": st.column_config.TextColumn(required=True),
                                         "domain": st.column_config.TextColumn(required=True, help="e.g. reuters.com")})

st.subheader("Google News: queries")
st.caption("Google News search syntax: `OR`, quotes and parentheses. Each feed returns at most ~100 items, so keep "
           "queries narrow. *open web only* queries are not repeated per outlet.")


def _query_rows(group: str, scope: str) -> list[dict]:
    rows = []
    for name, q in (gn.get(group) or {}).items():
        on = q.get("enabled", True) if isinstance(q, dict) else True
        rows.append({"on": on, "name": name, "scope": scope, "query": q["query"] if isinstance(q, dict) else q})
    return rows


q_df = pd.DataFrame(_query_rows("queries", "outlets + open web") + _query_rows("open_web_queries", "open web only"),
                    columns=["on", "name", "scope", "query"])
q_ed = st.data_editor(q_df, key="ed_queries", num_rows="dynamic", hide_index=True, width="stretch",
                      column_config={"on": ON, "name": st.column_config.TextColumn(required=True),
                                     "scope": st.column_config.SelectboxColumn(options=list(SCOPES), required=True,
                                                                               default="outlets + open web"),
                                     "query": st.column_config.TextColumn(required=True, width="large")})
if not gn_on:
    st.caption("Google News searches are switched off: outlets and queries are kept but not searched.")


# ---------------------------------------------------------------- build + validate
def build() -> tuple[dict, list[str]]:
    errors: list[str] = []

    def rows(df: pd.DataFrame, cols: list[str], table: str):
        out, names = [], set()
        for i, r in enumerate(df.to_dict("records"), 1):
            vals = {c: _s(r.get(c)) for c in cols}
            if not any(vals.values()):
                continue  # blank row added and left empty
            missing = [c for c in cols if not vals[c]]
            if missing:
                errors.append(f"{table}, row {i}: {', '.join(missing)} required.")
                continue
            if vals["name"].lower() in names:
                errors.append(f"{table}: the name '{vals['name']}' is used twice.")
            names.add(vals["name"].lower())
            out.append({**vals, "_on": _flag(r.get("on")), "_row": i})
        return out

    rss = []
    for r in rows(rss_ed, ["name", "url"], "RSS feeds"):
        if not re.match(r"^https?://\S+$", r["url"]):
            errors.append(f"RSS feeds, row {r['_row']}: URL must start with http:// or https://")
        rss.append({"name": r["name"], "url": r["url"], **({} if r["_on"] else {"enabled": False})})

    sites = []
    for r in rows(sites_ed, ["name", "domain"], "Outlets"):
        domain = re.sub(r"^https?://(www\.)?", "", r["domain"]).strip("/")
        if not re.match(r"^[\w.-]+\.[a-z]{2,}$", domain, re.I):
            errors.append(f"Outlets, row {r['_row']}: '{r['domain']}' is not a domain like reuters.com")
        sites.append({"name": r["name"], "domain": domain, **({} if r["_on"] else {"enabled": False})})

    queries: dict[str, dict] = {"queries": {}, "open_web_queries": {}}
    for r in rows(q_ed, ["name", "scope", "query"], "Queries"):
        group = SCOPES.get(r["scope"], "queries")
        queries[group][r["name"]] = r["query"] if r["_on"] else {"query": r["query"], "enabled": False}

    overlay = {"gdelt": {"enabled": gdelt_on}, "ukmto": {"enabled": ukmto_on}, "rss": rss,
               "google_news": {"enabled": gn_on, "open_web": open_web, "sites": sites, **queries}}
    return overlay, errors


overlay, errors = build()
new_sources = apply_sources_overlay(defaults, overlay)
candidate = {**cfg, "sources": new_sources}
changed = new_sources != src

# ---------------------------------------------------------------- summary + actions
st.subheader("What a live search will query")
feeds = rss_feeds(candidate)
n_gn = sum(1 for f in feeds if f.get("google_news"))
m = st.columns(4)
m[0].metric("RSS feeds", len(feeds) - n_gn)
m[1].metric("Google News feeds", n_gn)
if gdelt_mode(candidate) == "files":
    m[2].metric("GDELT files", len(gdelt_file_urls(candidate)) if gdelt_on else 0, help="DOC API as fallback")
else:
    m[2].metric("GDELT queries", len(gdelt_requests(candidate)) if gdelt_on else 0)
m[3].metric("UKMTO", "on" if ukmto_on else "off")
if not feeds and not gdelt_on and not ukmto_on:
    st.warning("Every source is off: a live search will find nothing.")

for e in errors:
    st.error(e)
if changed and not errors:
    st.info("Unsaved changes.")

b = st.columns([1, 1, 1, 2])
if b[0].button("💾 Save", type="primary", disabled=bool(errors) or not changed, width="stretch"):
    save_sources(cfg, overlay)
    for k in EDITORS:
        st.session_state.pop(k, None)
    st.session_state.admin_msg = "Saved. The next search uses these sources."
    st.rerun()
if b[1].button("↩ Reset to config.yaml", disabled=not saved_at, width="stretch",
               help="Delete the saved settings and use the defaults in config.yaml."):
    reset_sources(cfg)
    for k in EDITORS:
        st.session_state.pop(k, None)
    st.session_state.admin_msg = "Reset to the config.yaml defaults."
    st.rerun()
b[2].download_button("⬇ Download YAML", width="stretch", file_name="sources.yaml", mime="text/yaml",
                     data=yaml.safe_dump({"sources": new_sources}, sort_keys=False, allow_unicode=True, width=10_000),
                     help="Replace the sources: block in config.yaml with this to make the settings permanent.")
shown = sources_path(cfg)
shown = shown.relative_to(cfg["_root"]) if shown.is_relative_to(cfg["_root"]) else shown
st.caption(f"Saved to `{shown}` on this server. On Streamlit Community "
           "Cloud that file is lost when the app restarts: download the YAML and paste it into config.yaml to keep it.")

# ---------------------------------------------------------------- test
st.subheader("Test feeds")
st.caption("Fetches every enabled RSS and Google News feed above (including unsaved edits) and shows its status and "
           "the number of items in the look-back window. Nothing is classified or stored.")
if st.button("🔌 Test enabled feeds", disabled=not feeds):
    since = datetime.now(timezone.utc) - timedelta(hours=cfg["pipeline"]["lookback_hours"])
    log: list[dict] = []
    bar = st.progress(0.0, text="Starting...")

    def notify(row: dict):
        done = len(log)
        bar.progress(done / len(feeds), text=f"{done}/{len(feeds)} · " + (
            f"{row['name']}: {row['status']}" if "status" in row else f"Fetching {row['name']}"))

    fetch_rss(feeds, since, log, notify=notify)
    ok = sum(1 for r in log if str(r["status"]).startswith("HTTP 2"))
    bar.progress(1.0, text=f"{ok}/{len(log)} feeds answered")
    st.dataframe(pd.DataFrame(log)[["name", "status", "items", "url"]],
                 column_config={"url": st.column_config.LinkColumn("url")}, hide_index=True, width="stretch")


# ================================================================ ports
st.divider()
st.header("⚓ Ports & chokepoints")
PORT_KEYS = ("ed_ports", "ms_ports", "ms_chokes", "_port_opts")
PORT_COLS = ["unlocode", "name", "country", "lat", "lon", "aliases"]
ports_saved_at = cfg.get("_ports_saved_at")
st.caption(
    (f"Using the list saved here on {pd.Timestamp(ports_saved_at):%d %b %Y %H:%M} UTC." if ports_saved_at
     else "Using the ports in config.yaml.")
    + " Only the selected ports and chokepoints are matched in the news, shown on the map, checked for weather and "
      "AIS, and alerted on. Events already stored for a port switched off stay in the history.")
pick_box = st.container()

all_ports = cfg["_ports_all"]
on_codes = {p["unlocode"] for p in cfg["ports"]}
with st.expander("Add or edit ports"):
    st.caption("UN/LOCODE (5 letters, e.g. AEJEA), position in decimal degrees, aliases comma-separated: "
               "names the news may use for the port. A new port is monitored once added.")
    ports_df = pd.DataFrame([{**{k: p.get(k) for k in PORT_COLS}, "aliases": ", ".join(p.get("aliases") or [])}
                             for p in all_ports], columns=PORT_COLS)
    ports_ed = st.data_editor(
        ports_df, key="ed_ports", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={"unlocode": st.column_config.TextColumn("UN/LOCODE", required=True, max_chars=5),
                       "name": st.column_config.TextColumn(required=True),
                       "country": st.column_config.TextColumn(required=True),
                       "lat": st.column_config.NumberColumn(min_value=-90, max_value=90, format="%.3f", required=True),
                       "lon": st.column_config.NumberColumn(min_value=-180, max_value=180, format="%.3f",
                                                            required=True),
                       "aliases": st.column_config.TextColumn(width="large")})

# validate the table: only valid rows become selectable
port_errors: list[str] = []
edited: dict[str, dict] = {}
originals = {p["unlocode"]: p for p in all_ports}
for i, r in enumerate(ports_ed.to_dict("records"), 1):
    vals = {k: _s(r.get(k)) for k in PORT_COLS}
    if not any(vals.values()):
        continue
    code = vals["unlocode"].upper().replace(" ", "")
    missing = [k for k in ("unlocode", "name", "country", "lat", "lon") if not vals[k]]
    if missing:
        port_errors.append(f"Ports, row {i}: {', '.join(missing)} required.")
        continue
    if not re.match(r"^[A-Z]{2}[A-Z2-9]{3}$", code):
        port_errors.append(f"Ports, row {i}: '{vals['unlocode']}' is not a UN/LOCODE like AEJEA.")
        continue
    if code in edited:
        port_errors.append(f"Ports: {code} is listed twice.")
        continue
    lat, lon = float(r["lat"]), float(r["lon"])
    aliases = [a.strip() for a in vals["aliases"].split(",") if a.strip()]
    base = {k: v for k, v in originals.get(code, {}).items() if k != "enabled"}   # keeps extra keys, e.g. ais_box_deg
    edited[code] = {**base, "unlocode": code, "name": vals["name"], "country": vals["country"],
                    "lat": round(lat, 4), "lon": round(lon, 4), "aliases": aliases}

# keep the selection across reruns; ports added in the table come in selected
opts = list(edited)
prev = st.session_state.get("_port_opts")
if "ms_ports" not in st.session_state:
    st.session_state.ms_ports = [c for c in opts if c in on_codes]
elif prev is not None:
    st.session_state.ms_ports = ([c for c in st.session_state.ms_ports if c in edited]
                                 + [c for c in opts if c not in prev and c not in st.session_state.ms_ports])
st.session_state._port_opts = opts
choke_names = [c["name"] for c in cfg["_chokepoints_all"]]
if "ms_chokes" not in st.session_state:
    st.session_state.ms_chokes = [c["name"] for c in cfg["chokepoints"]]

with pick_box:
    pc = st.columns([3, 2])
    sel_ports = pc[0].multiselect(
        f"Monitored ports ({len(st.session_state.ms_ports)} of {len(opts)})", opts, key="ms_ports",
        format_func=lambda c: f"{edited[c]['name']} · {edited[c]['country']} ({c})",
        placeholder="No ports: only chokepoints are monitored")
    sel_chokes = pc[1].multiselect("Monitored chokepoints", choke_names, key="ms_chokes", placeholder="None")
    qc = st.columns(4)
    qc[0].button("Select all ports", width="stretch", on_click=lambda: st.session_state.update(ms_ports=opts))
    qc[1].button("Clear ports", width="stretch", on_click=lambda: st.session_state.update(ms_ports=[]))

new_ports = [{**p, **({} if c in sel_ports else {"enabled": False})} for c, p in edited.items()]
chokes_off = [n for n in choke_names if n not in sel_chokes]
cur_ports = [{**{k: v for k, v in p.items() if k != "enabled"}, **({} if p["unlocode"] in on_codes else {"enabled": False})}
             for p in all_ports]
cur_chokes_off = [n for n in choke_names if n not in {c["name"] for c in cfg["chokepoints"]}]
ports_changed = new_ports != cur_ports or chokes_off != cur_chokes_off

for e in port_errors:
    st.error(e)
if not sel_ports and not sel_chokes:
    st.warning("Nothing selected: no news will match and the map will be empty.")
if ports_changed and not port_errors:
    st.info("Unsaved changes to ports.")

pb = st.columns([1, 1, 1, 2])
if pb[0].button("💾 Save ports", type="primary", disabled=bool(port_errors) or not ports_changed, width="stretch"):
    save_ports(cfg, new_ports, chokes_off)
    for k in PORT_KEYS:
        st.session_state.pop(k, None)
    st.session_state.admin_msg = "Ports saved. The dashboard and the next search use them."
    st.rerun()
if pb[1].button("↩ Reset to config.yaml", key="reset_ports", disabled=not ports_saved_at, width="stretch",
                help="Delete the saved port list and use the ports and chokepoints in config.yaml."):
    reset_ports(cfg)
    for k in PORT_KEYS:
        st.session_state.pop(k, None)
    st.session_state.admin_msg = "Ports reset to the config.yaml defaults."
    st.rerun()
yaml_ports = [p for p in new_ports if p.get("enabled", True)]
pb[2].download_button("⬇ Download YAML", key="dl_ports", width="stretch", file_name="ports.yaml", mime="text/yaml",
                      data=yaml.safe_dump({"ports": yaml_ports,
                                           "chokepoints": [c for c in cfg["_chokepoints_all"] if c["name"] in sel_chokes]},
                                          sort_keys=False, allow_unicode=True, width=10_000),
                      help="The selected ports and chokepoints: replace the ports: and chokepoints: blocks in "
                           "config.yaml with this to make them permanent.")
shown = ports_path(cfg)
shown = shown.relative_to(cfg["_root"]) if shown.is_relative_to(cfg["_root"]) else shown
st.caption(f"Saved to `{shown}` on this server (lost on a Streamlit Community Cloud restart, like the sources).")
