"""Sources admin: switch news sources on/off and add, edit or remove feeds, outlets and queries.

Saved to output/sources_admin.json and applied over config.yaml by load_config(), so both the
dashboard and the scheduled `python run.py` use it. Demo mode always uses the offline sample articles.
"""
import hmac
import os
import re
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st
import yaml

from port_monitor.config import apply_sources_overlay, load_config, reset_sources, save_sources, sources_path
from port_monitor.ingest import fetch_rss, gdelt_file_urls, gdelt_mode, gdelt_requests, rss_feeds

EDITORS = ("ed_rss", "ed_sites", "ed_queries")  # data_editor keys, cleared after save/reset
SCOPES = {"outlets + open web": "queries", "open web only": "open_web_queries"}

st.title("⚙️ Sources admin")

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
