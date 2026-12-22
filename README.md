# ⚓ Middle East Port Disruption Monitor

Daily agent that scans maritime news for disruptions at Middle East ports and chokepoints
(Hormuz, Bab el-Mandeb, Red Sea, Gulf of Aden, Suez), classifies them with Claude, and
**joins them with the vessel schedule** to show which vessel calls are exposed.

```
RSS + GDELT ──► gazetteer pre-filter ──► dedupe ──► Claude (tool-use JSON) ──► SQLite / BigQuery
                (place + shipping +        (URL hash,                              │
                 disruption keywords)       title clusters)                        ▼
                                                    vessel schedule ──► exposure join ──► HTML digest
                                                                                      ├─► Teams alert (S≥4)
                                                                                      └─► Streamlit dashboard
```

## Quick start (demo — no internet, no API key needed)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py --demo --no-llm --reset                   # rule-based classifier, sample news
streamlit run app.py                                    # dashboard at http://localhost:8501
```

The demo uses 12 **fictional** articles in `sample_data/articles.json` (including a duplicate
and 2 irrelevant items that get filtered out). It also uses a fictional schedule of 15 vessel calls in
`sample_data/vessel_schedule.csv`. Dates are relative, so the demo always looks current.

## With Claude

```bash
cp .env.example .env          # set ANTHROPIC_API_KEY
python run.py --demo --reset  # sample news, Claude classification + executive summary
python run.py                 # live: RSS feeds + GDELT, last 24h
```

Claude is forced to answer via a `record_disruption` tool with a fixed JSON schema. The fields are
relevant, port, chokepoint, event_type, severity 1-5, status, duration, operational impact and
confidence. This makes the output always parseable. The severity rubric is in `port_monitor/classify.py`.

## Demo script (5 min)

1. `python run.py --demo --reset` → show the run summary: 12 collected → 10 candidates → 9 distinct events.
2. `streamlit run app.py` → map, KPIs, events table, **exposed vessel calls** (the money slide).
   **Run pipeline now** shows each stage live: sources fetched (n/N), pre-filter, classification (n/N), digest.
3. Open the "audit trail" expander → the two Jebel Ali stories share one `cluster_id`, so you get one alert, not two.
4. Open `output/digest_YYYYMMDD.html` → the daily email/Teams digest.
5. Click **Run pipeline now** again → 0 new items, because already-seen articles are never re-classified (cost control).

## Using your own data

| What | How |
|---|---|
| Vessel schedule | `python run.py --schedule my_schedule.csv`. Columns: `vessel, voyage, service, port_unlocode, port_name, eta, transits` (transits = `;`-separated chokepoints on the inbound leg). Optional `imo` (7-digit IMO number) lets the AIS snapshot spot your vessels. Export it from SQL Server or BigQuery. |
| Ports | Add or remove ports in `config.yaml → ports` (UN/LOCODE + aliases). |
| Duplicates | Each relevant event goes through a reasoning step when it is saved: recent events at the same port/chokepoint (or with near-identical wording anywhere) are shortlisted, then Claude decides **duplicate** (joins that cluster, no new alert), **update** (same incident with a material change such as resolution or escalation: its own row, linked by `related_cluster`, Teams card marked 🔄) or **new**. An update that reports the incident **resolved / resumed** closes the original: its rows become `status=resolved` with `closed_by` = the update's uid, so it drops out of vessel exposure and alerts (mirrored in BigQuery with a DML `UPDATE` when enabled). Offline it uses rules (same place, compatible event type, similar title/summary; a status flip to resolved or a 2+ severity jump = update). The decision and reasoning are stored in `dedupe_decision` / `dedupe_reason` and shown in the dashboard audit trail. Tune in `config.yaml → pipeline.dedupe`. |
| Opinion pieces | Op-eds, editorials, columns, letters and podcasts are skipped before classification by URL, headline and RSS category patterns (`config.yaml → opinion_filter`). Claude also labels each article `article_type`; anything it calls opinion is stored as not relevant. |
| Storage | `storage.bigquery.enabled: true` + `table`. Uses your default GCP credentials. |
| Email | Dashboard → "📧 Email this digest". Add `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` (+ optional `EMAIL_FROM`, `EMAIL_TO`) to `.env` or the Streamlit Cloud secrets. |
| Alerts | Teams channel → Workflows → *Post to a channel when a webhook request is received* → put the URL in `TEAMS_WEBHOOK_URL`. |
| Weather & cyclones | Live, no API key. Port dots on the map show current wind (kn), gusts, waves, visibility from [Open-Meteo](https://open-meteo.com), coloured ok / watch / warning by `config.yaml → weather.thresholds`. Active tropical cyclones worldwide come from [GDACS](https://www.gdacs.org) with their track and forecast cone; storms within `weather.cyclones.alert_radius_km` of a port get a red banner, a section in the daily digest (ports in range + vessel calls due there) and a Teams card. Teams is re-alerted for the same storm only when its GDACS level changes or it comes within `close_radius_km`. Ports on weather watch/warning are listed in the digest (with the limit breached and calls due in `weather.alerts.exposure_hours`); ports at `teams_min_risk` (default warning) get one combined Teams card, at most once per port and level per day. Refreshed every `weather.refresh_minutes`; toggles in the sidebar. |
| Vessel positions (AIS) | Each live run, and the dashboard every `ais.refresh_minutes`, takes a snapshot of cargo ships and tankers (AIS types 70-89) in a box around every port and chokepoint from [Open Waters AIS](https://openwaters.io/api/ais/), free for personal, non-commercial use. Shown as small dots on the map (under way / at anchor / moored), a per-area table (at-anchor count = congestion signal, next to any active disruption there) and in the digest; vessels from your schedule are matched by the `imo` column (check digit validated; rows without one are not matched). Saved to SQLite `ais_snapshots` (kept `ais.keep_days`), `output/ais_snapshot.csv`, and BigQuery if `storage.bigquery.ais_table` is set. Anonymous access covers 100 sq° per request; a free personal token from <https://openwaters.io/ais/token> in `OPENWATERS_TOKEN` raises it to 400. Set `OPENWATERS_CONTACT` (URL or e-mail) for the User-Agent their policy asks for. The source credit line is shown wherever the data is, as required. Coverage in the Red Sea / Gulf has gaps; not for navigation. |
| Vessel tracking | **Vessel tracking** page: find a ship by name or MMSI (ships nearest the region first), among the vessels in a monitored area in the last AIS snapshot, or from your schedule (found by name, confirmed by the `imo` column). Shows its last known state, registered particulars (Wikidata, USCG and other registers, when known), its track for any date range you pick (up to 366 days) on a map (one line per heard stretch, no line drawn across coverage gaps; nor where the straight line between two reports would cross land, i.e. the ship went around or a position is wrong: only the reported positions are shown there. The coastline is [Natural Earth](https://www.naturalearthdata.com) 1:10m, public domain, downloaded once (10 MB) to `output/land` from `ais.land_url`. Land a leg starts or ends on is ignored, since berths often sit inside the simplified coastline, and so are crossings under `ais.land_min_km`. Needs `shapely`; without it or offline every leg is joined), a speed chart, and each monitored port or chokepoint it passed: when it entered and left, whether it stopped there (a long stay at anchor = congestion) and any active disruption there from live news. Track as CSV or GPX. The vessel's MMSI is kept in the URL (`?mmsi=...`) for bookmarking or sharing. Same [Open Waters AIS](https://openwaters.io/api/ais/) terms, token and credit line as the snapshot; tracks are capped at 1,000 positions, so longer ranges are sampled more sparsely (every 2 min for a day, 15 min for a week, 1 h for a month, 12 h for a year). |
| Sources admin | Dashboard → **Admin** page: switch GDELT, UKMTO and Google News on/off, tick feeds, outlets and queries on/off, add or edit them, and **Test enabled feeds** before saving. Saved to `output/sources_admin.json` and applied over `config.yaml` by both the dashboard and `python run.py`; **Reset to config.yaml** deletes it. On Streamlit Community Cloud that file does not survive a restart: use **Download YAML** and paste it into `config.yaml`. Set `ADMIN_PASSWORD` (in `.env` or the app secrets) to password-protect the page. |
| Ports admin | Same page, **Ports & chokepoints**: pick the monitored ports and chokepoints from a list, and add or edit ports (UN/LOCODE, name, country, lat/lon, aliases). Saved to `output/ports_admin.json`; switched-off ports are not matched, mapped, weather/AIS-checked or alerted on, but events already stored for them still show. Own **Save**, **Reset** and **Download YAML**. |
| Map | Always opens on `config.yaml → map` (latitude, longitude, zoom), which frames every monitored port and chokepoint. |
| Sources | Direct RSS feeds in `config.yaml → sources.rss`; outlets without RSS (Reuters, Lloyd's List, TradeWinds, JOC) via `sources.google_news.sites` × `queries` (plus an open-web run of each query, and open-web-only `open_web_queries` for official UKMTO/JMIC/MARAD advisories); official UKMTO incidents straight from its JSON API (`sources.ukmto`, often blocked by Cloudflare on cloud hosts); GDELT reads the raw GKG 15-minute files (`sources.gdelt.mode: files`, the default; place name + shipping context + GKG `themes`, matches cached in `output/gdelt_cache`) and falls back to the DOC API, which batches port names + aliases, when more than half the files fail (`mode: api` uses the API only). Any feed, outlet or query can be switched off with `enabled: false`. The dashboard's "Sources searched" panel shows each feed's status. |

## Scheduling

- **Windows Task Scheduler:** run `python run.py` daily at 07:00 with the project folder as the working directory.
- **Linux cron:** `0 7 * * * cd /path/port_monitor && .venv/bin/python run.py >> output/run.log 2>&1`
- **GCP:** containerise and run on Cloud Run Jobs + Cloud Scheduler.

## Notes / limits

- GDELT returns titles only. Set `pipeline.fetch_fulltext: true` and `pip install trafilatura` for article bodies (better classification).
- Behind a corporate proxy, set `HTTPS_PROXY` in `.env`.
- Security advisories (UKMTO, JMIC, MARAD) are the highest-signal sources but have no stable RSS. Add them as a scraper or a manual feed.
- The heuristic classifier is a demo fallback only. Use Claude for real assessments.
- Tests: `pip install pytest && python -m pytest -q`

## Layout

```
run.py                 CLI
app.py                 Streamlit entry point (page navigation)
vessel_map.py          standalone, copy into any Streamlit app: st_vessel_map(mmsi= | imo= | name=, start=, end=)
                       maps a vessel's position and track, purple (slow) to green (fast); demo: streamlit run vessel_map.py
views/
  dashboard.py         dashboard page
  vessels.py           Vessel tracking page (search, track map, ports passed)
  admin.py             Admin page (sources, ports)
config.yaml            ports, chokepoints, keywords, sources, thresholds
port_monitor/
  ingest.py            RSS, GDELT files/API, sample loader, optional full-text
  filters.py           gazetteer pre-filter
  dedupe.py            exact + near-duplicate clustering
  classify.py          Claude tool-use classifier + heuristic fallback
  store.py             SQLite (+ BigQuery writer)
  impact.py            event × schedule exposure join
  weather.py           live port weather (Open-Meteo) + tropical cyclones (GDACS)
  ais.py               AIS snapshot around ports/chokepoints (Open Waters)
  tracking.py          vessel search, details and track (Open Waters), legs over land
  report.py            HTML digest, executive summary, Teams card
  pipeline.py          orchestration
```
