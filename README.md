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
3. Open the "audit trail" expander → the two Jebel Ali stories share one `cluster_id`, so you get one alert, not two.
4. Open `output/digest_YYYYMMDD.html` → the daily email/Teams digest.
5. Click **Run pipeline now** again → 0 new items, because already-seen articles are never re-classified (cost control).

## Using your own data

| What | How |
|---|---|
| Vessel schedule | `python run.py --schedule my_schedule.csv`. Columns: `vessel, voyage, service, port_unlocode, port_name, eta, transits` (transits = `;`-separated chokepoints on the inbound leg). Export it from SQL Server or BigQuery. |
| Ports | Add or remove ports in `config.yaml → ports` (UN/LOCODE + aliases). |
| Storage | `storage.bigquery.enabled: true` + `table`. Uses your default GCP credentials. |
| Email | Dashboard → "📧 Email this digest". Add `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` (+ optional `EMAIL_FROM`, `EMAIL_TO`) to `.env` or the Streamlit Cloud secrets. |
| Alerts | Teams channel → Workflows → *Post to a channel when a webhook request is received* → put the URL in `TEAMS_WEBHOOK_URL`. |
| Weather & cyclones | Live, no API key. Port dots on the map show current wind (kn), gusts, waves, visibility from [Open-Meteo](https://open-meteo.com), coloured ok / watch / warning by `config.yaml → weather.thresholds`. Active tropical cyclones worldwide come from [GDACS](https://www.gdacs.org) with their track and forecast cone; storms within `weather.cyclones.alert_radius_km` of a port get a red banner, a section in the daily digest (ports in range + vessel calls due there) and a Teams card. Teams is re-alerted for the same storm only when its GDACS level changes or it comes within `close_radius_km`. Ports on weather watch/warning are listed in the digest (with the limit breached and calls due in `weather.alerts.exposure_hours`); ports at `teams_min_risk` (default warning) get one combined Teams card, at most once per port and level per day. Refreshed every `weather.refresh_minutes`; toggles in the sidebar. |
| Sources | Direct RSS feeds in `config.yaml → sources.rss`; outlets without RSS (Reuters, Lloyd's List, TradeWinds, JOC) via `sources.google_news.sites` × `queries` (plus an open-web run of each query, and open-web-only `open_web_queries` for official UKMTO/JMIC/MARAD advisories); official UKMTO incidents straight from its JSON API (`sources.ukmto`, often blocked by Cloudflare on cloud hosts); GDELT (`sources.gdelt.mode`): `files` (default) reads GDELT's raw 15-minute GKG files (free, no key, ~4 MB each); `api` batches port names + aliases into the DOC API filtered by GKG `themes`; `bigquery` queries `gdelt-bq.gdeltv2.gkg_partitioned` with your GCP credentials (only needed columns and daily partitions, capped by `max_bytes_billed`). The two GKG modes match on geocoded locations within `gkg.port_radius_km` of a port, a disruption theme and a shipping context, so they don't depend on the DOC API's rate limit. The dashboard's "Sources searched" panel shows each feed's status. |

## Scheduling

- **Windows Task Scheduler:** run `python run.py` daily at 07:00 with the project folder as the working directory.
- **Linux cron:** `0 7 * * * cd /path/port_monitor && .venv/bin/python run.py >> output/run.log 2>&1`
- **GCP:** containerise and run on Cloud Run Jobs + Cloud Scheduler.

## Notes / limits

- GDELT returns titles only (GKG modes add the matched place, locations and themes as text). Set `pipeline.fetch_fulltext: true` and `pip install trafilatura` for article bodies (better classification).
- Behind a corporate proxy, set `HTTPS_PROXY` in `.env`.
- Security advisories (UKMTO, JMIC, MARAD) are the highest-signal sources but have no stable RSS. Add them as a scraper or a manual feed.
- The heuristic classifier is a demo fallback only. Use Claude for real assessments.
- Tests: `pip install pytest && python -m pytest -q`

## Layout

```
run.py                 CLI
app.py                 Streamlit dashboard
config.yaml            ports, chokepoints, keywords, sources, thresholds
port_monitor/
  ingest.py            RSS, GDELT DOC API, sample loader, optional full-text
  gdelt_gkg.py         GDELT GKG from raw 15-min files or BigQuery
  filters.py           gazetteer pre-filter
  dedupe.py            exact + near-duplicate clustering
  classify.py          Claude tool-use classifier + heuristic fallback
  store.py             SQLite (+ BigQuery writer)
  impact.py            event × schedule exposure join
  weather.py           live port weather (Open-Meteo) + tropical cyclones (GDACS)
  report.py            HTML digest, executive summary, Teams card
  pipeline.py          orchestration
```
