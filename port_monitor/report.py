"""Daily HTML digest (+ optional Claude executive summary) and Teams alerts."""
from __future__ import annotations

import html
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)
SEV_COLOR = {1: "#6b7280", 2: "#2563eb", 3: "#d97706", 4: "#dc2626", 5: "#7f1d1d"}


def cyclone_lines(cyclones: pd.DataFrame | None) -> list[str]:
    from .weather import ports_in_range_text
    if cyclones is None or cyclones.empty:
        return []
    return [f"Tropical cyclone {r['name']} (GDACS {r['alert']}, {r['category']}) is {r['distance_km']:,} km "
            f"from {r['nearest']}; ports in range: {ports_in_range_text(r['ports_in_range'])}."
            for _, r in cyclones.iterrows()]


def weather_lines(alerts: pd.DataFrame | None) -> list[str]:
    if alerts is None or alerts.empty:
        return []
    out = []
    for level in ("warning", "watch"):
        a = alerts[alerts["risk"] == level]
        if not a.empty:
            out.append(f"Weather {level} at " + "; ".join(f"{r['name']} ({r['reasons']})" for _, r in a.iterrows()) + ".")
    return out


def executive_summary(events: pd.DataFrame, impacted: pd.DataFrame, model: str,
                      cyclones: pd.DataFrame | None = None, weather: pd.DataFrame | None = None) -> str:
    leaders = events.drop_duplicates("cluster_id")
    storms = cyclone_lines(cyclones) + weather_lines(weather)
    if leaders.empty and not storms:
        return "No relevant disruptions detected in the period."
    lines = [f"- [S{r.severity}] {r.port_name or r.chokepoint}: {r.summary} Impact: {r.operational_impact}"
             for r in leaders.itertuples()]
    from .impact import exposed_vessels
    v = exposed_vessels(impacted)
    exposure = f"{v} vessels exposed in the planning horizon." if v else "No scheduled calls exposed."
    if not os.getenv("ANTHROPIC_API_KEY"):
        if leaders.empty:
            return " ".join(storms)
        top = leaders.iloc[0]
        return " ".join([f"{len(leaders)} distinct disruptions detected; most severe: {top['title']} "
                         f"(severity {top['severity']}). {exposure}", *storms])
    import anthropic
    msg = anthropic.Anthropic().messages.create(
        model=model, max_tokens=400,
        messages=[{"role": "user", "content":
                   "Write a 3-4 sentence executive summary for a shipping operations manager. "
                   "Lead with the most operationally significant item, mention exposure, no fluff.\n\n"
                   + "\n".join(lines + storms) + "\n\nExposure: " + exposure}])
    return msg.content[0].text.strip()


def build_digest(events: pd.DataFrame, impacted: pd.DataFrame, summary: str, out_dir: str,
                 cyclones: pd.DataFrame | None = None, cyclone_calls: pd.DataFrame | None = None,
                 cyclone_note: str = "", weather: pd.DataFrame | None = None,
                 weather_calls: pd.DataFrame | None = None, weather_note: str = "", ais: dict | None = None) -> Path:
    """cyclones=None leaves the cyclone section out (e.g. offline demo); cyclone_note explains a gap."""
    leaders = events.drop_duplicates("cluster_id")
    now = datetime.now(timezone.utc)

    def badge(s):
        return f'<span class="sev" style="background:{SEV_COLOR.get(int(s), "#999")}">S{int(s)}</span>'

    ev_rows = "".join(
        f"<tr><td>{badge(r.severity)}</td>"
        f"<td>{html.escape(str(r.port_name if pd.notna(r.port_name) else r.chokepoint))}</td>"
        f"<td>{r.event_type.replace('_', ' ')}</td><td>{r.status}</td>"
        f"<td><a href='{html.escape(r.url)}'>{html.escape(r.title)}</a><br>"
        f"<small>{html.escape(r.operational_impact)}</small></td>"
        f"<td>{r.published:%d %b %H:%M}</td></tr>" for r in leaders.itertuples())
    imp_rows = "".join(
        f"<tr><td>{badge(r.severity)}</td><td>{html.escape(r.vessel)}</td><td>{r.voyage}</td>"
        f"<td>{r.port_name}</td><td>{r.eta:%d %b}</td><td>{r.exposure}</td></tr>"
        for r in impacted.itertuples()) if not impacted.empty else "<tr><td colspan=6>None</td></tr>"

    tc_html = _cyclone_section(cyclones, cyclone_calls, cyclone_note)
    wx_html = _weather_section(weather, weather_calls, weather_note)
    ais_html = _ais_section(ais)

    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Port disruption digest {now:%Y-%m-%d}</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;color:#111;padding:0 12px}}
h1{{font-size:22px}} table{{border-collapse:collapse;width:100%;margin-bottom:24px;font-size:14px}}
th,td{{border-bottom:1px solid #e5e7eb;padding:8px;text-align:left;vertical-align:top}}
th{{background:#f3f4f6}} .sev{{color:#fff;border-radius:4px;padding:2px 6px;font-weight:600}}
.summary{{background:#f9fafb;border-left:4px solid #1d4ed8;padding:12px 16px}}
small{{color:#4b5563}}</style></head><body>
<h1>Middle East port disruption digest &middot; {now:%d %b %Y}</h1>
<div class="summary">{html.escape(summary)}</div>
{tc_html}
{wx_html}
<h2>Disruptions ({len(leaders)})</h2>
<table><tr><th>Sev</th><th>Location</th><th>Type</th><th>Status</th><th>Event</th><th>Published (UTC)</th></tr>{ev_rows}</table>
<h2>Exposed vessel calls</h2>
<table><tr><th>Sev</th><th>Vessel</th><th>Voyage</th><th>Port</th><th>ETA</th><th>Exposure</th></tr>{imp_rows}</table>
{ais_html}
<p><small>Generated {now:%Y-%m-%d %H:%M} UTC by port-disruption-monitor.</small></p></body></html>"""
    path = Path(out_dir) / f"digest_{now:%Y%m%d}.html"
    path.write_text(doc, encoding="utf-8")
    return path


def _ais_section(ais: dict | None) -> str:
    """Cargo ships / tankers per monitored area from the AIS snapshot. Credit line is required by Open Waters."""
    if ais is None:
        return ""
    head = "<h2>&#128674; Vessels in monitored areas now (AIS)</h2>"
    if ais.get("note"):
        return head + f"<p><small>{html.escape(ais['note'])}</small></p>"
    s = ais["summary"]
    if s.empty:
        body = "<p>No cargo ships or tankers reported in the monitored areas (AIS coverage may have gaps).</p>"
    else:
        body = ("<table><tr><th>Area</th><th>Vessels</th><th>Cargo</th><th>Tankers</th><th>Under way</th>"
                "<th>At anchor</th><th>Moored</th><th>Active disruption</th></tr>" + "".join(
                    f"<tr><td>{html.escape(r.area)}</td><td>{r.vessels}</td><td>{r.cargo}</td><td>{r.tankers}</td>"
                    f"<td>{r.under_way}</td><td><b>{r.at_anchor}</b></td><td>{r.moored}</td>"
                    f"<td>{html.escape(r.active_event)}</td></tr>" for r in s.itertuples()) + "</table>")
    ours = ais.get("ours")
    if ours is not None and not ours.empty:
        body += ("<p><b>Scheduled vessels seen:</b> " + html.escape(", ".join(
            f"{r.scheduled_as} (IMO {r.imo}) @ {r.area} ({r.state})" for r in ours.itertuples())) + "</p>")
    return head + body + f"<p><small>AIS: {html.escape(ais['credit'])}. Not for navigation.</small></p>"


def _cyclone_section(cyclones, calls, note: str) -> str:
    from .weather import ports_in_range_text
    if cyclones is None and not note:
        return ""
    head = "<h2>&#127744; Tropical cyclones near monitored ports</h2>"
    if note:
        return head + f"<p><small>{html.escape(note)}</small></p>"
    if cyclones.empty:
        return head + "<p>None.</p>"
    calls = calls if calls is not None else pd.DataFrame()
    rows = ""
    for _, r in cyclones.iterrows():
        mine = calls[calls["eventid"] == r["eventid"]] if not calls.empty else calls
        vessels = (f"{mine['vessel'].nunique()} vessel(s): "
                   + html.escape(", ".join(f"{c.vessel} @ {c.port_name} {c.eta:%d %b}"
                                           for c in mine.sort_values("eta").head(8).itertuples()))
                   + (f" +{len(mine) - 8} more" if len(mine) > 8 else "")
                   if not mine.empty else "none scheduled")
        color = {"Red": "#7f1d1d", "Orange": "#ea580c"}.get(r["alert"], "#16a34a")
        rows += (f"<tr><td><b>{html.escape(str(r['name']))}</b></td>"
                 f"<td><span class='sev' style='background:{color}'>{html.escape(str(r['alert']))}</span></td>"
                 f"<td>{html.escape(str(r['category']))}</td>"
                 f"<td>{html.escape(ports_in_range_text(r['ports_in_range']))}</td><td>{vessels}</td>"
                 f"<td><a href='{html.escape(str(r['report']))}'>GDACS</a></td></tr>")
    return head + ("<table><tr><th>Storm</th><th>GDACS</th><th>Intensity</th><th>Ports in range</th>"
                   f"<th>Calls exposed</th><th></th></tr>{rows}</table>")


WX_COLOR = {"warning": "#dc2626", "watch": "#d97706"}


def _calls_text(calls: pd.DataFrame, limit: int = 6) -> str:
    if calls is None or calls.empty:
        return "none scheduled"
    calls = calls.sort_values("eta")
    txt = ", ".join(f"{c.vessel} {c.eta:%d %b %H:%M}" for c in calls.head(limit).itertuples())
    return txt + (f" +{len(calls) - limit} more" if len(calls) > limit else "")


def _weather_section(alerts, calls, note: str) -> str:
    if alerts is None and not note:
        return ""
    head = "<h2>&#9928;&#65039; Severe weather at ports</h2>"
    if note:
        return head + f"<p><small>{html.escape(note)}</small></p>"
    if alerts.empty:
        return head + "<p>No port on watch or warning.</p>"
    calls = calls if calls is not None else pd.DataFrame()
    rows = ""
    for _, r in alerts.iterrows():
        mine = calls[calls["port_unlocode"] == r["unlocode"]] if not calls.empty else calls
        rows += (f"<tr><td><span class='sev' style='background:{WX_COLOR[r['risk']]}'>{r['risk']}</span></td>"
                 f"<td><b>{html.escape(str(r['name']))}</b></td>"
                 f"<td>{html.escape(str(r['emoji']))} {html.escape(str(r['conditions']))}, {r['temp_c']:g}&deg;C</td>"
                 f"<td>{html.escape(r['reasons'])}</td><td>{html.escape(_calls_text(mine))}</td></tr>")
    return head + ("<table><tr><th>Level</th><th>Port</th><th>Now</th><th>Why</th>"
                   f"<th>Calls due</th></tr>{rows}</table>")


def send_weather_alert(alerts: pd.DataFrame, webhook_url: str, calls: pd.DataFrame | None = None,
                       hours: int = 48) -> bool:
    """One Teams card listing every port newly on weather watch/warning this run."""
    calls = calls if calls is not None else pd.DataFrame()
    worst = "warning" if (alerts["risk"] == "warning").any() else "watch"
    body = [{"type": "TextBlock", "size": "Large", "weight": "Bolder", "wrap": True,
             "text": f"{'🔴' if worst == 'warning' else '🟠'} Weather {worst}: "
                     + ", ".join(alerts["name"].astype(str))}]
    for _, r in alerts.iterrows():
        mine = calls[calls["port_unlocode"] == r["unlocode"]] if not calls.empty else calls
        body.append({"type": "TextBlock", "wrap": True, "spacing": "Medium",
                     "text": f"**{r['name']}** – {r['risk'].upper()} · {r['emoji']} {r['conditions']}, {r['temp_c']:g}°C"})
        body.append({"type": "FactSet", "facts": [
            {"title": "Why", "value": r["reasons"]},
            {"title": f"Calls next {hours}h", "value": _calls_text(mine)}]})
    return _post_card({"type": "AdaptiveCard", "version": "1.4", "body": body}, webhook_url)


def send_cyclone_alert(storm: dict, webhook_url: str, exposure: str = "") -> bool:
    """Teams Adaptive Card for a tropical cyclone within range of monitored ports."""
    from .weather import ports_in_range_text
    card = {"type": "AdaptiveCard", "version": "1.4", "body": [
        {"type": "TextBlock", "size": "Large", "weight": "Bolder", "wrap": True,
         "text": f"🌀 Tropical cyclone {storm['name']} – {storm['distance_km']:,} km from {storm['nearest']}"},
        {"type": "FactSet", "facts": [
            {"title": "GDACS alert", "value": str(storm["alert"])},
            {"title": "Intensity", "value": str(storm["category"])},
            {"title": "Ports in range", "value": ports_in_range_text(storm["ports_in_range"])},
            *([{"title": "Exposure", "value": exposure}] if exposure else []),
        ]},
    ], "actions": [{"type": "Action.OpenUrl", "title": "GDACS report", "url": storm["report"]}]
        if storm.get("report") else []}
    return _post_card(card, webhook_url)


def send_teams_alert(event: dict, webhook_url: str, exposure: str = "") -> bool:
    """Post an Adaptive Card to a Teams 'Workflows' incoming webhook."""
    card = {"type": "AdaptiveCard", "version": "1.4", "body": [
        {"type": "TextBlock", "size": "Large", "weight": "Bolder", "wrap": True,
         "text": f"{'🔄 Update: ' if event.get('dedupe_decision') == 'update' else '⚠️ '}"
                 f"S{event['severity']} {event['event_type'].replace('_', ' ')} – "
                 f"{event.get('port_name') or event.get('chokepoint')}"},
        {"type": "TextBlock", "wrap": True, "text": event["summary"]},
        {"type": "TextBlock", "wrap": True, "text": f"**Impact:** {event['operational_impact']}"},
        *([{"type": "TextBlock", "wrap": True, "text": f"**Exposure:** {exposure}"}] if exposure else []),
    ], "actions": [{"type": "Action.OpenUrl", "title": "Source", "url": event["url"]}]}
    return _post_card(card, webhook_url)


def _post_card(card: dict, webhook_url: str) -> bool:
    payload = {"type": "message", "attachments": [
        {"contentType": "application/vnd.microsoft.card.adaptive", "content": card}]}
    try:
        r = requests.post(webhook_url, json=payload, timeout=15)
        r.raise_for_status()
        return True
    except Exception as e:
        log.error("Teams alert failed: %s", e)
        return False


# ---------------------------------------------------------------- email
def smtp_configured() -> bool:
    return all(os.getenv(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"))


def send_email(html_body: str, subject: str, recipients: list[str]) -> None:
    """Send an HTML email via SMTP (STARTTLS). Settings come from env vars / Streamlit secrets:
    SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, EMAIL_FROM (default SMTP_USER)."""
    import smtplib
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = os.getenv("EMAIL_FROM") or os.environ["SMTP_USER"]
    msg["To"] = ", ".join(recipients)
    msg.set_content("This digest is HTML - please open it in an HTML-capable mail client.")
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587")), timeout=30) as s:
        s.starttls()
        s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
        s.send_message(msg)
