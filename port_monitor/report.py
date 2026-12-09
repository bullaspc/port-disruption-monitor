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


def executive_summary(events: pd.DataFrame, impacted: pd.DataFrame, model: str) -> str:
    leaders = events.drop_duplicates("cluster_id")
    if leaders.empty:
        return "No relevant disruptions detected in the period."
    lines = [f"- [S{r.severity}] {r.port_name or r.chokepoint}: {r.summary} Impact: {r.operational_impact}"
             for r in leaders.itertuples()]
    from .impact import exposed_vessels
    v = exposed_vessels(impacted)
    exposure = f"{v} vessels exposed in the planning horizon." if v else "No scheduled calls exposed."
    if not os.getenv("ANTHROPIC_API_KEY"):
        top = leaders.iloc[0]
        return (f"{len(leaders)} distinct disruptions detected; most severe: {top['title']} "
                f"(severity {top['severity']}). {exposure}")
    import anthropic
    msg = anthropic.Anthropic().messages.create(
        model=model, max_tokens=400,
        messages=[{"role": "user", "content":
                   "Write a 3-4 sentence executive summary for a shipping operations manager. "
                   "Lead with the most operationally significant item, mention exposure, no fluff.\n\n"
                   + "\n".join(lines) + "\n\nExposure: " + exposure}])
    return msg.content[0].text.strip()


def build_digest(events: pd.DataFrame, impacted: pd.DataFrame, summary: str, out_dir: str) -> Path:
    leaders = events.drop_duplicates("cluster_id")
    now = datetime.now(timezone.utc)

    def badge(s):
        return f'<span class="sev" style="background:{SEV_COLOR.get(int(s), "#999")}">S{int(s)}</span>'

    ev_rows = "".join(
        f"<tr><td>{badge(r.severity)}</td><td>{html.escape(str(r.port_name or r.chokepoint))}</td>"
        f"<td>{r.event_type.replace('_', ' ')}</td><td>{r.status}</td>"
        f"<td><a href='{html.escape(r.url)}'>{html.escape(r.title)}</a><br>"
        f"<small>{html.escape(r.operational_impact)}</small></td>"
        f"<td>{r.published:%d %b %H:%M}</td></tr>" for r in leaders.itertuples())
    imp_rows = "".join(
        f"<tr><td>{badge(r.severity)}</td><td>{html.escape(r.vessel)}</td><td>{r.voyage}</td>"
        f"<td>{r.port_name}</td><td>{r.eta:%d %b}</td><td>{r.exposure}</td></tr>"
        for r in impacted.itertuples()) if not impacted.empty else "<tr><td colspan=6>None</td></tr>"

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
<h2>Disruptions ({len(leaders)})</h2>
<table><tr><th>Sev</th><th>Location</th><th>Type</th><th>Status</th><th>Event</th><th>Published (UTC)</th></tr>{ev_rows}</table>
<h2>Exposed vessel calls</h2>
<table><tr><th>Sev</th><th>Vessel</th><th>Voyage</th><th>Port</th><th>ETA</th><th>Exposure</th></tr>{imp_rows}</table>
<p><small>Generated {now:%Y-%m-%d %H:%M} UTC by port-disruption-monitor.</small></p></body></html>"""
    path = Path(out_dir) / f"digest_{now:%Y%m%d}.html"
    path.write_text(doc, encoding="utf-8")
    return path


def send_teams_alert(event: dict, webhook_url: str, exposure: str = "") -> bool:
    """Post an Adaptive Card to a Teams 'Workflows' incoming webhook."""
    card = {"type": "AdaptiveCard", "version": "1.4", "body": [
        {"type": "TextBlock", "size": "Large", "weight": "Bolder", "wrap": True,
         "text": f"⚠️ S{event['severity']} {event['event_type'].replace('_', ' ')} – "
                 f"{event.get('port_name') or event.get('chokepoint')}"},
        {"type": "TextBlock", "wrap": True, "text": event["summary"]},
        {"type": "TextBlock", "wrap": True, "text": f"**Impact:** {event['operational_impact']}"},
        *([{"type": "TextBlock", "wrap": True, "text": f"**Exposure:** {exposure}"}] if exposure else []),
    ], "actions": [{"type": "Action.OpenUrl", "title": "Source", "url": event["url"]}]}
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
