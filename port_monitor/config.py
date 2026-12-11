from __future__ import annotations

import copy
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SOURCES_FILE = "sources_admin.json"   # written by the dashboard's Sources admin page, next to the DB
log = logging.getLogger(__name__)

try:  # optional .env support
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def load_config(path: str | Path | None = None, use_overrides: bool = True) -> dict:
    """config.yaml, with the Sources admin settings (if saved) applied on top of `sources`."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # resolve relative paths against project root
    cfg["storage"]["sqlite_path"] = str(ROOT / cfg["storage"]["sqlite_path"])
    cfg["_root"] = str(ROOT)
    saved = load_saved_sources(cfg) if use_overrides else None
    if saved:
        cfg["sources"] = apply_sources_overlay(cfg["sources"], saved["sources"])
        cfg["_sources_saved_at"] = saved.get("saved_at")
        log.info("Sources: admin settings from %s", sources_path(cfg))
    return cfg


# ---------------------------------------------------------------- Sources admin overrides
def sources_path(cfg: dict) -> Path:
    return Path(cfg["storage"]["sqlite_path"]).parent / SOURCES_FILE


def apply_sources_overlay(sources: dict, overlay: dict) -> dict:
    """Overlay one level deep: e.g. gdelt.enabled is replaced but gdelt.themes is kept from config.yaml.
    Values inside a group (lists of feeds, query dicts) are replaced whole, so deletions stick."""
    out = copy.deepcopy(sources)
    for group, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(group), dict):
            out[group].update(copy.deepcopy(value))
        else:
            out[group] = copy.deepcopy(value)
    return out


def load_saved_sources(cfg: dict) -> dict | None:
    p = sources_path(cfg)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:  # a corrupt file must not take the dashboard or the daily run down
        log.warning("Ignoring unreadable %s: %s", p, e)
        return None


def save_sources(cfg: dict, overlay: dict) -> Path:
    p = sources_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {"saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sources": overlay}
    p.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return p


def reset_sources(cfg: dict) -> None:
    sources_path(cfg).unlink(missing_ok=True)


def port_lookup(cfg: dict) -> dict[str, dict]:
    return {p["unlocode"]: p for p in cfg["ports"]}


def chokepoint_lookup(cfg: dict) -> dict[str, dict]:
    return {c["name"]: c for c in cfg["chokepoints"]}
