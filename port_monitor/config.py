from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

try:  # optional .env support
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # resolve relative paths against project root
    cfg["storage"]["sqlite_path"] = str(ROOT / cfg["storage"]["sqlite_path"])
    cfg["_root"] = str(ROOT)
    return cfg


def port_lookup(cfg: dict) -> dict[str, dict]:
    return {p["unlocode"]: p for p in cfg["ports"]}


def chokepoint_lookup(cfg: dict) -> dict[str, dict]:
    return {c["name"]: c for c in cfg["chokepoints"]}
