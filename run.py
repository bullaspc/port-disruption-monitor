"""CLI entry point.

    python run.py --demo              # sample articles, no internet needed
    python run.py --demo --no-llm     # sample articles, heuristic classifier (no API key)
    python run.py                     # live RSS + GDELT, Claude classification
    python run.py --schedule path/to/schedule.csv --reset
"""
import argparse
import logging
from pathlib import Path

from port_monitor.config import load_config
from port_monitor.pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Middle East port disruption monitor")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--demo", action="store_true", help="use sample_data/articles.json instead of live news")
    ap.add_argument("--no-llm", action="store_true", help="heuristic classifier instead of Claude")
    ap.add_argument("--schedule", default=None, help="vessel schedule CSV (default: sample)")
    ap.add_argument("--no-alerts", action="store_true", help="do not post Teams alerts")
    ap.add_argument("--reset", action="store_true", help="delete the local SQLite DB first")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if args.reset:
        Path(cfg["storage"]["sqlite_path"]).unlink(missing_ok=True)

    stats = run(cfg, demo=args.demo, use_llm=not args.no_llm, schedule_path=args.schedule,
                send_alerts=not args.no_alerts)
    print("\n=== Run summary ===")
    for k, v in stats.items():
        if k != "summary":
            print(f"{k:>15}: {v}")
    print(f"\n{stats['summary']}\n")


if __name__ == "__main__":
    main()
