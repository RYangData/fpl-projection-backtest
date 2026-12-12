#!/usr/bin/env python3
"""Download the public data this repo needs into data/ (not committed).

- data/history/<season>_gw.csv, <season>_players.csv, team_ids.json from
  Vaastav Anand's Fantasy-Premier-League databank
  (https://github.com/vaastav/Fantasy-Premier-League), used by the backtest.
- data/bootstrap.json and data/fixtures.json from the official FPL API, used for
  live projections (`python3 -m bw_model.project <gw> 3`).

Usage:
  python3 scripts/fetch_data.py              # history + live FPL data
  python3 scripts/fetch_data.py --history    # backtest data only
Stdlib only.
"""
import csv
import io
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HIST = DATA / "history"
SEASONS = ("2024-25", "2025-26")
# Pinned databank commit, so the backtest inputs are byte-for-byte reproducible.
VAASTAV_COMMIT = "7ca01d3821a68ced454cd1f2195be40ed697629b"
VAASTAV = f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/{VAASTAV_COMMIT}/data"
FPL = "https://fantasy.premierleague.com/api"
UA = {"User-Agent": "fpl-projection-backtest/1.0"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def fetch_history() -> None:
    HIST.mkdir(parents=True, exist_ok=True)
    team_ids = {}
    for season in SEASONS:
        base = f"{VAASTAV}/{season}"
        (HIST / f"{season}_gw.csv").write_bytes(_get(f"{base}/gws/merged_gw.csv"))
        (HIST / f"{season}_players.csv").write_bytes(_get(f"{base}/players_raw.csv"))
        teams = csv.DictReader(io.StringIO(_get(f"{base}/teams.csv").decode("utf-8")))
        team_ids[season] = {row["name"]: row["id"] for row in teams}
        print(f"history {season}: ok")
    (HIST / "team_ids.json").write_text(json.dumps(team_ids, indent=1))


def fetch_live() -> None:
    DATA.mkdir(exist_ok=True)
    (DATA / "bootstrap.json").write_bytes(_get(f"{FPL}/bootstrap-static/"))
    (DATA / "fixtures.json").write_bytes(_get(f"{FPL}/fixtures/"))
    print("live FPL data: ok")


if __name__ == "__main__":
    fetch_history()
    if "--history" not in sys.argv:
        fetch_live()
