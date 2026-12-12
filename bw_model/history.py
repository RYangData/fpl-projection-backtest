"""
Cross-season history — the data layer that makes the rolling window real.

Source: Vaastav's Fantasy-Premier-League databank (per-gameweek CSVs), which the
Benchwarmers video cites as its historical source. Two full seasons give a
continuous 76-gameweek axis, so a "last 6 gameweeks" window at the season
boundary draws on real data instead of resetting to empty.

Bonus: these CSVs already carry per-gameweek `defensive_contribution`,
`clearances_blocks_interceptions`, `tackles` and `recoveries`, so we do not need
the workbook's weekly-snapshot-differencing trick to recover per-GW DC.
"""
import csv
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history"

# on-disk file stem -> short season tag used on the axis
SEASONS = {"2024-25": "24-25", "2025-26": "25-26"}


# Vaastav's CSVs name teams in full; the FPL API uses 3-letter codes. Without this
# map every team fell through to the promoted-team prior, so NO real defensive data
# reached the clean-sheet model. Verified 2026-08-21: overlap was zero.
TEAM_ALIAS = {
    "Arsenal": "ARS", "Aston Villa": "AVL", "Bournemouth": "BOU", "Brentford": "BRE",
    "Brighton": "BHA", "Burnley": "BUR", "Chelsea": "CHE", "Crystal Palace": "CRY",
    "Everton": "EVE", "Fulham": "FUL", "Ipswich": "IPS", "Leeds": "LEE",
    "Leicester": "LEI", "Liverpool": "LIV", "Man City": "MCI", "Man Utd": "MUN",
    "Newcastle": "NEW", "Nott'm Forest": "NFO", "Southampton": "SOU", "Spurs": "TOT",
    "Sunderland": "SUN", "West Ham": "WHU", "Wolves": "WOL",
    "Coventry": "COV", "Hull": "HUL",
}


def team_code(name: str) -> str:
    """Map a history team name to the FPL API short_name; pass through if already a code."""
    if not name:
        return ""
    if len(name) == 3 and name.isupper():
        return name
    return TEAM_ALIAS.get(name.strip(), name.strip())


def _num(row, key, default=0.0):
    try:
        return float(row.get(key, "") or default)
    except (TypeError, ValueError):
        return default


def load_player_history(seasons=SEASONS):
    """-> {player_name: {"<season>-GW<nn>": {mins, xg, xa, xgc, dc, cbit, tackles,
                                             recoveries, pts, bps, starts, cs, gc,
                                             saves, yc, rc, og, pk_missed, pk_saved,
                                             team, was_home, opponent}}}"""
    hist = collections.defaultdict(dict)
    for stem, tag in seasons.items():
        path = HIST / f"{stem}_gw.csv"
        if not path.exists():
            continue
        for r in csv.DictReader(open(path)):
            gw = r.get("GW") or r.get("round")
            if not (gw or "").strip().isdigit():
                continue
            key = f"{tag}-GW{int(gw):02d}"
            hist[r["name"]][key] = {
                "mins": _num(r, "minutes"),
                "xg": _num(r, "expected_goals"),
                "xa": _num(r, "expected_assists"),
                "xgc": _num(r, "expected_goals_conceded"),
                "dc": _num(r, "defensive_contribution"),
                "cbit": _num(r, "clearances_blocks_interceptions"),
                "tackles": _num(r, "tackles"),
                "recoveries": _num(r, "recoveries"),
                "pts": _num(r, "total_points"),
                "bps": _num(r, "bps"),
                "starts": _num(r, "starts"),
                # These five were MISSING until 2026-08-26 and it was the root cause of two
                # critical bugs. project.py blends a season-to-date rate against the historical
                # rate; with these absent, `sum(g.get("saves", 0) ...)` was always 0, so both
                # blends shrank toward ZERO rather than toward the player's real rate.
                # Consequences measured before the fix:
                #   - disciplinary was structurally 0.000 for 275 players with minutes, against
                #     a true mean of 0.188 pts/90 - it rewarded whoever avoided a card in GW1
                #   - every one of 67 keepers lost ~0.55 save-points per fixture; Verbruggen
                #     kept 0 saves in GW1 and was projected at literally zero indefinitely
                # The columns were in the CSVs all along (see the indices below).
                "saves": _num(r, "saves"),                        # col 28
                "yc": _num(r, "yellow_cards"),                    # col 40
                "rc": _num(r, "red_cards"),                       # col 26
                "og": _num(r, "own_goals"),                       # col 23
                "pk_missed": _num(r, "penalties_missed"),         # col 24
                "pk_saved": _num(r, "penalties_saved"),           # col 25
                "cs": _num(r, "clean_sheets"),
                "gc": _num(r, "goals_conceded"),
                "team": r.get("team", ""),
                "was_home": str(r.get("was_home", "")).lower() == "true",
                "opponent": r.get("opponent_team", ""),
            }
    return dict(hist)


def load_team_history(seasons=SEASONS):
    """Per-team, per-gameweek xG/xGC aggregated from its players' rows.

    A team's xGC in a gameweek is identical on every one of its player rows, so we
    take the max (robust to blanks) rather than summing.
    """
    team = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"xg": 0.0, "xgc": 0.0, "played": 0}))
    for stem, tag in seasons.items():
        path = HIST / f"{stem}_gw.csv"
        if not path.exists():
            continue
        for r in csv.DictReader(open(path)):
            gw = r.get("GW") or r.get("round")
            t = r.get("team", "")
            if not t or not (gw or "").strip().isdigit():
                continue
            key = f"{tag}-GW{int(gw):02d}"
            cell = team[team_code(t)][key]
            cell["xg"] += _num(r, "expected_goals")           # team xG = sum over players
            cell["xgc"] = max(cell["xgc"], _num(r, "expected_goals_conceded"))
            cell["played"] = 1
    return {t: dict(v) for t, v in team.items()}


def load_dc_grid(seasons=SEASONS, min_mins=40):
    """DC conceded by opponent and position — the fixture side of the DC model.

    -> {(opponent_team, position): {"<season>-GW<nn>": {dc, mins}}}
    Only rows with >= `min_mins` minutes count, matching the workbook's filter.
    Position here is the coarse FPL position; the workbook uses a finer manual
    POS2 map (CB/DM/CF...) which the API cannot supply.
    """
    grid = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"dc": 0.0, "mins": 0.0}))
    for stem, tag in seasons.items():
        path = HIST / f"{stem}_gw.csv"
        pl = HIST / f"{stem}_players.csv"
        if not path.exists():
            continue
        pos_by_name = {}
        if pl.exists():
            for p in csv.DictReader(open(pl)):
                nm = f"{p.get('first_name','')} {p.get('second_name','')}".strip()
                pos_by_name[nm] = p.get("element_type", "")
        for r in csv.DictReader(open(path)):
            gw = r.get("GW") or r.get("round")
            if not (gw or "").strip().isdigit():
                continue
            mins = _num(r, "minutes")
            if mins < min_mins:
                continue
            opp = r.get("opponent_team", "")
            pos = pos_by_name.get(r["name"], "")
            if not opp or not pos:
                continue
            key = f"{tag}-GW{int(gw):02d}"
            cell = grid[(opp, pos)][key]
            cell["dc"] += _num(r, "defensive_contribution")
            cell["mins"] += mins
    return {k: dict(v) for k, v in grid.items()}


def sum_window(series: dict, keys: list[str], field: str) -> float:
    """Sum `field` over the gameweek labels in `keys` that exist in `series`."""
    return sum(series[k][field] for k in keys if k in series)


def summarise(hist=None):
    hist = hist or load_player_history()
    axis_keys = sorted({k for d in hist.values() for k in d})
    both = [n for n, d in hist.items()
            if any(k.startswith("24-25") for k in d) and any(k.startswith("25-26") for k in d)]
    return {
        "players": len(hist),
        "gameweek_labels": len(axis_keys),
        "span": (axis_keys[0], axis_keys[-1]) if axis_keys else None,
        "players_spanning_both_seasons": len(both),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(summarise(), indent=1))
    th = load_team_history()
    print(f"teams: {len(th)}")
    g = load_dc_grid()
    print(f"DC grid cells (opponent x position): {len(g)}")
