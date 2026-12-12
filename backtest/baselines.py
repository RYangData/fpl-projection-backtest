"""
The baseline ladder — what any real model must beat, in increasing order of difficulty.

A model is only interesting if it beats these. `fpl_xp` is the important one: it is
FPL's own published projection, shipped in the data, and it is a genuinely strong
opponent. Beating `minutes x ppg` proves very little; beating `fpl_xp` proves a lot.

Every predictor has signature fn(state, candidates) -> {name: points}.
`candidates` have their outcome fields stripped by the harness, so a predictor cannot
cheat even by accident.
"""


def zero(state, cands):
    return {c["name"]: 0.0 for c in cands}


def naive_last(state, cands):
    """Last gameweek's points. Surprisingly hard to beat on MAE, terrible on ranking."""
    out = {}
    for c in cands:
        h = state.hist(c["name"], 1)
        out[c["name"]] = h[-1]["total_points"] if h else 0.0
    return out


def season_ppg(state, cands):
    """Points per appearance so far, times an appearance indicator."""
    out = {}
    for c in cands:
        h = state.hist(c["name"])
        apps = [r for r in h if r["minutes"] > 0]
        out[c["name"]] = (sum(r["total_points"] for r in apps) / len(apps)) if apps else 0.0
    return out


def minutes_x_ppg(state, cands):
    """The old null: start-rate-weighted points per appearance."""
    out = {}
    for c in cands:
        h = state.hist(c["name"])
        if not h:
            out[c["name"]] = 0.0
            continue
        apps = [r for r in h if r["minutes"] > 0]
        ppg = (sum(r["total_points"] for r in apps) / len(apps)) if apps else 0.0
        rate = sum(1 for r in h if r["starts"] >= 1) / len(h)
        out[c["name"]] = ppg * rate
    return out


def form6(state, cands):
    """Mean points over the last 6 appearances — a strong, very simple form signal."""
    out = {}
    for c in cands:
        h = [r for r in state.hist(c["name"]) if r["minutes"] > 0][-6:]
        out[c["name"]] = (sum(r["total_points"] for r in h) / len(h)) if h else 0.0
    return out


def fpl_xp(state, cands):
    """FPL's OWN expected points for this gameweek, shipped in the `xP` column.

    Not scrubbed by the harness because it is a legitimate pre-deadline input: FPL
    publishes it before the round. This is the benchmark that matters.
    """
    return {c["name"]: c.get("xP", 0.0) for c in cands}


def constant_27(state, cands):
    """Everyone gets 2.7 points. The published null from FPL Review's multi-model study,
    where it scores exactly R^2 0.000 with RMSE 3.043 / MAE 2.239 on a screened pool.
    Any model that cannot beat a constant is not a model.
    https://docs.fplreview.com/articles/ultimate-truth/
    """
    return {c["name"]: 2.7 for c in cands}


def pos_fixture_dummy(state, cands):
    """Position + fixture-difficulty only - no player information whatsoever.

    A deliberately humbling baseline: FPL Review measured this at xG R^2 0.283, barely
    below "xG90 over the last 5 matches" (0.288), on 2,021 full-90 player-matches.
    Knowing only someone's position and how hard the fixture is gets you most of the way.
    https://docs.fplreview.com/articles/massive-data/
    """
    base = {"GK": 3.2, "DEF": 3.4, "MID": 3.6, "FWD": 3.8}
    out = {}
    la = state.league_avg("xgc") or 1.35
    for c in cands:
        opp_xgc = 0.0
        h = state.team_hist(c.get("opp", ""), 20)
        if h:
            opp_xgc = sum(a["xgc"] for a in h) / len(h)
        mult = (opp_xgc / la) if la > 0 else 1.0
        out[c["name"]] = base.get(c["pos"], 3.5) * max(0.6, min(1.5, mult))
    return out


LADDER = {
    "constant 2.7 (published null)": constant_27,
    "position+fixture dummy": pos_fixture_dummy,
    "zero": zero,
    "naive_last_gw": naive_last,
    "season_ppg": season_ppg,
    "minutes_x_ppg (old null)": minutes_x_ppg,
    "form_last6": form6,
    "FPL own xP": fpl_xp,
}
