"""
Walk-forward per-gameweek backtest — the measurement instrument.

WHY THIS EXISTS
---------------
The previous validation (tests/test_baseline.py) scored a season-TOTAL proxy of the
engine against the next season's totals. Three things were wrong with that:

  1. it did not run the real engine (no fixtures, no clean sheets, no team rates),
  2. season-total prediction is not the task — we pick a squad for ONE gameweek,
  3. it filtered on the TEST season's minutes, i.e. conditioned on the outcome,
     removing precisely the thing a model must predict (who plays).

This harness instead replays the season one gameweek at a time. At gameweek t a
predictor may use rows from gameweeks < t and nothing else. That is the same
information a manager has at the deadline, so the score is honest.

The data carries FPL's own projection in the `xP` column, which gives us a genuine
external benchmark rather than only self-defined baselines.

STDLIB ONLY — numpy/pandas/scipy are not installed in this environment.
"""
import csv
import collections
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history"

# A gameweek row, reduced to what any predictor may look at.
FIELDS_NUM = ("minutes", "total_points", "xP", "expected_goals", "expected_assists",
              "expected_goals_conceded", "bps", "bonus", "starts", "clean_sheets",
              "goals_conceded", "goals_scored", "assists", "saves", "yellow_cards",
              "red_cards", "own_goals", "penalties_missed", "penalties_saved",
              "defensive_contribution", "clearances_blocks_interceptions",
              "tackles", "recoveries", "value", "selected")


def _f(row, key, default=0.0):
    try:
        return float(row.get(key) or default)
    except (TypeError, ValueError):
        return default


def load_season(season):
    """-> (rows, team_by_id) with rows sorted by gameweek.

    Double gameweeks are kept as SEPARATE rows. `history.py` keys on
    (player, gameweek-label) and therefore silently discards the second fixture of a
    double; here every fixture is its own observation, which is what a per-match
    model needs.
    """
    path = HIST / f"{season}_gw.csv"
    rows = []
    team_by_id = {}
    raw = list(csv.DictReader(open(path)))
    # `opponent_team` is a numeric id; `team` is a full name. Recover the mapping via
    # the shared `fixture` id: the two sides of a fixture name each other.
    by_fixture = collections.defaultdict(set)
    for r in raw:
        by_fixture[r.get("fixture", "")].add((r.get("team", ""), r.get("opponent_team", "")))
    for sides in by_fixture.values():
        if len(sides) == 2:
            (ta, oa), (tb, ob) = sorted(sides)
            team_by_id[oa] = tb
            team_by_id[ob] = ta
    for r in raw:
        gw = r.get("GW") or r.get("round")
        if not (gw or "").strip().isdigit():
            continue
        d = {k: _f(r, k) for k in FIELDS_NUM}
        d.update(name=r["name"], pos=r.get("position", ""), team=r.get("team", ""),
                 gw=int(gw), home=str(r.get("was_home", "")).lower() == "true",
                 opp=team_by_id.get(r.get("opponent_team", ""), ""),
                 opp_id=r.get("opponent_team", ""), fixture=r.get("fixture", ""))
        rows.append(d)
    rows.sort(key=lambda x: x["gw"])
    return rows, team_by_id


# ------------------------------------------------------------------ metrics
def spearman(xs, ys):
    """Tie-corrected Spearman = Pearson on average ranks.

    The d^2 shortcut used previously is only valid without ties, and these
    predictions are full of ties (many exact zeros), so it overstated agreement.
    """
    if len(xs) < 3:
        return float("nan")

    def avg_ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = r
            i = j + 1
        return out
    return pearson(avg_ranks(xs), avg_ranks(ys))


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def mae(pred, act):
    return sum(abs(p - a) for p, a in zip(pred, act)) / len(pred) if pred else float("nan")


def rmse(pred, act):
    return math.sqrt(sum((p - a) ** 2 for p, a in zip(pred, act)) / len(pred)) if pred else float("nan")


def precision_at_k(pred, act, k=20):
    """Mean ACTUAL points of the k highest-predicted players.

    This is the decision-relevant metric: we field ~11 of ~700, so the quality of the
    very top of the ranking is what converts into points. Global rank correlation can
    look respectable while the top of the list is junk.
    """
    if len(pred) < k:
        return float("nan")
    idx = sorted(range(len(pred)), key=lambda i: -pred[i])[:k]
    return sum(act[i] for i in idx) / k


def calibration(pred, act, buckets=10):
    """-> (slope, intercept, table). slope<1 means the spread is over-confident."""
    if len(pred) < buckets * 2:
        return float("nan"), float("nan"), []
    order = sorted(range(len(pred)), key=lambda i: pred[i])
    per = len(order) // buckets
    table = []
    for b in range(buckets):
        seg = order[b * per: (b + 1) * per if b < buckets - 1 else len(order)]
        if not seg:
            continue
        table.append((sum(pred[i] for i in seg) / len(seg),
                      sum(act[i] for i in seg) / len(seg), len(seg)))
    n = len(pred)
    mp, ma = sum(pred) / n, sum(act) / n
    sxx = sum((p - mp) ** 2 for p in pred)
    slope = (sum((pred[i] - mp) * (act[i] - ma) for i in range(n)) / sxx) if sxx > 0 else float("nan")
    return slope, ma - slope * mp, table


# ------------------------------------------------------------- the harness
class State:
    """Everything a predictor may legally know before gameweek t.

    Constructed incrementally by the runner, so a predictor physically cannot see the
    future: rows for gameweek t are only appended AFTER predictions for t are taken.
    """

    def __init__(self):
        self.player = collections.defaultdict(list)   # name -> [row, ...] chronological
        self.team = collections.defaultdict(list)     # team -> [per-fixture aggregate]
        self.league = []                              # per-fixture team aggregates
        self.gw = 0

    def ingest(self, rows):
        agg = collections.defaultdict(lambda: {"xg": 0.0, "xgc": 0.0, "gc": 0.0,
                                               "cs": 0, "gf": 0.0, "gw": 0, "home": False})
        for r in rows:
            self.player[r["name"]].append(r)
            key = (r["team"], r["fixture"])
            a = agg[key]
            a["xg"] += r["expected_goals"]
            a["xgc"] = max(a["xgc"], r["expected_goals_conceded"])
            a["gc"] = max(a["gc"], r["goals_conceded"])
            a["gf"] += r["goals_scored"]
            a["cs"] = max(a["cs"], int(r["clean_sheets"] > 0 and r["minutes"] >= 60))
            a["gw"] = r["gw"]
            a["home"] = r["home"]
        for (team, _fx), a in agg.items():
            self.team[team].append(a)
            self.league.append(a)
        self.gw = max((r["gw"] for r in rows), default=self.gw)

    def hist(self, name, n=None):
        h = self.player.get(name, [])
        return h[-n:] if n else h

    def team_hist(self, team, n=None):
        h = self.team.get(team, [])
        return h[-n:] if n else h

    def league_avg(self, field, n=200):
        seg = self.league[-n:] if n else self.league
        return (sum(a[field] for a in seg) / len(seg)) if seg else 0.0


def run(predictors, test_season="2025-26", warmup_season="2024-25",
        first_gw=1, last_gw=38, min_pred_pool=50):
    """Replay `test_season` gameweek by gameweek.

    `warmup_season` is ingested in full first, so gameweek 1 of the test season has a
    real prior instead of nothing — the cross-season window the model is built around.

    A predictor is `fn(state, candidates) -> {name: predicted_points}`.
    `candidates` are the players who ACTUALLY appear in gameweek t, i.e. we score the
    prediction task "how many points will this player return", not "will he be
    selected". Availability is scored separately (see `report_minutes`).
    """
    warm, _ = load_season(warmup_season)
    test, _ = load_season(test_season)
    state = State()
    state.ingest(warm)

    by_gw = collections.defaultdict(list)
    for r in test:
        by_gw[r["gw"]].append(r)

    out = {k: {"pred": [], "act": [], "per_gw": []} for k in predictors}
    for gw in range(first_gw, last_gw + 1):
        rows = by_gw.get(gw, [])
        if len(rows) < min_pred_pool:
            continue
        cands = [dict(r) for r in rows]
        for r in cands:                      # scrub the outcome before handing over
            for k in ("total_points", "minutes", "bonus", "bps", "goals_scored",
                      "assists", "clean_sheets", "saves", "defensive_contribution"):
                r.pop(k, None)
        actual = {r["name"]: r["total_points"] for r in rows}
        for key, fn in predictors.items():
            pred = fn(state, cands)
            ps, as_ = [], []
            for r in rows:
                if r["name"] in pred:
                    ps.append(float(pred[r["name"]]))
                    as_.append(r["total_points"])
            out[key]["pred"] += ps
            out[key]["act"] += as_
            out[key]["per_gw"].append((gw, precision_at_k(ps, as_, 20), mae(ps, as_)))
        state.ingest(rows)
    return out


def xp_live_gameweeks(season="2025-26"):
    """Gameweeks where FPL's `xP` is actually populated.

    The databank ships `xP` as all-zero for many rounds (27 of 38 in 2025-26). Scoring
    it across those rounds silently averages a real projection with dead data and makes
    a strong benchmark look weak. Any comparison against `FPL own xP` must be
    restricted to these gameweeks.
    """
    rows, _ = load_season(season)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["gw"]].append(r)
    return sorted(gw for gw, rs in by.items() if any(r["xP"] != 0 for r in rs))


def score(out):
    res = {}
    for k, v in out.items():
        p, a = v["pred"], v["act"]
        slope, icept, table = calibration(p, a)
        pk = [x[1] for x in v["per_gw"] if not math.isnan(x[1])]
        res[k] = {
            "n": len(p), "mae": mae(p, a), "rmse": rmse(p, a),
            "spearman": spearman(p, a), "pearson": pearson(p, a),
            "prec@20": (sum(pk) / len(pk)) if pk else float("nan"),
            "cal_slope": slope, "cal_intercept": icept, "cal_table": table,
            "mean_pred": (sum(p) / len(p)) if p else float("nan"),
            "mean_act": (sum(a) / len(a)) if a else float("nan"),
        }
    return res


def block_bootstrap_diff(out, a_key, b_key, n_boot=2000, seed=7):
    """Gameweek-clustered bootstrap of the prec@20 difference.

    Resampling players i.i.d. is invalid here: players in the same fixture share a
    clean sheet and a scoreline, so their errors are correlated. We resample whole
    GAMEWEEKS instead, which respects that dependence.
    """
    import random
    rng = random.Random(seed)
    A = {g: v for g, v, _ in out[a_key]["per_gw"]}
    B = {g: v for g, v, _ in out[b_key]["per_gw"]}
    gws = [g for g in A if g in B and not math.isnan(A[g]) and not math.isnan(B[g])]
    if len(gws) < 3:
        return float("nan"), float("nan")
    diffs = []
    for _ in range(n_boot):
        s = [gws[rng.randrange(len(gws))] for _ in range(len(gws))]
        diffs.append(sum(A[g] - B[g] for g in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]


def print_report(res, title="walk-forward backtest"):
    print(f"\n{title}   (test 2025-26, warmup 2024-25)")
    print(f"{'PREDICTOR':28}{'n':>7}{'MAE':>7}{'RMSE':>7}{'rho':>7}{'prec@20':>9}{'calSlope':>10}")
    print("-" * 75)
    for k, s in sorted(res.items(), key=lambda kv: -kv[1]["prec@20"]):
        print(f"{k:28}{s['n']:>7}{s['mae']:>7.3f}{s['rmse']:>7.3f}"
              f"{s['spearman']:>7.3f}{s['prec@20']:>9.3f}{s['cal_slope']:>10.3f}")
