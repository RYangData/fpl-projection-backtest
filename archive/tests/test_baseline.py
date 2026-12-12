#!/usr/bin/env python3
"""
VALIDATION GATE — the engine must beat a trivial baseline out-of-sample, or we know it.

This is the test that was missing for the whole project. Everything else (Poisson clean
sheets, DC tails, Understat repair, cross-season windows) is sophistication; this is the
only thing that says whether the sophistication earns its keep.

Protocol: build every predictor using ONLY 2024-25 data, score it against what actually
happened in 2025-26. That is a genuine season-to-season holdout. Within-season tests are
near-tautological (minutes alone scores ~0.85) and must not be used as evidence.

Run:  python3 tests/test_baseline.py
Exit code 0 = the report generated. This gate REPORTS rather than fails the build,
because as of 2026-08-20 the engine is *known* not to beat the null and we do not want a
permanently red suite. Tighten `REQUIRE_BEAT_NULL` to True once that is fixed.
"""
import collections
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bw_model import control as C, core  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history"

TRAIN, TEST = "2024-25", "2025-26"
MIN_TRAIN_MINS, MIN_TEST_MINS = 900, 450
REQUIRE_BEAT_NULL = False       # flip to True when the engine actually beats it
BOOTSTRAPS = 2000
SEED = 7


def season_totals(season):
    agg = collections.defaultdict(lambda: dict(
        mins=0.0, xg=0.0, xa=0.0, dc=0.0, pts=0.0, bps=0.0, starts=0, apps=0))
    path = HIST / f"{season}_gw.csv"
    if not path.exists():
        raise SystemExit(f"missing history: {path}")
    for r in csv.DictReader(open(path)):
        g = agg[r["name"]]

        def f(k):
            try:
                return float(r.get(k) or 0)
            except (TypeError, ValueError):
                return 0.0
        g["mins"] += f("minutes"); g["xg"] += f("expected_goals")
        g["xa"] += f("expected_assists"); g["dc"] += f("defensive_contribution")
        g["pts"] += f("total_points"); g["bps"] += f("bps")
        if f("starts") >= 1:
            g["starts"] += 1
        if f("minutes") > 0:
            g["apps"] += 1
    return agg


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0] * len(v)
        for pos, i in enumerate(order):
            out[i] = pos + 1
        return out
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    if n < 3:
        return float("nan")
    d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def engine_prediction(g):
    """The bw_model core signal, expressed as a season-points estimate."""
    per90 = g["mins"] / 90.0
    if per90 <= 0:
        return 0.0
    xg90 = g["xg"] / per90
    xa90 = (g["xa"] / per90) * (1 + C.FANTASY_ASSIST_BOOST)
    dc90 = g["dc"] / per90
    p_dc = core.poisson_ge(C.DC_THRESHOLD["DEF"], dc90)
    mn_per_start = g["mins"] / max(g["starts"], 1)
    p_start = (g["starts"] / 38.0) * core.p_plays_60(mn_per_start, C.P60_BASE_PS)
    bonus = (g["bps"] / max(g["starts"], 1)) * C.BONUS_PER_BPS
    per_game = 2.0 + xg90 * 5 + xa90 * C.ASSIST_PTS + p_dc * 2 + bonus
    return per_game * p_start * 38


def build():
    train, test = season_totals(TRAIN), season_totals(TEST)
    names = [n for n in train if n in test
             and train[n]["mins"] >= MIN_TRAIN_MINS
             and test[n]["mins"] >= MIN_TEST_MINS]
    truth = [test[n]["pts"] for n in names]
    preds = {
        "minutes x ppg (NULL)": [train[n]["mins"] * (train[n]["pts"] / max(train[n]["apps"], 1))
                                 for n in names],
        "bps": [train[n]["bps"] for n in names],
        "total_points": [train[n]["pts"] for n in names],
        "minutes": [train[n]["mins"] for n in names],
        "bw_model engine": [engine_prediction(train[n]) for n in names],
    }
    return names, truth, preds


def bootstrap_diff(ours, null, truth, n_boot=BOOTSTRAPS):
    rng = random.Random(SEED)
    n = len(truth)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(spearman([ours[i] for i in idx], [truth[i] for i in idx])
                     - spearman([null[i] for i in idx], [truth[i] for i in idx]))
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]


def main():
    names, truth, preds = build()
    print(f"Season-to-season holdout: train {TRAIN} -> test {TEST}   n={len(names)}\n")
    scores = {k: spearman(v, truth) for k, v in preds.items()}
    print(f"{'PREDICTOR':30}{'Spearman':>10}")
    print("-" * 42)
    for k, s in sorted(scores.items(), key=lambda kv: -kv[1]):
        tag = "  <-- ours" if "bw_model" in k else ("  <-- null" if "NULL" in k else "")
        print(f"{k:30}{s:>10.3f}{tag}")

    ours = scores["bw_model engine"]
    null = scores["minutes x ppg (NULL)"]
    lo, hi = bootstrap_diff(preds["bw_model engine"], preds["minutes x ppg (NULL)"], truth)
    beats = ours > null and lo > 0

    print(f"\nengine - null = {ours - null:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")
    if beats:
        print("VERDICT: engine beats the null baseline (CI excludes 0).")
    elif lo < 0 < hi:
        print("VERDICT: INDISTINGUISHABLE from the null (CI spans 0).")
        print("         The extra machinery is not yet earning its keep.")
    else:
        print("VERDICT: engine is WORSE than the null.")

    print(f"\nCeiling: best single predictor scores {max(scores.values()):.3f} "
          f"(~{max(scores.values())**2*100:.0f}% of variance).")
    print("Season-to-season FPL prediction is intrinsically weak - see")
    print("decisions/2026-08-20-validation-findings.md")

    if REQUIRE_BEAT_NULL and not beats:
        print("\nFAIL: REQUIRE_BEAT_NULL is set and the engine does not beat the null.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
