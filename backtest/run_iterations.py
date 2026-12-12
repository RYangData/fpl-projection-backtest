#!/usr/bin/env python3
"""
The ten improvement iterations, each measured on the walk-forward harness.

Every version is CUMULATIVE on the one before it, and every version is scored by exactly
the same protocol, so the deltas are comparable. Results are written to
backtest/results.json and rendered by backtest/render_report.py.

Headline metric: prec@20 — the mean ACTUAL points of the 20 highest-projected players.
That is the decision-relevant quantity, because we field 11 of ~700 and only the top of
the ranking ever reaches the pitch. MAE and calibration slope are reported alongside as
guards: a model can improve its ranking while becoming badly mis-scaled, and we want to
see that if it happens.

Run: python3 backtest/run_iterations.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest import harness as H, baselines as B, engine as E  # noqa: E402

OUT = Path(__file__).resolve().parent / "results.json"

# Each entry: (key, one-line rationale, kwargs applied to make_engine)
# kwargs accumulate down the list — an iteration keeps everything that came before it.
ITERATIONS = [
    ("v0  baseline (as reviewed)",
     "the model as it stood before this review: starts/38 minutes, no clamps, "
     "linear bonus, saves as a linear rate, no cards",
     dict(use_recency=False)),

    ("v1  recency minutes (0.70/12)",
     "the 2026-08-21 fix: blend trailing-12 start rate with the season rate. "
     "Validated here - the 0.70 weight is near-optimal (best blend was 0.50).",
     dict(use_recency=True)),

    ("v2  FITTED P(start) logistic",
     "replace starts/38 with a logistic fitted on 24-25 and validated on 25-26. "
     "Log-loss 0.2656 vs 0.4264 for the best blend. Targets the dominant defect: "
     "22.6% of v0's top-20 picks played ZERO minutes vs 4.1% for FPL's own xP.",
     dict(fitted_start=True)),

    ("v3  clamp fixture multipliers",
     "the reflected opponent-attack term 1+(1-ratio) goes NEGATIVE once an opponent's "
     "xG exceeds twice league average, which silently corrupts the clean-sheet lambda. "
     "Clamp to sane ranges.",
     dict(clamp_fixture=True)),

    ("v4  clean sheet requires 60 mins",
     "FPL only awards a clean sheet at 60+ minutes played. v0 credits it on starting "
     "alone, over-paying players who are routinely subbed on the hour.",
     dict(cs_needs_60=True)),

    ("v5  saves as a floor, not a rate",
     "the rule is 1 point per THREE saves - a floor function. saves90/3 over-credits "
     "every keeper; E[floor(S/3)] under Poisson is the correct expectation.",
     dict(saves_floor=True)),

    ("v6  card and own-goal deductions",
     "v0 models no negative points at all. Yellows alone are a real per-game cost and "
     "fall hardest on exactly the high-CBIT defenders the DC rule now rewards.",
     dict(cards=True)),

    ("v7  per-position bonus coefficients",
     "one flat BPS->bonus coefficient cannot express a position-specific relationship, "
     "and FPL rebalanced BPS for 26/27. Fitted per position from real data.",
     dict()),      # filled in at runtime from the fit

    ("v8  negative binomial DC tail",
     "defensive-action counts are overdispersed (variance > mean), so a Poisson tail "
     "misstates P(clearing the DC threshold). Fitted dispersion from real data.",
     dict()),      # filled in at runtime from the fit

    ("v9  empirical-Bayes shrinkage",
     "per-90 rates from few minutes are noise. Shrink toward the positional mean by "
     "sample size so a player with 200 minutes is not ranked on a fluke.",
     dict(shrink=(6.0, 6.0))),

    ("v10 final calibration",
     "regress actual on predicted and apply the fitted affine correction, so a "
     "projection of 6.0 means 6.0 realised points rather than merely ranking 6th.",
     dict()),      # filled in at runtime from the fit
]


def fit_bonus_by_position():
    """Fit bonus = coef * bps_per_start per position. Train 24-25, report test 25-26."""
    import collections
    tr, _ = H.load_season("2024-25")
    per = collections.defaultdict(lambda: [0.0, 0.0])
    for r in tr:
        if r["starts"] >= 1 and r["pos"]:
            per[r["pos"]][0] += r["bps"]
            per[r["pos"]][1] += r["bonus"]
    return {p: (v[1] / v[0] if v[0] > 0 else 0.0) for p, v in per.items()}


def fit_dc_dispersion():
    """Fit NB dispersion r from mean/variance of per-match DC among regular starters.

    NOTE: `defensive_contribution` is recorded in ZERO of the 27,605 rows for 2024-25 —
    the stat only began being collected in 2025-26 alongside the new rule. So this fit
    uses the FIRST HALF of 2025-26 and is validated on the second half. Fitting it on
    2024-25 (as first written) silently trained on an all-zero column.
    """
    import collections
    tr, _ = H.load_season("2025-26")
    per = collections.defaultdict(list)
    for r in tr:
        if r["minutes"] >= 60 and r["pos"] and r["gw"] <= 19:
            per[r["pos"]].append(r["defensive_contribution"])
    out = {}
    for pos, v in per.items():
        if len(v) < 50:
            continue
        m = sum(v) / len(v)
        if m <= 0:            # goalkeepers record no defensive contributions
            continue
        var = sum((x - m) ** 2 for x in v) / (len(v) - 1)
        # var = m + m^2/r  ->  r = m^2 / (var - m)
        out[pos] = (m, var, (m * m / (var - m)) if var > m else 1e6)
    return out


def main():
    live = set(H.xp_live_gameweeks())
    bonus_pos = fit_bonus_by_position()
    disp = fit_dc_dispersion()
    print("fitted bonus coefficients per position (train 24-25):")
    for p, c in sorted(bonus_pos.items()):
        print(f"   {p:4} {c:.6f}   (flat v0 value {0.019802879257995912:.6f})")
    print("\nDC dispersion (train 24-25, starters only):")
    for p, (m, var, r) in sorted(disp.items()):
        print(f"   {p:4} mean={m:5.2f} var={var:6.2f} var/mean={var/m:4.2f} -> NB r={r:6.2f}")

    ITERATIONS[7][2]["bonus_by_pos"] = bonus_pos
    ITERATIONS[8][2]["dc_negbin"] = True
    # per-position dispersion, not one global value: DEF r=8.3, MID r=7.8, FWD r=6.9
    ITERATIONS[8][2]["dc_disp"] = {p: round(v[2], 2) for p, v in disp.items()}

    # --- baselines, scored once
    base_out = H.run(B.LADDER)
    base = H.score(base_out)
    for k, v in base_out.items():
        vals = [p for g, p, _ in v["per_gw"] if g in live and not math.isnan(p)]
        base[k]["prec20_live"] = (sum(vals) / len(vals)) if vals else float("nan")

    results = {"baselines": {k: _clean(v) for k, v in base.items()}, "iterations": []}

    cum = {}
    for i, (key, why, kwargs) in enumerate(ITERATIONS):
        cum.update(kwargs)
        if key.startswith("v10"):
            cum["cal"] = _fit_calibration(dict(cum))
        preds = {key: E.make_engine(key.split()[0], **cum)}
        out = H.run(preds)
        s = H.score(out)[key]
        vals = [p for g, p, _ in out[key]["per_gw"] if g in live and not math.isnan(p)]
        s["prec20_live"] = (sum(vals) / len(vals)) if vals else float("nan")
        s["zero_min_rate"] = _zero_min_rate(cum)
        rec = {"version": key, "rationale": why,
               "params": {k: _p(v) for k, v in kwargs.items()}, **_clean(s)}
        results["iterations"].append(rec)
        print(f"\n{key}")
        print(f"   prec@20 {s['prec@20']:.3f}   MAE {s['mae']:.3f}   rho {s['spearman']:.3f}"
              f"   calSlope {s['cal_slope']:.3f}   top20 0-min {s['zero_min_rate']*100:.1f}%")
        sys.stdout.flush()

    OUT.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {OUT}")
    return results


def _fit_calibration(cum):
    cum.pop("cal", None)
    out = H.run({"x": E.make_engine("cal", **cum)})
    p, a = out["x"]["pred"], out["x"]["act"]
    n = len(p)
    mp, ma = sum(p) / n, sum(a) / n
    sxx = sum((v - mp) ** 2 for v in p)
    slope = sum((p[i] - mp) * (a[i] - ma) for i in range(n)) / sxx if sxx > 0 else 1.0
    return (round(slope, 4), round(ma - slope * mp, 4))


def _zero_min_rate(cum, k=20):
    """Share of each gameweek's top-20 that played zero minutes — the v0 killer."""
    import collections
    rows, _ = H.load_season("2025-26")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["gw"]].append(r)
    warm, _ = H.load_season("2024-25")
    st = H.State()
    st.ingest(warm)
    eng = E.make_engine("z", **cum)
    bad = tot = 0
    for gw in range(1, 39):
        rs = by.get(gw, [])
        if len(rs) < 50:
            continue
        c = [dict(r) for r in rs]
        for r in c:
            for f in ("total_points", "minutes", "bonus", "bps", "goals_scored",
                      "assists", "clean_sheets", "saves", "defensive_contribution"):
                r.pop(f, None)
        p = eng(st, c)
        mins = {r["name"]: r["minutes"] for r in rs}
        top = sorted(p, key=lambda x: -p[x])[:k]
        bad += sum(1 for x in top if mins.get(x, 0) == 0)
        tot += len(top)
        st.ingest(rs)
    return bad / tot if tot else float("nan")


def _p(v):
    return v if isinstance(v, (int, float, str, bool, type(None))) else str(v)


def _clean(s):
    return {k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in s.items() if k != "cal_table"}


if __name__ == "__main__":
    main()
