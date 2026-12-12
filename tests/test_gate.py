#!/usr/bin/env python3
"""
VALIDATION GATE — walk-forward, and it can actually FAIL.

Replaces tests/test_baseline.py, which had three defects:
  1. it scored a hand-written PROXY of the engine, not the engine (no fixtures, no clean
     sheets, no team rates), then attributed the result to "the engine";
  2. it predicted SEASON TOTALS from the prior season, which is not the task - we pick a
     squad for one gameweek;
  3. it filtered on the TEST season's minutes, conditioning on the outcome and removing
     precisely what a model must predict (who plays).
  4. REQUIRE_BEAT_NULL was False, so it could never fail. A gate that cannot fail is
     documentation, not a gate.

This version replays 2025-26 one gameweek at a time and asserts that the engine beats
the trivial baselines on prec@20 - the mean ACTUAL points of its 20 highest-projected
players, which is the quantity that converts into a squad.

Thresholds are set slightly below measured performance so ordinary noise does not fail
the build, but a real regression does.

Run: python3 tests/test_gate.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest import harness as H, baselines as B, engine as E  # noqa: E402

# The shipped configuration. Mirrors bw_model/control.py after the 2026-08-21 review.
SHIPPED = dict(
    use_recency=True, fitted_start=True, clamp_fixture=True, cs_needs_60=True,
    saves_floor=True, cards=True, dc_negbin=True, shrink=(9.0, 9.0),
    nudge=False, goals_boost=1.0,
    # DEF None = Poisson; MID/FWD r=6. Revised after a peer review challenged the first
    # (pooled-variance) fit - see control.DC_DISPERSION.
    dc_disp={"DEF": None, "MID": 6.0, "FWD": 6.0},
    dc_fixture=0.15,        # DC rises vs strong attacks, opposite to clean sheets
    team_form_n=20,         # round 36: re-tuned after fixture damping (was 15)
    ha_split=0.25,          # blend in venue-specific team rates
    gc_floor=True,          # -1 per TWO conceded, not capped at -1
    fx_pow=0.40,            # round 30: the model OVER-reacts to fixtures; damp them
    minute_states=True,     # round 52: EV is NOT linear in minutes (a sub cannot get a CS)

    bonus_by_pos={"GK": 0.016060, "DEF": 0.015636, "MID": 0.018475, "FWD": 0.040445},
)

# measured 2026-08-22 after rounds 12-21: prec@20 4.117, MAE 0.943
MIN_PREC20 = 4.10   # measured 4.258 after rounds 30/36
MAX_MAE = 1.00      # note: the minute-state fix trades a little MAE for correctness
MAX_ZERO_MIN = 0.12        # share of top-20 picks who play no minutes
MUST_BEAT = ("minutes_x_ppg (old null)", "naive_last_gw", "season_ppg", "form_last6",
             "constant 2.7 (published null)", "position+fixture dummy")


def main():
    preds = dict(B.LADDER)
    preds["engine"] = E.make_engine("shipped", **SHIPPED)
    out = H.run(preds)
    res = H.score(out)
    H.print_report(res, "VALIDATION GATE (walk-forward per gameweek)")

    eng = res["engine"]
    fails = []

    print()
    if eng["prec@20"] < MIN_PREC20:
        fails.append(f"prec@20 {eng['prec@20']:.3f} below floor {MIN_PREC20}")
    else:
        print(f"  pass  prec@20 {eng['prec@20']:.3f} >= {MIN_PREC20}")

    if eng["mae"] > MAX_MAE:
        fails.append(f"MAE {eng['mae']:.3f} above ceiling {MAX_MAE}")
    else:
        print(f"  pass  MAE {eng['mae']:.3f} <= {MAX_MAE}")

    for b in MUST_BEAT:
        lo, hi = H.block_bootstrap_diff(out, "engine", b)
        if eng["prec@20"] <= res[b]["prec@20"]:
            fails.append(f"engine does not beat {b} "
                         f"({eng['prec@20']:.3f} vs {res[b]['prec@20']:.3f})")
        else:
            sig = "significant" if lo > 0 else "not significant"
            print(f"  pass  beats {b:26} by {eng['prec@20']-res[b]['prec@20']:+.3f} "
                  f"CI [{lo:+.3f},{hi:+.3f}] {sig}")

    # calibration: a projection of 6.0 should mean roughly 6.0 realised points
    if not (0.85 <= eng["cal_slope"] <= 1.20):
        fails.append(f"calibration slope {eng['cal_slope']:.3f} outside [0.85, 1.20]")
    else:
        print(f"  pass  calibration slope {eng['cal_slope']:.3f} within [0.85, 1.20]")

    # TOP-DECILE LEVEL. The aggregate slope hides what happens to the players you actually
    # own. Checked 2026-09-03 after "the expected points seems low": the top decile of
    # projections realises MORE than projected, ratio 1.069 - i.e. a strong squad's EP runs
    # ~7% conservative. That is the deliberate price of SHRINK_K=9, which is the prec@20
    # optimum; measured sensitivity (prec@20 / top-decile ratio):
    #     k=3  4.184 / 1.031     k=5  4.191 / 1.048     k=7  4.246 / 1.059
    #     k=9  4.261 / 1.069  <- shipped, best ranking
    #     k=12 4.200 / 1.082     k=16 4.145 / 1.104
    # Less shrinkage buys level and sells ranking. Squad choice depends on ranking, so k=9
    # stays and the ~7% conservatism is accepted and documented rather than tuned away.
    # This gate exists so the bias cannot silently WIDEN.
    mp, ma, _ = eng["cal_table"][-1]
    top_ratio = ma / mp if mp else float("nan")
    if not (0.95 <= top_ratio <= 1.15):
        fails.append(f"top-decile actual/predicted {top_ratio:.3f} outside [0.95, 1.15] - "
                     f"projected {mp:.3f}, realised {ma:.3f}")
    else:
        print(f"  pass  top-decile actual/predicted {top_ratio:.3f} within [0.95, 1.15] "
              f"(projected {mp:.3f}, realised {ma:.3f})")

    print("\nHONEST LIMITS (not gated, but do not lose sight of them):")
    if "FPL own xP" in out:
        live = set(H.xp_live_gameweeks())

        def _live_prec(key):
            vals = [v for g, v, _ in out[key]["per_gw"] if g in live and not math.isnan(v)]
            return sum(vals) / len(vals) if vals else float("nan")

        print(f"  - on the {len(live)} gameweeks where FPL's own xP is populated, it scores "
              f"prec@20 {_live_prec('FPL own xP'):.3f} vs the engine's "
              f"{_live_prec('engine'):.3f}. FPL has team news the model does not.")
    print("  - every comparison above rests on ONE test season (2025-26); the CIs are a "
          "gameweek-clustered bootstrap within that season, not across seasons.")

    print(f"\n{'=' * 70}")
    if fails:
        print(f"GATE FAILED ({len(fails)}):")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
