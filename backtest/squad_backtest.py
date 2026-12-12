#!/usr/bin/env python3
"""
SQUAD-LEVEL backtest — the metric that actually matches the task.

`harness.py` measures RANKING (prec@20: mean actual points of the top 20 projected players).
That drove 52 rounds of real improvement, but it is not the objective. It ignores:

  - the GBP 100m budget, the max-3-per-club rule and legal formations
  - squad INERTIA: one free transfer a week, so today's squad is mostly next month's squad
  - the fact that you field 11 of 15, with autosubs

This module instead does what a manager does: build a squad from pre-deadline information,
carry it forward week to week, make a limited number of transfers, and score the REAL points
of the XI it fielded.

It is much less flattering than prec@20, and it is the metric that revealed the planning
horizon was wrong (worth ~145 points a season - see
decisions/2026-08-25-objective-and-zero-xgc.md).

SIMPLIFICATIONS, stated plainly because they bound the result:
  - transfers are greedy single swaps, not a multi-period optimum
  - no -4 hits, no chips, no price changes, no team-value growth
  - the XI is chosen on the model's own EP, so a bad projection costs twice (picked AND
    fielded) - which is realistic
  - captain is the model's top EP in the XI

Run: python3 backtest/squad_backtest.py [--horizon 3]
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))
from backtest import harness as H, engine as E  # noqa: E402
import pick_squad as P  # noqa: E402

SCRUB = ("total_points", "minutes", "bonus", "bps", "goals_scored", "assists",
         "clean_sheets", "saves", "defensive_contribution")

SHIPPED = dict(
    use_recency=True, fitted_start=True, clamp_fixture=True, cs_needs_60=True,
    saves_floor=True, cards=True, dc_negbin=True, shrink=(9.0, 9.0),
    nudge=False, goals_boost=1.0, gc_floor=True, fx_pow=0.40, minute_states=True,
    dc_disp={"DEF": None, "MID": 6.0, "FWD": 6.0}, dc_fixture=0.15,
    team_form_n=20, ha_split=0.25,
    bonus_by_pos={"GK": 0.016060, "DEF": 0.015636, "MID": 0.018475, "FWD": 0.040445},
)


def blended_pred(eng, state, by_gw, gw, horizon):
    """Mean projection over the next `horizon` gameweeks — the planning objective.

    Averaging (rather than summing) keeps the scale comparable to a 1-gameweek projection so
    the optimiser's other terms do not need rescaling.
    """
    agg = collections.defaultdict(float)
    cnt = collections.Counter()
    for k in range(horizon):
        rs = by_gw.get(gw + k, [])
        if len(rs) < 50:
            continue
        cands = [dict(r) for r in rs]
        for r in cands:
            for f in SCRUB:
                r.pop(f, None)
        for name, v in eng(state, cands).items():
            agg[name] += v
            cnt[name] += 1
    return {n: agg[n] / cnt[n] for n in agg if cnt[n]}


def as_pool(pred, rows):
    """Shape the projection into the record format model/pick_squad.py expects."""
    out = []
    for r in rows:
        ep = pred.get(r["name"], 0.0)
        if ep <= 0:
            continue
        out.append(dict(id=r["name"], name=r["name"], pos=r["pos"], team=r["team"],
                        price=r["value"] / 10.0, ep=ep, own=10.0, start_prob=0.85,
                        p_dc=0.0, if_start=ep, status="a"))
    return out


def best_single_swap(squad, pool):
    """The greedy transfer: the single legal swap that most improves the objective."""
    base = P.best_xi(squad)
    if not base:
        return None
    have = {p["name"] for p in squad}
    best = None
    for i, out_p in enumerate(squad):
        for cand in pool:
            if cand["name"] in have or cand["pos"] != out_p["pos"]:
                continue
            trial = squad[:i] + [cand] + squad[i + 1:]
            if sum(x["price"] for x in trial) > P.BUDGET + 1e-9:
                continue
            if max(collections.Counter(x["team"] for x in trial).values()) > P.TEAM_MAX:
                continue
            b = P.best_xi(trial)
            if b and b[0] > base[0] + 1e-9 and (best is None or b[0] > best[0]):
                best = (b[0], trial)
    return best[1] if best else None


def run(horizon=3, transfers_per_gw=1, test="2025-26", warmup="2024-25", cfg=None):
    """-> list of (gameweek, realised XI points including the captain's double)."""
    rows, _ = H.load_season(test)
    warm, _ = H.load_season(warmup)
    by_gw = collections.defaultdict(list)
    for r in rows:
        by_gw[r["gw"]].append(r)
    state = H.State()
    state.ingest(warm)
    eng = E.make_engine("squad", **(cfg or SHIPPED))

    squad = None
    per_gw = []
    for gw in sorted(by_gw):
        rs = by_gw[gw]
        if len(rs) < 50:
            continue
        pred = blended_pred(eng, state, by_gw, gw, horizon)
        pool = as_pool(pred, rs)
        if len(pool) < 60:
            state.ingest(rs)
            continue
        by_name = {p["name"]: p for p in pool}

        if squad is None:
            squad = P.build(pool)
        else:
            # refresh held players' projections; rebuild if any is no longer available
            refreshed = [by_name.get(p["name"]) for p in squad]
            if any(x is None for x in refreshed):
                squad = P.build(pool)
            else:
                squad = refreshed
                for _ in range(transfers_per_gw):
                    nxt = best_single_swap(squad, pool)
                    if not nxt:
                        break
                    squad = nxt

        if len(squad) != 15:
            state.ingest(rs)
            continue
        b = P.best_xi(squad)
        if not b:
            state.ingest(rs)
            continue
        _, xi, _, _ = b
        actual = {r["name"]: r["total_points"] for r in rs}
        cap = max(xi, key=lambda p: p["ep"])
        pts = sum(actual.get(p["name"], 0) for p in xi) + actual.get(cap["name"], 0)
        per_gw.append((gw, pts))
        state.ingest(rs)
    return per_gw


def report(per_gw, label):
    if not per_gw:
        print(f"{label:34}  no gameweeks scored")
        return
    pts = [p for _, p in per_gw]
    h1 = [p for g, p in per_gw if g <= 19]
    h2 = [p for g, p in per_gw if g > 19]
    print(f"{label:34}{statistics.mean(pts):>8.1f}{statistics.mean(h1) if h1 else 0:>9.1f}"
          f"{statistics.mean(h2) if h2 else 0:>9.1f}{statistics.mean(pts)*38:>10.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=None,
                    help="planning horizon in gameweeks; default sweeps 1/2/3/5")
    a = ap.parse_args()
    print("SQUAD-LEVEL BACKTEST — build a squad, carry it, 1 transfer/gw, score real points")
    print("(the real GW1 2026-27 average was 50; a decent manager beats ~55)\n")
    print(f"{'config':34}{'pts/gw':>8}{'GW1-19':>9}{'GW20-38':>9}{'season':>10}")
    print("-" * 70)
    if a.horizon:
        report(run(horizon=a.horizon), f"horizon {a.horizon}")
    else:
        for h in (1, 2, 3, 5):
            report(run(horizon=h), f"horizon {h} gameweek(s)")
        print()
        report(run(horizon=3, transfers_per_gw=0), "horizon 3, NO transfers (floor)")
        report(run(horizon=3, transfers_per_gw=15), "horizon 3, unlimited (ceiling)")


if __name__ == "__main__":
    main()
