#!/usr/bin/env python3
"""Walk-forward replay of the CURRENT-SEASON BLEND in `core.p_start_fitted`.

WHY THIS FILE EXISTS
--------------------
`control.CURRENT_SEASON_BLEND_K` says in its own comment:

    CAVEAT: the walk-forward GATE cannot see this change. backtest/engine.py is a separate
    code path with no newcomer branch and its own P(start); the gate exercises that, not
    project.py. The evidence for this parameter is the log-loss and calibration replay
    above, not the gate.

That replay was run once, in a scratch script, and never persisted - so the numbers quoted in
`control.py` and in `decisions/2026-09-03-current-season-blend.md` could not be reproduced, let
alone re-used to referee a CHANGE to the blend. This is that replay, persisted.

THE EXPERIMENT
--------------
Production projects 26-27 with a logistic whose feature axis ends at 25-26 GW38: the prior is
BLIND to the season being predicted, and every scrap of current-season information arrives
through `starts_this_season` / `eligible_gws_this_season`. The replay reproduces that structure
one season earlier:

    prior      logistic on the 24-25 axis (dead-zone stepped back to GW36, as production does)
    evidence   starts observed in 25-26 rounds 1..g-1, counting only rounds the player was
               REGISTERED for (a row in the CSV) - the newcomer trap, see NEWCOMER_CURRENT_SEASON_K
    label      did he start 25-26 round g

The shipped START_WEIGHTS/START_INTERCEPT ARE the 24-25 fit (see core.py), so using them here is
the same "fit on 24-25, predict 25-26" design, not a leak.

Metrics: log-loss AND expected calibration error, separately - LEARNINGS 6, "a log-loss win can
hide miscalibration". Beta-smoothing is included as a variant because the decision doc records it
being tried and rejected; a replay that cannot reproduce a rejection is not reproducing the
experiment.

STDLIB ONLY.

    python3 backtest/replay_start_blend.py              # baseline table + lambda sweep
    python3 backtest/replay_start_blend.py --player Konsa
"""
import argparse
import collections
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bw_model import core, history as H          # noqa: E402
from bw_model import control as C                # noqa: E402

PREV, CUR = "24-25", "25-26"


# ------------------------------------------------------------------ data
def build_replay_set():
    """-> (priors, obs) where
    priors[name] = pre-season P(start) from the 24-25 axis only, floor included
    obs[name]    = {round: started(0/1)} for 25-26, one entry per REGISTERED round
    """
    hist = H.load_player_history()
    axis = core.build_axis("23-24", PREV)
    priors, obs = {}, {}
    for name, series in hist.items():
        prev = {k: v for k, v in series.items() if k.startswith(PREV)}
        cur = {k: v for k, v in series.items() if k.startswith(CUR)}
        if not prev or not cur:
            continue                              # need a prior AND a season to replay
        p, tag = core.p_start_fitted(prev, axis, PREV, 38, status="a", chance=None)
        if tag == "no-history":
            continue
        priors[name] = p
        rounds = {}
        for k, g in cur.items():
            r = int(k.split("GW")[1])
            rounds[r] = max(rounds.get(r, 0), 1 if g.get("starts", 0) >= 1 else 0)
        obs[name] = dict(sorted(rounds.items()))
    return priors, obs


# ------------------------------------------------------- candidate rules
def rule_prior(prior, seen, k=None, lam=None, a=0.0):
    """The OLD behaviour: ignore the current season entirely."""
    return prior


def rule_rate(prior, seen, k=None, lam=None, a=0.0):
    """Current-season rate alone. Recorded as WORSE than either component blended."""
    return sum(s for _, s in seen) / len(seen) if seen else prior


def rule_flat(prior, seen, k=1.5, lam=None, a=0.0):
    """SHIPPED: unweighted season-to-date rate, w = n/(n+k)."""
    if not seen:
        return prior
    n = len(seen)
    obs = (sum(s for _, s in seen) + a) / (n + 2 * a)
    w = n / (n + k)
    return w * obs + (1.0 - w) * prior


def rule_recency(prior, seen, k=1.5, lam=0.7, a=0.0):
    """CANDIDATE: exponentially recency-weighted rate, and Neff in the blend weight.

    `seen` is chronological, so weight lam**age with age 0 for the most recent gameweek.
    Neff = sum of weights replaces n, so the blend cannot claim more evidence than the
    weighting actually uses - at lam=0.7 four gameweeks are worth 2.53, not 4.
    """
    if not seen:
        return prior
    wts = [lam ** i for i in range(len(seen) - 1, -1, -1)]
    neff = sum(wts)
    obs = (sum(w * s for w, (_, s) in zip(wts, seen)) + a) / (neff + 2 * a)
    w = neff / (neff + k)
    return w * obs + (1.0 - w) * prior


# ---------------------------------------------------------------- metrics
def log_loss(rows):
    eps = 1e-12
    return -sum(y * math.log(max(p, eps)) + (1 - y) * math.log(max(1 - p, eps))
                for p, y in rows) / len(rows)


def brier(rows):
    return sum((p - y) ** 2 for p, y in rows) / len(rows)


def calibration(rows, bands=10):
    """-> (ece, worst_signed_gap, table). Positive gap = predicted HOT."""
    buckets = collections.defaultdict(list)
    for p, y in rows:
        buckets[min(bands - 1, int(p * bands))].append((p, y))
    ece, worst, table = 0.0, 0.0, []
    for b in sorted(buckets):
        v = buckets[b]
        pred = sum(p for p, _ in v) / len(v)
        act = sum(y for _, y in v) / len(v)
        ece += len(v) / len(rows) * abs(pred - act)
        if abs(pred - act) > abs(worst):
            worst = pred - act
        table.append((b / bands, pred, act, len(v)))
    return ece, worst, table


def score(priors, obs, rule, n_lo=1, n_hi=99, only=None, **kw):
    """-> [(p, y)] over player-gameweeks whose evidence count n is in [n_lo, n_hi].

    The n window matters more than the totals. Production spends most of a season at small n -
    the blend is nearly all-rate by n=20 - so a rule that only wins at large n would be winning
    where the decision has already been made.
    """
    rows = []
    for name, rounds in obs.items():
        prior = priors[name]
        seq = list(rounds.items())
        for i in range(1, len(seq)):
            if not (n_lo <= i <= n_hi):
                continue
            seen = seq[:i]
            if only and not only(seen):
                continue
            p = rule(prior, seen, **kw)
            # production applies the zero-minute cap AFTER the blend; replicate it so a rule
            # is not credited for work the cap already does
            if all(s == 0 for _, s in seen):
                cap = C.ZERO_MINUTE_START_CAP.get(len(seen), C.ZERO_MINUTE_CAP_FLOOR)
                p = min(p, cap)
            rows.append((max(0.0, min(0.99, p)), float(seq[i][1])))
    return rows


def check_parity_with_core(priors, obs):
    """The harness must compute the SAME blend production does.

    LEARNINGS 2: two implementations of one idea is this repo's most productive bug source, and
    a replay that has silently drifted from `core.p_start_fitted` would referee the wrong rule.
    So assert equality on real players rather than trusting the two to match by inspection.
    """
    hist = H.load_player_history()
    axis = core.build_axis("23-24", PREV)
    checked = 0
    for name in sorted(obs)[:200]:
        prev = {k: v for k, v in hist[name].items() if k.startswith(PREV)}
        for seq in ([0, 0, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 1, 0, 1]):
            got, _ = core.p_start_fitted(prev, axis, PREV, 38, season_starts_seq=seq)
            want = rule_recency(priors[name], [(i, s) for i, s in enumerate(seq)],
                                k=C.CURRENT_SEASON_BLEND_K, lam=C.CURRENT_SEASON_BLEND_LAMBDA)
            want = max(0.0, min(0.99, want))
            if abs(got - want) > 1e-9:
                raise SystemExit(f"REPLAY HAS DRIFTED FROM core.p_start_fitted: {name} "
                                 f"seq={seq} core={got:.6f} replay={want:.6f}")
            checked += 1
    print(f"parity with core.p_start_fitted: OK on {checked} cases "
          f"(lam={C.CURRENT_SEASON_BLEND_LAMBDA}, k={C.CURRENT_SEASON_BLEND_K})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", help="print the per-gameweek trace for one player")
    ap.add_argument("--lam", type=float, default=None, help="single lambda instead of a sweep")
    a = ap.parse_args()

    priors, obs = build_replay_set()
    n_pg = sum(max(0, len(v) - 1) for v in obs.values())
    print(f"replay population: {len(obs)} established players, {n_pg} player-gameweeks")
    print(f"prior = logistic on {PREV} only; labels = {CUR} starts")
    check_parity_with_core(priors, obs)
    print()

    if a.player:
        hits = [n for n in obs if a.player.lower() in n.lower()]
        for name in hits:
            seq = list(obs[name].items())
            print(f"{name}  prior {priors[name]:.3f}")
            for i in range(1, len(seq)):
                seen = seq[:i]
                print(f"  gw{seq[i][0]:>2}  seen {''.join(str(s) for _, s in seen):<20}"
                      f" flat {rule_flat(priors[name], seen):.3f}"
                      f"  rec(0.7) {rule_recency(priors[name], seen, lam=0.7):.3f}"
                      f"  actual {seq[i][1]}")
        return

    def row(label, rule, n_lo=1, n_hi=99, only=None, **kw):
        r = score(priors, obs, rule, n_lo=n_lo, n_hi=n_hi, only=only, **kw)
        ll = log_loss(r)
        ece, worst, _ = calibration(r)
        print(f"  {label:<34}{ll:>8.4f}{brier(r):>9.4f}{ece:>8.4f}{worst:>+9.3f}{len(r):>8}")
        return ll, ece

    lams = [a.lam] if a.lam else [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    # n=1..8 is the live regime: GW2-GW9, where the season's transfers are actually made.
    for n_lo, n_hi, title in ((1, 99, "ALL player-gameweeks"),
                              (1, 8, "n=1..8 only - the live early-season regime"),
                              (2, 5, "n=2..5 only - where Konsa sat on 2026-09-16")):
        print(f"== {title}")
        print(f"  {'rule':<34}{'log-loss':>8}{'brier':>9}{'ECE':>8}{'worst':>9}{'n':>8}")
        print("  " + "-" * 76)
        row("logistic only (pre-2026-09-03)", rule_prior, n_lo, n_hi)
        row("current-season rate only", rule_rate, n_lo, n_hi)
        for k in (1.0, 1.5, 2.0, 3.0, 6.0, 14.0):
            row(f"flat blend k={k}" + ("  <- SHIPPED" if k == C.CURRENT_SEASON_BLEND_K else ""),
                rule_flat, n_lo, n_hi, k=k)
        for lam in lams:
            for k in (1.0, 1.5):
                row(f"recency lam={lam} k={k}", rule_recency, n_lo, n_hi, k=k, lam=lam)
        # the decision doc records beta-smoothing being TRIED AND REJECTED (ECE 0.034 at
        # a=0.25, 0.044 at a=0.5 against 0.033 at a=0). Reproduce the rejection.
        for aa in (0.25, 0.5):
            row(f"recency lam=0.7 k=1.0 beta a={aa}", rule_recency, n_lo, n_hi,
                k=1.0, lam=0.7, a=aa)
        print()

    # BY WHAT THE EVIDENCE LOOKS LIKE. Recency weighting can only pay where a trajectory
    # exists, and it carries one specific risk: discounting old gameweeks lowers Neff, which
    # pulls everyone back toward the prior - including a benchwarmer who should stay down.
    # That is the model's most expensive error class (22.6% of top-20 picks once played zero
    # minutes), so it is checked separately rather than hidden inside a total.
    strata = (("no starts yet - the expensive error class",
               lambda s: all(x == 0 for _, x in s)),
              ("started every eligible gameweek", lambda s: all(x == 1 for _, x in s)),
              ("MIXED record - where a trajectory exists", lambda s: len({x for _, x in s}) == 2))
    for title, only in strata:
        print(f"== {title}")
        print(f"  {'rule':<34}{'log-loss':>8}{'brier':>9}{'ECE':>8}{'worst':>9}{'n':>8}")
        print("  " + "-" * 76)
        row(f"flat blend k={C.CURRENT_SEASON_BLEND_K}", rule_flat, only=only,
            k=C.CURRENT_SEASON_BLEND_K)
        row(f"recency lam={C.CURRENT_SEASON_BLEND_LAMBDA} k={C.CURRENT_SEASON_BLEND_K}"
            "  <- SHIPPED", rule_recency, only=only,
            k=C.CURRENT_SEASON_BLEND_K, lam=C.CURRENT_SEASON_BLEND_LAMBDA)
        print()


if __name__ == "__main__":
    main()
