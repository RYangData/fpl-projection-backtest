# Model notes

Detail behind the [README](../README.md): what the engine computes, where it deliberately
departs from the workbook it re-implements, its known biases, and three claims that were
corrected after measurement. Dated evidence for each item is in [`decisions/`](../decisions/);
the distilled rules are in [`LEARNINGS.md`](../LEARNINGS.md).

## The model

**Per-category probabilities, then points.** Not a single regression.

- **Clean sheets** — Poisson at k=0: `P(CS) = e^-lambda`; two-or-more-conceded via the tail
  `1 - e^-lambda(1+lambda)`, with `lambda` = team xGC/90 scaled to minutes-per-start.
- **Defensive Contribution** (introduced 2025/26, continues in 26/27) — threshold 10 (DEF) / 12
  (MID, FWD), on real per-90 defensive actions. Reproduces the original to 15 significant
  figures. NOT an edge on novelty grounds — see the correction note below.
- **Understat repair** — `corrected = r * (0.8182 + 0.0909r)`, a quadratic that compresses
  the tails because Understat overstates weak attacks and understates strong defences.
- **Cross-season rolling window** — one continuous 76-gameweek axis over two seasons, so a
  "last 6 gameweeks" window in August uses real data instead of resetting to empty.
- **Fixture multipliers** — opponent stat vs league average; the opponent-*attack* term is
  reflected as `1 + (1 - ratio)`. Plus +/-5% home/away.
- **`if_start` vs `true_total`** — points assuming he starts, then multiplied by P(start)
  with a substitute-appearance term.
- **In-season form ramp** *(our addition)* — the original hardcodes short-form weight to
  **zero**, permanently ignoring current-season form. Given the weak prior, we ramp it
  0.0 (GW1) -> 0.7 (GW8+). See `core.sf_weight_for_gameweek`.

## Where we deliberately differ from the original

Verified defects in the source workbook that we did **not** reproduce:
- the team nudge is silently dropped from its bonus term (mis-parenthesised)
- home/away is applied **twice** to substitute appearances
- red cards are disabled (`B34 = B35 = 0`)
- a botched fill-right in the `%1` column that would break once in-season

We also **gate the bench-appearance route on P(start)** — without it, unavailable players
accrue phantom points (this produced identical EPs for every player until fixed).

## Known biases — read before trusting a number

1. **We are well short of FPL's own projection.** On the 11 gameweeks where `xP` is
   populated it scores 6.977 prec@20; this engine scores 4.768. FPL has team news and lineup
   intelligence the model does not.
2. **The edge over `minutes x ppg` rests on one season.** The gameweek-clustered bootstrap
   CI is [+0.130, +0.779], so it is significant within 2025-26, but there is no second test
   season yet.
3. **Bonus is linear in BPS**, but bonus is really a top-3 *rank* within a match. The
   per-position coefficients are fitted, but on pre-rebalance data — FPL changed BPS for
   26/27, so re-fit after ~5 gameweeks.
4. **The clean-sheet model is over-confident.** It spreads P(CS) 0.11-0.65 where realised
   rates span only 0.21-0.35. Shrinking it fixes calibration but *costs* ranking accuracy,
   so it is deliberately not applied. Genuinely unresolved — see the decision doc.
5. **Newcomers are unpriceable here.** Players with no PL history project ~0 by
   construction; check them by hand rather than trusting the zero.
6. **DC data starts in 2025-26.** `defensive_contribution` is absent from every 2024-25
   row, so DC dispersion and rates rest on a single season.
7. **Double gameweeks are lossy in `history.py`** — it keys on (player, GW) and overwrites,
   discarding the second fixture. The backtest harness handles them correctly.
8. **Season-boundary artefacts are invisible to the backtest.** The walk-forward gate replays
   mid-season gameweeks, so a bug that only fires when a window reaches the end of a season
   cannot be caught by it. One such bug (end-of-season rotation suppressing P(start) for
   rotating clubs — Arsenal lost ~0.33 on Saliba, Rice and Raya) was found only by a user
   asking why a strong team had no players in the squad. See `ROTATION_DEAD_ZONE_GWS`.

## Corrections made 2026-08-21
Three claims previously in this README were **wrong** and have been removed. Recorded here
because each would have led to bad work:

1. **"Goals/assists use `rate x points` where they should use `P(>=1)`."** FPL pays *per
   goal*, so `E[goals] x points_per_goal` is correct in expectation. Implementing the
   "fix" would have made the model worse.
2. **"Defensive Contribution is new for 26/27, so it is under-priced."** The rule was
   introduced for **2025/26** and merely continues in 26/27. Our own data proves it — DC is
   recorded throughout the 2025-26 season. The field has had a full season to price it, so
   there is no novelty edge. The DC engine is still worth having, just not for that reason.
3. **DC dispersion was fitted from pooled variance** (var/mean 1.9-2.1). That conflates
   between-player ability with within-player match noise; only the latter belongs in a
   single player's predictive distribution (within-player is 1.2-1.35). Per-player
   out-of-sample calibration then showed **DEF is better served by the Poisson** and only
   MID/FWD need the negative binomial. Both the original fit and the peer critique that
   flagged it ("don't touch it at all") were partly wrong.

**Standing lesson:** a component that is better in isolation is not necessarily better in
the system. The bonus threshold-curve predicts bonus 24% more accurately than the linear
model, yet blending it in made squad-relevant accuracy significantly *worse* at every
weight tested. Only the end-to-end measurement decides. See the decision doc.
