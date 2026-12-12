# 2026-08-20 — Validation findings: the engine does not beat a trivial baseline

## What was tested
The test that had never been run: a genuine **season-to-season holdout**. Build every
predictor using ONLY 2024-25 data, then score it against what actually happened in
2025-26. Players with >=900 mins in 24-25 and >=450 in 25-26 (n=203).

Previous "validation" attempts were all *within-season* (predicting a season's points from
that same season's stats), which is near-tautological — minutes alone scores ~0.85 that way.

## Result

| Predictor (built only from 24-25) | Spearman rho vs 25-26 points |
|---|---|
| `bps` last season | **0.439** |
| `minutes x ppg` (NULL BASELINE) | **0.427** |
| `total_points` last season | 0.406 |
| **bw_model engine** | **0.399** |
| minutes only | 0.385 |

Bootstrap of the difference (ours - null), 2000 resamples:
**-0.027, 95% CI [-0.088, +0.033]** -> **statistically indistinguishable from the null.**

## Interpretation — two things are true at once

1. **The machinery buys nothing measurable.** Poisson clean sheets, the DC tail, the
   Understat repair, cross-season rolling windows: none of it beats multiplying two API
   fields together, for season-ahead prediction.

2. **But the ceiling is low.** The BEST available predictor manages rho=0.44, ~19% of
   variance. Season-to-season FPL prediction is intrinsically weak. That is a property of
   football (transfers, aging, tactical change, regression to the mean), not a defect we
   can engineer away.

So the model is not broken. It is operating in a domain where last-season data has limited
power. What *was* wrong is that we never checked, and sophistication was implicitly
presented as accuracy.

## What follows (ranked by expected value)

1. **Weight in-season form far more aggressively.** `LF_SF["goals_assists"] = (1.0, 0.0)`
   means short-form weight is literally ZERO. Defensible at GW1, indefensible by GW10.
   Given how weak the last-season signal is, current-season data should dominate quickly.
   -> implemented as `sf_weight_for_gameweek()`, ramping 0.0 (GW1) to ~0.7 (GW8+).

2. **Fix the two known biases.**
   - Bonus: flat coefficient fitted on the OLD BPS weightings (FPL rebalanced for 26/27).
     Needs a per-position re-fit once ~5 gameweeks exist.
   - Goals/assists modelled as `rate x points` rather than `P(>=1)`, which over-counts
     high-xG forwards. Shared with the original workbook. The more important of the two.

3. **Stop optimising the optimiser.** 20 restarts converged identically (sd 0.00). Squad
   selection is easy; all uncertainty is in the projections. Further search work is waste.

4. **Predict MINUTES, not points.** Minutes explained ~84% of predictive power in earlier
   work. `p_start` is currently a crude `(starts/38) * p60` band. Treat minutes as a
   first-class prediction problem with its own validation.

5. **Make validation permanent.** The null-baseline table is now `tests/test_baseline.py`
   and must be re-run on any model change. A change that does not beat `minutes x ppg`
   out-of-sample does not ship.

## What genuinely works and should be kept
- **The DC engine** — reproduces the original to 15 significant figures, and
  `defensive_contribution` is live current data, not a stale prior. Most likely source of
  real edge because the rule is new and under-priced by the field.
  <!-- SUPERSEDED 2026-08-21: this is WRONG. The DC rule was introduced for 2025/26, not
       26/27 - our own data records DC throughout 2025-26. The field has had a full season
       to price it. See decisions/2026-08-21-model-review-and-iterations.md. -->

- **Cross-season data** — 76 continuous gameweeks, 479 players spanning both seasons.
- **The five skills** (injury / starters / transfers / price / lineups) — they inject
  information the API and the model cannot derive. This is where the actual edge lives.
- **The ledger** — the mechanism that makes all of the above measurable going forward.

## One-line summary
A well-engineered replica of a model whose core signal does not beat a two-field baseline
out-of-sample. The highest-value work is not more modelling: it is weighting in-season form
properly, predicting minutes better, and the skills that add information the API cannot give.
