# 2026-08-25 — Acting on the GW1 post-mortem: 1 fix of 4 survived

GW1 came in at 32 against a 50 average. The post-mortem proposed four fixes. I implemented and
measured all four. **One shipped. Three were rejected by the data**, including two I had argued
for persuasively in the post-mortem itself.

## SHIPPED — fix #1: price the no-history players

**The defect was real and large.** 94 available players projected at exactly 0.00 EP, so the
optimiser could never pick any of them. Not fringe names — Tzolis at 25.7% ownership, van Ewijk
13.4%, Hughes 11.4%. In GW1 they returned Mendy 15, Tzolakis 10, Emersonn 9, all from a 0.00
projection.

Measured across 2025-26: the 362 players with no prior-season history averaged **2.85 actual
points against a 0.24 projection**, while established players averaged 3.12. Newcomers score
nearly as well as established players and the model rated them at zero.

**Two questions, and price only answers one of them:**

| question | does price help? | evidence |
|---|---|---|
| how many points per start? | **no** | fitted `a + b*price` per position: out-of-sample MAE 0.779, vs 0.767 for a flat positional mean. Both crush the current zero (3.480). |
| will he start? | **yes, strongly** | newcomer start rate rises monotonically with price: £4.0-4.6m 0.129 → £4.6-5.5m 0.314 → £5.5-7.0m 0.452 → £7.0m+ 0.544 |

So the prior uses the **positional mean** for points-per-start (simpler and marginally better
than the price fit) and **price** for P(start) — a club does not pay up for a player it intends
to bench.

**Result:** 94 invisible players → **0**. 168 players now get a real, deliberately conservative
projection. Validated against actual GW1: MAE on those players improves **0.751 → 0.743**.

Small, but honest about what it can do — the prior cannot know Mendy would score 15. What it
does is stop the optimiser being structurally blind to a fifth of the pool.

## REJECTED — fix #2: add an upside term to squad selection

The post-mortem's most persuasive argument: every GW1 haul came from a goal or assist plus
bonus, never from DC, so EP maximises floor while the field wins on ceiling. I had also
measured a **+29% gain** from tilting captaincy toward forwards, so extending it to selection
seemed obvious.

| upside weight | prec@20 | MAE | H1 | H2 |
|---|---|---|---|---|
| 0.00 (baseline) | **4.261** | 0.957 | 4.263 | 4.258 |
| 0.15 | 4.228 | 0.964 | 4.258 | 4.197 |
| 0.30 | 4.182 | 0.972 | 4.274 | 4.089 |
| 0.50 | 4.207 | 0.982 | 4.300 | 4.113 |

Worse at every weight. I then tested it on the metric the post-mortem actually cared about —
**haul frequency** rather than mean points — in case prec@20 was structurally biased toward
floor:

| variant | mean pts | hauls (10+) | hauls (15+) | blanks (0-1) |
|---|---|---|---|---|
| baseline | 4.239 | 84 | 19 | 183 |
| upside 0.30 | 4.186 | 86 | 20 | 185 |
| upside 0.50 | 4.204 | 85 | 20 | 173 |

Essentially neutral — 84 to 86 hauls out of 760 picks. **The reasoning was good and the data
does not support it.** The captaincy tilt works because captaincy multiplies ONE player, where
variance is what you want; a 15-man squad already averages out, so buying ceiling there just
costs floor for nothing.

## REJECTED — fix #3: recalibrate pDC above 0.60

The post-mortem found the model saying ~80% and delivering 45% in the top pDC band. **That band
was n=11.** Recalibrating a parameter on 11 observations is precisely the overfitting this
project has spent 50 rounds avoiding.

Worth recording a mistake I made while checking this: my first full-season calibration script
produced *nothing above pDC 0.3*, which contradicted production (max 0.843). The script was
wrong — it applied shrinkage toward zero rather than reproducing the production path. Production
is fine; my check was broken. Fixed, and the conclusion is simply that GW1 alone cannot settle
this. Revisit after ~6 gameweeks.

## REJECTED — fix #4: reduce the DC weighting

Post-mortem hypothesis: DC is a flat +2 with no tail, so a DC-heavy model buys floor in a
ceiling game. GW1 supported it — high-pDC players scored 3.57 against low-pDC 4.00.

| DC weight | prec@20 | H1 | H2 |
|---|---|---|---|
| 0.00 (no DC at all) | 4.104 | 4.089 | 4.118 |
| 0.50 | 4.162 | 4.108 | 4.216 |
| 0.75 | 4.204 | 4.195 | 4.213 |
| **1.00 (current)** | **4.261** | 4.263 | 4.258 |
| 1.25 | 4.186 | 4.250 | 4.121 |

The current weight is already the optimum, and removing DC is clearly worse. The GW1 signal was
one week of noise in a 14-player sample.

## The meta-lesson

Three of these four fixes came from a narrative that fit GW1 well: *the model buys floor, the
field wins on ceiling, so add upside and cut DC*. It was coherent, it explained the 18-point
gap, and it was **wrong on the evidence**. The only fix that survived was the one that did not
depend on interpreting a result — a whole-pool blind spot that would have been a defect
regardless of what happened in GW1.

A single gameweek is 1/38th of a season and prec@20 of 3.45 (GW1) against 4.26 (backtest) is
well inside normal variance. The right response to one bad week is to look for **structural**
defects, not to re-tune parameters.

## Not changed, deliberately

- The **availability model**, which delivered in GW1 (1 of 20 top picks failed to play, against
  a ~9% backtest expectation). It is the strongest component and was left alone.
- **Haaland as captain** was not an error: he returned 2 and the average £15.5m forward returned
  2.00. Variance.

Gate after all changes: prec@20 **4.261**, MAE 0.957, calibration 1.090, all 63 unit assertions
and all six baseline comparisons passing.
