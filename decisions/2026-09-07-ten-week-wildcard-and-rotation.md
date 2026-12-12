# 2026-09-07 — 10-week wildcard plan, and the fixture-swing defect it exposed

Requested: an optimal wildcard squad for GW4-13 factoring in games against Coventry/Ipswich and
against the big 5, plus DEF/MID rotation alternatives. Reviewed 11 times.

## Headline
Squad: **£99.9m, 493.2 pts over 10 gameweeks = 49.32/gw**, legal, no flags, 13 transfers.
**Recommendation: do NOT play the wildcard for it.** The edge is ~0.5 pts/gw and contingent on an
unproven adjustment — about +5 points total for the whole chip.

## The real finding: the model's fixture swing is near-zero for starters
Measured on starters only (60+ min), spread between an easy and a hard fixture:

| pos | model EP spread | ACTUAL spread | model captures |
|---|---|---|---|
| DEF | **−0.16** (wrong sign) | +1.20 | **−14%** |
| MID | +0.04 | +0.77 | 5% |
| FWD | −0.02 | +0.53 | −4% |

Cause: `FIXTURE_DAMPING = 0.40` compresses the multipliers, and `DC_FIXTURE_SENSITIVITY = 0.15`
*raises* defensive-contribution probability against strong attacks — the two largely cancel the
clean-sheet effect. Damping was measured to improve prec@20, so this is a genuine tension, not a
straight bug: **the model is deliberately fixture-flat, and rotation strategy lives entirely off
fixture swing.** Any rotation analysis run on the model's own EP will conclude rotation is
worthless. Mine did, in pass 3, until I fixed it.

## Empirical undamped adjustment
`data/empirical_fixture_adj.json` — actual points per START by (position, opponent) minus the
positional mean, pooled over two seasons, 46 cells. Cross-season stability DEF r=+0.312,
MID r=+0.637. Hardest opponents are exactly the big 5 (DEF: Liverpool −0.96, Man City −0.96,
Arsenal −0.91; MID: Arsenal −1.11). Promoted sides get the mean of the five easiest measured
opponents (DEF +1.04, MID +0.80) since they have no PL history.

Also solved: `opponent_team` in the history files is a bare numeric ID with no name map. The
alphabetical guess verified 100% on 24-25 but only 50% on 25-26 (promotion shifts the alphabet).
Solved deterministically — *a team's own ID is the one that never appears among its opponents* —
750/750 consistent in both seasons. Cached to `data/history/team_ids.json`.

## Rotation pairs
At **matched cost** (a pair burns two squad slots, so the fair comparison is one good starter plus
a cheap filler) and with the fixture signal restored, pairs win by +2.5 to +4.6 over ten weeks.
On the model's damped EP they were break-even. The optimiser built two clean pairs:
Van Hecke (TOT) ↔ White (ARS), and it splits DEF/MID weeks by fixture as intended.

## Honest limits — the part that decides the recommendation
| test | result |
|---|---|
| gain over a standard horizon-3 build, **adjusted** objective | +5.5 / 10wk (+0.55/gw) |
| same squad scored on **RAW model EP** | **−0.5 / 10wk (−0.05/gw)** |
| rotation XI selection, **out-of-sample** backtest (fit 24-25 → test 25-26) | **+0.45 pts/gw, 95% CI [−0.65, +1.54]**, 11 weeks better / 9 worse, **not significant** |
| horizon 10 vs 3 in the squad backtest | +0.63, CI [−3.33, +4.60], unresolvable |

The entire advantage exists only under my own adjustment. The out-of-sample point estimate
(+0.45) matches the predicted +0.55 closely, which is encouraging, but one season cannot make it
significant. Note this XI-selection test is far more sensitive than the transfer-level squad
backtest (CI half-width 1.1 vs 3.3) because XI changes are much less path-dependent.

## Search failures found and fixed (worth remembering)
- Local search on 15 slots gets badly stuck. Forcing Haaland in gained **+4.7** — the search, not
  the player, was the problem.
- A shortlist of "top 300 by EP" excludes cheap enablers, so £5.0m sat on a keeper who started
  1 of 10 weeks. Shortlists must include the cheapest N per position.
- **A plain greedy build on 10-week total EP (493.1) beat my rotation-aware optimiser (490.4).**
  Fixed by seeding local search from the best known squad rather than a greedy guess → 493.2.
  Lesson: always score the simple baseline on the same objective; if it wins, the optimiser is
  broken, not clever.

## Deliverables
`season/gw04/wildcard-10week.html` (squad, week-by-week bench plan, all 11 passes),
`season/gw04/wc10_squad.json`, `data/per_gw_ep_4_13.json`,
`data/empirical_fixture_adj.json`, `data/history/team_ids.json`.

## Not done
The empirical fixture adjustment is **not wired into the shipped projection**. It should not be
until the tension in pass 4 is resolved: un-damping fixtures would likely cost prec@20, which is
what `FIXTURE_DAMPING = 0.40` was tuned to protect. Resolving that properly means re-tuning
damping and `DC_FIXTURE_SENSITIVITY` jointly against both prec@20 and a rotation-aware objective.
That is a real piece of work and is the highest-value open item in the model.

---

## ADDENDUM 2026-09-07 — CORRECTION: I compared against the wrong baseline

The user asked for the 10-week expected payout of **their actual squad** versus the wildcard
squad. That changes the recommendation, and my earlier "don't wildcard, it's only worth ~5
points" was **answering a different question**.

### What I had measured vs what matters
Earlier I compared the fixture-aware wildcard squad against **another optimised 15** (a standard
horizon-3 build) and found +0.55/gw, contingent on my own adjustment. That answers "is my
optimiser better than a plain optimiser" — not "should this user play the chip".

Against the user's **real** squad, over GW4-13, net of autosub cost:

| scenario | your squad | wildcard squad | gap |
|---|---|---|---|
| frozen, no transfers | 438.7 | 489.1 | +50.4 (+5.04/gw) |
| **1 free transfer/week (what you get either way)** | **471.3** | **493.7** | **+22.3 (+2.23/gw)** |
| same, on RAW model EP (no fixture adjustment) | 460.1 | 482.7 | **+22.6 (+2.26/gw)** |

**The gap is +22.3 points and it is ROBUST** — it survives removing the fixture adjustment
entirely, unlike the +0.55/gw claim it replaces.

### Why the two answers differ
The user's squad is materially weaker than an optimised 15, in ways free transfers only fix
slowly: Dubravka is dead weight (£4.0m, P(start) 0.030), Senesi reads 0.514, and Schade + Thiago
are both Brentford, who face **4 big-5 sides** in the window. Free transfers are worth **+32.7**
to that squad on their own; the wildcard adds a further +22.3 on top by applying all the changes
at once instead of one a week.

The simulated free-transfer path converges toward the wildcard squad anyway — by GW13 it has
bought Van Hecke, Raya, Mbeumo, White, João Pedro and Gibbs-White. **So the wildcard's real value
is buying time: the good squad now rather than in ten weeks.** That is precisely what the chip is
for, and it is the argument I failed to make.

### Standing lesson
**Always state the baseline.** "Worth ~5 points" and "worth ~22 points" were both true statements
about different comparisons, and only one of them was the user's decision. When quoting the value
of a change, name what it is being compared against, and prefer the user's actual position over
an idealised one.
