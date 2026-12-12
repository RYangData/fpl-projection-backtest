# ORCHESTRATOR CRITIQUE — required fixes & backtest (round 2)

I audited all five scripts and the underlying EP model. Findings below are VERIFIED by me,
not opinions. Address the ones assigned to you.

## FINDING 1 (applies to 4 of 5) — NOBODY VALIDATED THEIR PROJECTIONS
Grep for backtest/holdout/validation across the 5 scripts: only `gbm_ml.py` has any (7 hits).
`bayesian_mcmc.py`, `nsga2_genetic.py`, `cvar_stochastic.py` have **ZERO**.
=> You built sophisticated machinery (MCMC / Pareto fronts / correlated CVaR) on top of an
   **unvalidated point-estimate EP**. Garbage in, elegant garbage out.
**REQUIRED: a backtest.** You have exactly one season of realised data. Use it:
  - Hold out `total_points` as truth. Build your valuation using ONLY inputs that are not
    the target (per-90 rates, minutes, xG, ICT...). Predict, then measure Spearman rho + RMSE
    against actual `total_points` for players with >=900 mins.
  - Report the number honestly. My own baseline scores **Spearman 0.899** on available players
    (n=239, in-sample => upper bound). If your method can't beat ~0.90 in-sample it is not
    adding value over a simple formula, and you must say so.
  - BONUS (strongest test): split the season by using `form`/recent vs season-total, or predict
    points-per-90 for high-minute players from low-minute players' profile. Any genuine
    out-of-sample split beats none.

## FINDING 2 (applies to ALL) — AVAILABILITY IS MODELLED TOO CRUDELY
Verified status counts: a=515, i=24, d=18, s=3, u=3.
- **`chance_of_playing_next_round` is being IGNORED by most of you.** Wharton (112 pts) and
  Šeško (111 pts) are status='d' with **chance=75** — i.e. LIKELY to play. Several of you zeroed
  or heavily penalised them. That is too harsh and loses real value.
- **Injury return dates are in the `news` field and you all ignored them.** GW1 deadline is
  **21 Aug 2026**. `J.Timber` (149 pts) news = "Groin injury - Expected back **21 Aug**";
  `Garner` (159 pts) = "Expected back **22 Aug**". These are top-tier assets who may be
  available at or within a GW of the deadline, and every one of you excluded them permanently.
**REQUIRED:** parse `chance_of_playing_next_round` (use it as a multiplier, don't zero) and
parse the return date out of `news` vs the 21 Aug deadline. Re-check whether any of these
players now belong in your squad.

## FINDING 3 — DEFENSIVE CONTRIBUTION IS UNPRICED (you all flagged it; now do something)
`clearances_blocks_interceptions`, `tackles`, `recoveries`, `defensive_contribution` are 0 for
all 563 players — CONFIRMED. The new rule is +2/match (up to +12 over 6 GWs for a CB).
**REQUIRED:** stop treating it as a flat positional prior. Proxy it with a defensible signal
(e.g. position + club defensive volume + minutes + last-season CS rate + role) and run a
SENSITIVITY analysis: how does your squad change if DC is worth 0 / +1 / +2 per match? If your
recommendation flips, say so — that is decision-relevant.

## FINDING 4 (specific) — SEARCH IS NOT PROVABLY OPTIMAL
`cvar_stochastic.py` admitted its own SA converged to 329.4 while another arm found 332.5.
`bayesian_mcmc.py` admitted it was stuck in a local optimum until restarts were added.
**REQUIRED:** run your search from >=20 random restarts + report the spread of final objective
values. If the spread is wide, your single reported squad is luck, not optimisation.

## FINDING 5 (specific to cvar) — YOUR HEADLINE PARAMETER IS UNFITTED
K_SEASON=5.0 drives the entire "+10 pts per stack" conclusion and is admittedly a guess.
**REQUIRED:** sweep K over a plausible range (e.g. 2/5/10/20) and report at which K the
cross-position-vs-same-position conclusion breaks down, if ever.

## DELIVERABLE (all)
1. Your BACKTEST number (Spearman rho + RMSE vs actual total_points) — the headline.
2. Your REVISED squad after fixing availability (Finding 2) + DC proxy (Finding 3).
3. A diff vs your previous squad: which players changed and WHY.
4. Restart-spread / sensitivity numbers as applicable.
5. Re-run the full CONSTRAINT SELF-CHECK on the revised squad (PASS/FAIL each).
Be concise this round — numbers and the diff, not prose. If a fix does NOT change your squad,
say so explicitly; that is a valid and useful result.
