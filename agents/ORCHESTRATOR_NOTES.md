# Orchestrator notes — cross-agent findings

## VERIFIED CORRECTION to my own baseline model (from GBM agent)
`clearances_blocks_interceptions`, `tackles`, `recoveries`, `defensive_contribution` are
**0 for all 563 players** in this pre-season feed (verified independently).

Consequence: my `model/fpl_model.py` Defensive Contribution term is inert — every DEF got the
0.1 low-tier multiplier, every MID the 0.12. So my baseline **systematically under-prices
defenders and defensive midfielders** for the new 2026/27 DC rule. Any agent that hand-coded a
DC bonus off these fields has the same blind spot. DC value must be treated as UNPRICED
(a known unknown), not modelled from this feed.

## Other GBM findings worth carrying into synthesis
- Minutes + starts = ~84% of predictive gain for season totals. FPL is primarily a
  minutes-projection problem. Favour nailed starters over high-rate rotation risks.
- `bps90` + ICT block carry the rate signal (~85% of Model B gain); xA90 ≈ worthless (0.2%),
  xG90 only 2.8% at this sample size. My baseline weights xG/xA heavily -> likely mis-weighted.
- BUT: bps/ICT are provider-derived from the same events that generate points => partly an
  accounting identity. Ablation: removing bps+ICT gives R² = -0.011 (worse than the mean).
  So the GBM's apparent R²=0.749 is an UPPER BOUND on real forecasting skill. Treat its
  point estimates with wide error bars (+/-3.1 pts per player over 6 GWs).
- Players with 0 minutes last season (new signings, promoted clubs) are structurally invisible
  to any last-season-trained model. Real risk in a 2026/27 pre-season.

## Consensus tracker (fill as agents report)
- GBM: Raya(GK), Guéhi, Virgil, B.Fernandes(C), Semenyo, Gibbs-White, Enzo, Thiago, João Pedro
- Baseline: Raya, Gabriel, Guéhi, O'Reilly, Virgil, Thiaw, B.Fernandes(C), Mbeumo, Schade, Sarr, João Pedro
- Overlap so far: **Raya, Guéhi, Virgil, B.Fernandes(C), João Pedro**

## THE CENTRAL DISAGREEMENT: Haaland (in / out)
- **Baseline MC (mine):** no Haaland. Mean 404.5 vs 405.7 w/ Haaland => tie; spreading £15.5m gave a HIGHER tail (612 vs 562).
- **NSGA-II:** Haaland in **0 of 215** Pareto-optimal squads (independently verified). Spreading buys more independent ceiling sources.
- **GBM:** no Haaland (minutes+involvement model favours mid-price nailed starters).
- **GAME THEORY: HAALAND IN, AND CAPTAIN.** Different objective => different answer.
  Reason: at 78% Effective Ownership you capture little of his upside RELATIVELY, but you eat
  the FULL downside of not owning him. Fading him = -1.4 mean pts, +0.80pp P(top10%) which is
  INSIDE MC noise (+/-2.0pp). So the differential is *priced, not free*.
  Its EO-frontier ban test: fading João Pedro is clearly BAD (-2.40pp top10%) => own him.

### Resolution logic (orchestrator)
The disagreement is NOT a contradiction — it is an OBJECTIVE difference:
- Maximise expected POINTS  -> exclude Haaland (3 methods agree)
- Maximise expected RANK / P(top 1%) -> include Haaland (tournament utility)
User goal stated earlier for WC was "mid-table/pride"; for a NEW FPL season the sensible
default is season-long rank, but the user has not stated a league context yet. MUST ASK or
default to a balanced build that hedges: own Haaland only if we can do so without gutting
the mid-price core that all 3 point-methods converge on.

## Cross-method consensus (3 of 4 reported)
STRONG (>=3 methods): B.Fernandes (C-candidate), Enzo, Schade, Mbeumo, Guéhi/O'Reilly (MCI DEF),
  Thiaw, João Pedro, Gibbs-White/Thiago
GK: contested (Raya / Roefs / Dubravka+Leno cheap-pair)
SHAPE: all converge on midfield-heavy, spread across many clubs (max 2/club emergent, not forced)
EO note: game-theory says João Pedro is a MUST-OWN (fading him is -2.40pp top10%)

## CVaR AGENT (5th, late) — CORRECTS MY SYNTHESIS
Key finding that overrides my "max 2 per club" rule:
**Correlation constrains COMPOSITION, not COUNT.**
- 3 DEFENDERS from one club correlate +0.425 to +0.469 pairwise (they share ONE binary event: the
  clean sheet -> they literally succeed/fail together).
- 3 players from one club ACROSS DEF+MID+FWD correlate only +0.183 (share only the weak
  "club is good" factor; their bonus-point competition partly cancels).
=> So taking 3 from a club is FINE if spread across positions; taking 3 defenders is the trap.
My synthesis capped at 2/club uniformly — that was CRUDER than necessary. I left value on the table.

Price- AND mean-matched proof: NEW Thiaw/Botman/Hall (£15.0m, mean 84.9) SD 30.3, CVaR20 45.0
vs N.Williams/Dalot/Van Hecke (£15.0m, mean 84.9) SD 20.2, CVaR20 57.8 => +12.7 floor for FREE.

Also: naive independence OVERSTATES its own floor by ~10pts per club-stack; the naive optimiser
"believes" CVaR20=332.1 but truly delivers 325.4 (paid 6.7 pts for a fiction).

**AUTOSUBS + VICE are worth +29.3 mean / +30.7 floor** vs naive fixed-XI evaluation — most
optimizers (including mine) omit this entirely. Bench quality matters far more than I modelled.

Its honest caveat: K_SEASON=5.0 correlation strength is an ASSUMED prior, not fitted. Direction
robust, magnitude not. Also says CVaR over a static 6GW is over-insuring since weekly transfers
let you repair a bad draw.

## ROUND 2 — THE MOST IMPORTANT FINDING (Bayesian agent, verified by me)
**Raw `bps` scores Spearman rho = 0.939 vs actual total_points — beating the Bayesian
hierarchical MCMC model (0.930) AND my baseline (0.899).** Verified independently.
i.e. ONE EXISTING COLUMN outperforms all five agents' machinery on last-season ranking.

### But it is an ACCOUNTING IDENTITY, not skill. My verification:
BPS is computed from the same match events that generate FPL points (goals, assists, clean
sheets, saves, tackles all feed BPS). Removing volume from both sides (per-90 vs per-90):
  bps/90 vs points/90  rho = 0.762  (down from 0.939)
So most of its apparent edge is shared-volume + definitional overlap.
DECISIVE POINT: bps cannot be PROJECTED onto FUTURE fixtures, cannot express uncertainty,
and cannot price a 0-minute player. Squad selection needs a forward projection; bps is a
backward-looking tally. This is the same trap the GBM agent found with its ablation.

=> LESSON: high in-sample rho on last-season data measures NOTHING about forecasting skill.
Both the GBM ablation (R2 -> -0.011 without bps/ICT) and this bps result say the same thing.
I should treat ALL five agents' point estimates as far weaker than their rho values suggest.

### Bayesian round-2 credible results
- Out-of-sample (2-fold, held-out CLUBS) rho = 0.897, RMSE 18.0 <- the only honest number so far
- Restart spread over 24 restarts: best 305.4 / median 303.3 / worst 299.0, sd 2.07 (2.1%)
  => its squad is a genuine optimum, not luck. Local-optimum concern RESOLVED.
- Availability fix (my Finding 2) changed NOTHING: J.Timber priced at 23.7 EP, Garner 16.8,
  Šeško 14.4, Wharton 12.8 — none made the 15. But J.Timber DID make the kappa=0 mean-only
  squad => genuinely borderline, loses on variance not mean. Finding 2 was right; impact nil.
- **DC SENSITIVITY: THE RECOMMENDATION FLIPS.**
    DC=0 -> 3-4-3, captain B.Fernandes, defenders collapse (Virgil 27.6 -> 21.1)
    DC=1 -> 3-5-2, captain B.Fernandes
    DC=2 -> 4-4-2, captain Semenyo, 4 defenders start
  Since all 4 DC columns are ZERO in the feed, this is the single largest squad risk.
  ** => My synthesis squad's defender-heavy tilt is only justified IF DC=2 holds. **

### CORRELATION DISPUTE (unresolved, needs reconciling)
Bayesian measures same-position club pairs at +0.162 mean (MCI Guéhi~O'Reilly +0.27 worst),
cross-position +0.074. CVaR claimed +0.42/+0.47 same-position vs +0.18 cross.
Difference: Bayesian models ONLY clean-sheet/goals-conceded shocks; CVaR also models a shared
team-ATTACK factor. If CVaR is right, Bayesian underprices its CHE trio.
Direction agrees (same-position worse); magnitude differs ~2.5x. My synthesis used the
cross-position triple, which is safe under BOTH models.

## ROUND 2 — GBM (validation benchmark). THE DECISIVE ROUND. All verified by me.

### 1. MY METRIC IS DEAD. Verified null-baseline table (n=239, same protocol as my 0.899):
    minutes x points_per_game  rho = 0.956   <- TWO FIELDS, ONE MULTIPLY
    bps alone                  rho = 0.939   <- ONE FIELD, ZERO MODELLING
    MY baseline EP             rho = 0.899   <- beaten by both, CIs do not overlap
    minutes alone              rho = 0.853
    FPL's own ep_next          rho = 0.587
=> rho vs total_points measures ACCOUNTING CONSISTENCY, not forecasting skill.
=> RETIRE IT. Any agent reporting rho ~0.9 on this cohort is BELOW the trivial null.
   (This retroactively deflates the Bayesian agent's 0.930 too — it also loses to 0.956.)

### 2. THE DEFENSIBLE SKILL NUMBER
  rho = 0.70 [0.63,0.76], RMSE 0.643 pp90 (sd 0.921), R2 = 0.511
  = club-grouped 5-fold CV, target points_per_90, bps+ICT BANNED as leakage.
  Strictest split (train low-minute -> test high-minute): rho 0.651, R2 0.224.
  Club-grouped ~= random (0.702 vs 0.706) => club identity is NOT a confounder. Reassuring.
  **"Season-to-season skill is NOT measurable from one season."** Correct and important.
  Honest importances (leakage removed): xg90 35.7%, cs90 20.8%, price 19.3%.
  (Note: this REVERSES its round-1 claim that xG was worthless — that claim was an artefact
   of the bug + leakage. xG is actually the top honest feature.)

### 3. IT FOUND AND FIXED A BUG IN ITS OWN ROUND-1 WORK — I VERIFIED THE BUG IS REAL
  bin_matrix used bisect_right while Tree.predict_one tests x <= thr, so a value EQUAL to a
  cut point went right in training, left at inference. With binary position one-hots the
  boosting loop DIVERGED: predictions hit 18.5 pp90 on a target capped at 7.3 (R2 = -4.1).
  I independently confirmed: bisect_right breaks the invariant, bisect_left holds it.
  => Its ENTIRE round-1 report (incl. "xA is worthless", "bps is 54.6% of signal") was
     computed WITH THE BUG. Round-1 conclusions from this agent must be discarded.
  => This is the strongest possible argument for my Finding 1: zero validation ships bugs.

### 4. SQUAD RANKING (3 scorers incl. a MODEL-FREE one using actual last-season pp90)
    1 GBM 294.1 | 2 BAYESIAN 292.2 | 3 NSGA2 285.0 | 4 MY SYNTHESIS 281.1
    5 MY BASELINE 279.0 | 6 GAME-THEORY 269.4      (all six LEGAL)
  Ceiling under same model = 300.9 => even the worst squad is within 10%.
  **Spread 24.7 pts vs +/-11.1 pts 1-sigma on ONE XI** =>
     - GBM vs BAYESIAN (1.9 pts) = PURE NOISE. It explicitly declined to claim victory.
     - Only top-2 vs GAME-THEORY (~25 pts, ~2 sigma) is REAL.
     - Middle three (incl. BOTH my squads) mutually indistinguishable.
  Ranking identical under honest/leaky/model-free scorers => property of the PLAYER SETS.
  My synthesis ranked 4th of 6. My baseline 5th despite the highest rho — the whole lesson.

### 5. DC=+2 FLIPS FORMATION TO 1-5-4-1 AND TURNS OVER 8/15 (2nd agent to find this)
    DC=0 -> 1-3-5-2 (3 DEF, £30.0m)  XI EP 300.9
    DC=1 -> 1-4-5-1 (4 DEF)          XI EP 313.4
    DC=2 -> 1-5-4-1 (5 DEF, £32.5m)  XI EP 332.2
  Adds +6.6 EP to a high-volume CB over 6 GWs (Senesi +6.6, Tarkowski +6.1, Virgil +5.3)
  but only +0.2 to a striker => large POSITION-ASYMMETRIC revaluation.
  Both Bayesian and GBM independently conclude DC=2 favours a defender-heavy build.
  MY SYNTHESIS (3 DEF in XI) is the DC=0 shape. If DC=2 is right, I am mis-shaped.

### 6. Availability (my Finding 2): fix is CORRECT and material, but changes NO squad.
  J.Timber 0.0 -> 19.7 EP, Garner 0.0 -> 16.3, Saliba -> 19.5. None make the 15:
  their high TOTALS came from high MINUTES; on a per-90 basis they are mid-table
  (Timber #43/134 DEF). Timber £6.5/19.7 is dominated by Senesi £6.0/32.0.
  => Watchlist for GW2-4 transfers, not GW1 picks. Third agent to reach a null result here.

### 7. Restart spread: 20 seeds ALL converged to 310.63 (sd 0.00).
  => The 15-player optimisation is EASY. All uncertainty is in the EP field, not the search.
  => The other agents' sophisticated SEARCH machinery was largely wasted effort.
