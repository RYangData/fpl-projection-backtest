# 2026-09-06 — Traditional-top-5 opponent penalty for DEF/MID

Requested by the user: assume defenders and midfielders score badly against Chelsea, Arsenal,
Man Utd, Man City and Liverpool, apply it to transfer decisions, and backtest it.

**Verdict: the effect is real and statistically significant. Correcting for it is worth nothing.
Shipped ON as requested, with out-of-sample coefficients, and documented as evidence-neutral.**

## The effect is real
Raw points per START (60+ min), pooled 2024-25 + 2025-26:

| pos | vs big-5 | vs others | diff |
|---|---|---|---|
| GK | 2.91 | 3.52 | −0.61 ± 0.29 |
| DEF | 2.63 | 3.54 | **−0.91 ± 0.17** |
| MID | 3.29 | 3.96 | −0.67 ± 0.16 |
| FWD | 3.72 | 4.57 | −0.84 ± 0.39 |

But the model already adjusts for opponent strength via measured xG/xGC. The question is what
is left over. **Residual after the model's own projection** (walk-forward, 29,757 rows, 25-26):

| pos | residual gap | significant |
|---|---|---|
| GK | −0.255 ± 0.100 | yes |
| DEF | **−0.433 ± 0.087** | yes |
| MID | −0.178 ± 0.068 | yes |
| FWD | −0.178 ± 0.155 | **no** |

The user's instinct was right about *which* positions — DEF and MID (plus GK, unmentioned) show
a genuine uncorrected effect; forwards do not.

## Correcting for it does not help
| metric | result |
|---|---|
| prec@20, in-sample | +0.057, CI [−0.025, +0.146] — not significant |
| prec@20, **out-of-sample** (24-25 coefs → 25-26) | **−0.009**, CI [−0.092, +0.074] |
| MAE | 0.957 → 0.955 (marginal, consistent) |
| **squad backtest, in-sample coefs** | **−0.53 pts/gw — worse** |
| **squad backtest, out-of-sample coefs** | **+0.03 pts/gw**, CI [−3.26, +3.31] |

**Why a real effect is not exploitable:** the adjustment is near-constant within a fixture —
every defender facing Arsenal gets the same penalty — so it shifts absolute EP but barely
changes the *ranking*, and every FPL decision is a ranking decision. Whatever part is
ranking-relevant, `fixture_mult_*` already captures.

## Design decisions
- **Mean-zero**: penalty `gap·(1−share)` on a big-5 fixture, bonus `−gap·share` elsewhere,
  share = 5/19. An uncentred penalty would drag the global level down, and the model already
  under-projects at the top (see `CURRENT_SEASON_BLEND_K`).
- **2024-25 coefficients, not 2025-26.** The 25-26 fit was made on the same season the gate
  tests and costs 0.53 pts/gw in the squad backtest — a textbook overfit. Season-to-season
  instability is the warning sign: DEF −0.276 vs −0.433, and FWD flips from significant −0.261
  to insignificant +0.000.
- Scaled by `p_start`: the penalty only applies when he actually plays.
- `USE_BIG5_PENALTY` ablates it; nothing depends on it being on.

## Two bugs found on the way
**Opponent IDs were unmapped.** `opponent_team` in the history files is a numeric ID with no
name map. The alphabetical guess verified 100% on 24-25 but only 50% on 25-26 (promotion shifts
the alphabet). Solved deterministically instead — *a team's own ID is the one that never appears
among its opponents* — which verified 750/750 consistent in both seasons. Map cached to
`data/history/team_ids.json`.

**I broke the squad backtest on 2026-09-04 and did not notice.** The `mover_penalty` change did
`int(p["id"])`, but the live pool carries numeric element ids while the squad-backtest pool uses
the player's *name* as its id — so `squad_backtest` died with
`invalid literal for int(): 'Ryan Christie'`. It went undetected because I never re-ran the
squad backtest after adding the mover rule. Now keyed type-agnostically, with both pool shapes
proven. **The lesson is process, not code: the squad backtest is the repo's stated primary
metric and it is not in any test file, so nothing runs it automatically.**

Also added a join guard: `BIG5_TEAMS` uses full club names while `project.py` works in short
codes. That is the fourth instance of this repo's name-vocabulary trap, so it raises rather than
silently matching nothing.

## Effect on the live GW4 recommendation
Top transfer is unchanged — **Semenyo → Mbeumo**, +0.71 EP/gw over GW4-6 (+1.15 for GW4). The
penalty slightly reshuffles the tail and correctly notes Semenyo faces 2 big-5 sides in GW4-6
against Mbeumo's 1.

## Verification
Core suite (15 new assertions on the penalty mechanics), 37 market checks, availability audit
clean, validation gate passes at prec@20 4.261 with top-decile 1.069.

---

## ADDENDUM — the user asked whether the backtest has a transfer mechanism. It does, and
## checking it forces a correction to my conclusion above.

### The mechanism is real and was genuinely exercised
`squad_backtest.best_single_swap` scans every held player against every pool candidate, with
budget and 3-per-club checks, and takes the swap that most improves best-XI EP. Instrumented
the big-5 comparison to confirm the rule was not a no-op:

- transfers made: **35 of 38 gameweeks** in both arms
- **24 of 35 transfer decisions CHANGED** when the penalty was on
- and the score was still 46.82 → 46.84 pts/gw

So the null is not an artefact of an inert transfer mechanism. The penalty substantially rewires
which transfers get made and lands in the same place — it is reshuffling between near-equivalent
players.

### The mechanism's own value, as a sanity check
| transfers/gw | pts/gw | vs zero |
|---|---|---|
| 0 | 37.97 | — |
| 1 | 46.82 | **+8.84** CI [+3.28, +14.40] |
| 2 | 49.50 | +11.53 |
| 3 | 49.76 | +11.79 (saturating) |

One transfer a week is worth ~8.8 pts/gw. The mechanism is far from inert.

### CORRECTION: I over-claimed "worth nothing"
The squad backtest's resolution is poor:

- sd of the per-gameweek paired difference: **10.32 pts**
- standard error: 1.67 pts/gw, 95% CI half-width 3.28
- **minimum detectable effect (80% power): ~4.7 pts/gw**

So its +0.03 result means *"no effect larger than ~4.7 pts/gw"*, **not** "exactly zero". A
genuine +0.5 pts/gw gain would be invisible to it. The variance is that large because one
different transfer cascades through every later week and a single player swing is worth 15-20
points (observed per-gameweek diffs ranged −32 to +24).

**The conclusion that the penalty does not help therefore rests on prec@20, not on the squad
backtest.** prec@20 has n = 29,757 player-gameweeks, can resolve small differences, and showed
−0.009 out-of-sample. The squad backtest is the more *relevant* metric but the blunter one; the
two should be quoted with that asymmetry made explicit, which I failed to do first time.

### New module: `model/transfers.py`
The live transfer advice had been hand-rolled three weeks running, and the first two versions
ranked by the delta in the player's OWN EP — wrong, and it overstated bench moves by ~3x
(Senesi → Van Hecke: +1.58 player EP against +0.54 XI EP). `best_single_swap` in the backtest
had always done it correctly, so the live path had silently drifted from the backtested one.
Now a single module ranks by XI-EP delta, prices a −4 hit against the horizon, applies the
mover rule, and flags "selling a bench player" / "incoming would be benched" / "inside model
noise".

Documented non-features: no price changes, no transfer banking, no chip interactions, no
lookahead beyond the horizon.
