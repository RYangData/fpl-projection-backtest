# Learnings — read this before changing the model

Every item here cost real accuracy or real points before it was found by measurement.
Individual fixes are in `decisions/`; this is the distilled set of rules.

---

## 1. Know which metric you are quoting, and its resolution

| metric | what it answers | n | can it resolve small effects? |
|---|---|---|---|
| `prec@20` (`tests/test_gate.py`) | does the ranking improve | 29,757 player-gameweeks | **yes** |
| squad backtest (`tests/test_squad.py`) | would it have won points | 38 gameweeks | **no** — MDE ~4.7 pts/gw |
| MAE | point-estimate error | 29,757 | dominated by the ~60% of rows that score 0 |

The squad backtest is the most **relevant** metric and the **bluntest**. Paired per-gameweek
differences have sd ~10.3 pts. A "+0.03 pts/gw" result means *"no effect above ~4.7 pts/gw"*,
**not** "zero". One changed transfer cascades through every later week; observed per-gameweek
differences ranged −32 to +24.

**Rule:** quote both, and state the asymmetry. Never present a squad-backtest null as proof a
small change is worthless.

## 2. There are TWO code paths and they disagree

`bw_model/project.py` (live) and `backtest/engine.py` (backtest) are separate implementations.
**Most bugs found this season hid in that gap.** The backtest never reads `bootstrap.json`, so
nothing about injuries, transfers, or availability can ever be caught by it. The gate can pass
while the live path is badly wrong.

Live *advice* drifted too: transfers were ranked by the player's own EP delta while
`best_single_swap` had always correctly used XI-EP delta — a ~3× overstatement on bench moves.

**Rule:** when a change touches one path only, say so and state which evidence actually covers
it. `bw_model/availability.audit()` is the only automated check that sees the live path.

## 3. A transfer is worth the change to your STARTING XI

Not the change in the player's own EP.

```
Senesi -> Van Hecke     player EP +1.58/gw      XI EP +0.54/gw
```

Senesi was on the bench, so two thirds of that "gain" was never going to be scored. Use
`model/transfers.py`.

## 4. Recurring bug classes — each has shipped 3-4 times

**a) Name / vocabulary joins.** History uses full club names ("Man City"), the API uses short
codes ("MCI"). `web_name` is not unique (two Hendersons). "Ipswich" vs "Ipswich Town" made every
Ipswich player read as transferred (83 phantom moves vs 67 real). Fourth instance, 2026-09-09:
`pick_squad(must_include=...)` matched locks with `p["name"] in must`, and the gw4 pool has two
Palmers (CHE MID, IPS GK) and two Gomezes — so one lock silently forced *every* player of that
name. It read as correct only because the second Palmer fell below `load()`'s start_prob floor.
Locks now resolve to player **ids**, and ambiguity RAISES asking for `Name|CLUB`.
Fifth instance, 2026-09-16, in the **live advice path**: `model/transfers.py::resolve` built
`{r["name"]: r for r in pool_all}`, so the later CSV row silently won and a squad holding Cole
Palmer was ranked as if it held the £4.0m Ipswich keeper — held XI 43.76 vs 44.92 EP/gw, the real
`Palmer|CHE -> Mbeumo +0.23` suppressed, a nonsense `Palmer -> Forster` keeper swap emitted.
Fixing `pick_squad` in one place did not fix the class. **Still unfixed** (backtest path, same
dict-keyed-on-name pattern): `backtest/squad_backtest.py:134`, `backtest/harness.py:240`,
`backtest/run_iterations.py:210`.
→ **Assert overlap and RAISE. Never let a join silently match nothing — or match too much.**
→ **Fix the CLASS, not the instance.** Grep every `{x["name"]: ...}` after finding one.

**b) "The history axis cannot see the current season."** The fitted logistic's features come from
prior seasons, so a role that changed over the summer is invisible. Three separate fixes were
needed: `ZERO_MINUTE_START_CAP` (the 0-minute tail), `NEWCOMER_CURRENT_SEASON_K` (no PL history),
`CURRENT_SEASON_BLEND_K` (everyone in between — 35 fit players who started every game still read
P(start) < 0.60, including Wissa at 0.246 on 90/90).
Fourth fix, 2026-09-16: **the blend's own statistic was also too slow.** `obs` was an UNWEIGHTED
season-to-date mean, so GW1 counted as much as last Saturday and a role that changed *during* the
season was invisible — the identical defect one level down. Konsa: minutes 0, 11, 90, 90 against
33–37 starts in each of four prior seasons, flat mean 2/4 = 0.50, P(start) 0.59. 18 of 171 players
who started BOTH of the last two gameweeks were below 0.60. Fixed by
`CURRENT_SEASON_BLEND_LAMBDA` (recency-weight the rate, and use `Neff` not `n` in `w = n/(n+k)`).
→ **When you patch a stale statistic with a fresher one, check that the fresher one is not stale
in the same way.** Each of these four fixes looked like the last one needed.

**c) Trusting API convenience flags.** The event-level `finished` flag stays False until bonus is
confirmed. On 2026-09-06 all ten GW3 fixtures were played and `finished` was still False, so a
whole gameweek was dropped from every P(start) calculation.
→ Use `availability.played_gameweeks()` (fixture-level `finished or finished_provisional`).

**d) A search whose neighbourhood cannot express the move it was written for.** `pick_squad`'s
pair-swap pass exists to fund an upgrade with a downgrade, but drew BOTH sides from a
top-12-by-value shortlist — and a cheap enabler is never top-12 by value. It ran for weeks looking
correct, because a hill climber that finds nothing still returns a plausible squad. Fixed
2026-09-09; worth +0.26 objective on average across 48 gw4 configs, up to +1.7.
→ **A heuristic with no optimality invariant under test is unverified, not working.** Two
invariants need no known optimum and both caught this: *adding a constraint cannot improve the
objective* (locking Isak in beat the free search, 168.523 vs 168.513) and *a larger budget cannot
score worse* (draft B scored 166.901 at £98.5m but 166.252 at £100.0m). See
`tests/test_optimiser.py`. Note draft A was monotone even while broken — an invariant checked on
only the easy configuration passes a broken search.

## 5. Benchmarks that are not benchmarks

- **FPL's `ep_next` IS the `form` field** — 95% exact match, correlation 0.9866. It is a trailing
  average, not a forecast. Tzolakis (a goalkeeper) and a £4.0m defender both showed 10.0.
- FPL's `xP` is all-zero in 27 of 38 gameweeks of 2025-26. The long-standing "FPL xP 6.98 vs our
  4.3" caveat is **suspect and needs re-auditing** before it is quoted again.

## 6. Method rules

- **Fit out-of-sample.** In-sample fits have actively hurt: the big-5 residual fitted on 25-26
  cost −0.53 pts/gw in the squad backtest; the 24-25 fit was neutral (+0.03). Coefficient
  instability across seasons is itself the warning sign.
- **A real, significant effect is not automatically exploitable.** The big-5 opponent residual is
  significant (DEF −0.433 ± 0.087) yet correcting it gains nothing, because the adjustment is
  near-constant within a fixture and every FPL decision is a *ranking* decision.
- **Check calibration separately from log-loss.** A log-loss win can hide miscalibration.
- **Verify a test can FAIL** before trusting it.
- **Facts go in the projection; preferences go in selection.** A risk preference (the
  unsettled-transfer rule) belongs in `pick_squad`, so published EP stays calibrated and the gate
  stays honest.
- **EP runs ~7% conservative** for a strong squad (top-decile actual/predicted 1.069) — the
  deliberate price of `SHRINK_K=9`, the prec@20 optimum. Consequence: a −4 hit breaks even at a
  reported gain of ~**3.7**, not 4.0.
- **Differences under ~0.3 EP/gw are noise.** Say so rather than recommending a change.

## 7. Run these after ANY model change

```bash
python3 tests/test_core.py     # maths + parameter mechanics
python3 tests/test_gate.py     # walk-forward ranking gate (prec@20)
python3 tests/test_market.py   # transfers / injuries / crowd scan
python3 tests/test_squad.py    # squad-level primary metric  <- was in NO test file
python3 tests/test_optimiser.py # optimiser search quality (invariants, no known optimum needed)
python3 -c "from bw_model import availability as A; print(A.audit())"
```

Plus, for anything touching **P(start)** — none of the five gates above can see it, because
`backtest/engine.py` has its own availability code (§2):

```bash
python3 backtest/replay_start_blend.py   # walk-forward log-loss + calibration on the live blend
```

`tests/test_squad.py` exists because an unrelated change broke the squad backtest outright and it
went unnoticed for two days — nothing was running the repo's own primary metric.

## 8. The week

```bash
python3 weekly.py --gw <n> --squad ledger
```

Order matters and is encoded there: refresh → detect played gameweeks → **market scan before any
EP number** → project → audit → transfers → render → ledger.

**Record the result every week.** `ledger.py confirm --model-ep <n>` is the only feedback loop
the model has, and without `--model-ep` it records a null projection and measures nothing.

## 9. What the model is and is not good at

Good at **who plays**: 61% of player-gameweeks are zero minutes, and the fitted P(start) logistic
is the single most load-bearing component (removing it costs 0.39 prec@20).

Bad at **how many points, conditional on playing**: R² varies from +0.30 (all players) to +0.01
(comparable ~180 pool) to −0.23 (starters only) purely by pool definition. So the highest-value
thing anyone can add is better availability information — the Friday press conferences, which no
API exposes.
