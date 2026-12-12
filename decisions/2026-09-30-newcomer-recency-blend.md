# 2026-09-30 — the same recency defect, on the other code path

## The complaint

Not a complaint this time — the model reported itself. `tests/test_core.py`, availability audit
check (4), on the live GW6 projection:

```
bw_projections_gw6_h3.csv: 18/172 players who started both of the last two gameweeks
read P(start) < 0.60 - e.g. Havertz 0.58, Schuster 0.38, Pinnock 0.55, Onyeka 0.57, Benitez 0.38
```

This is the **fifth instance of LEARNINGS 4b** and the second in a fortnight: on
2026-09-16 `core.p_start_fitted` was given a recency-weighted current-season rate because a flat
mean cannot see a role that changed *during* the season. There are **two** code paths that blend
against current-season starts. Only one of them was fixed.

## Why

`core.newcomer_projection` — the path for a player with no usable PL history — kept the flat mean:

```python
obs = min(starts_this_season, eligible_gws) / eligible_gws
w   = eligible_gws / (eligible_gws + k)
```

Schuster started GW4 and GW5, nothing before. `obs = 2/5 = 0.40`, `w = 5/5.5 = 0.909`, so
`0.909*0.40 + 0.091*0.13 = 0.376`. A player who has started the last two games, rated a 38%
starter. The sequence `00011` and the sequence `11000` produce the identical number.

If anything this path needed recency **more** than the fitted one. A newcomer's role is precisely
the thing that is still moving: he arrives outside the XI and plays his way in, or he starts and is
found out. A flat mean is at its worst exactly where this path is used.

## The split — not every flagged player was a bug

Worth recording, because 18 flagged names are not 18 defects:

- **Havertz 0.58, Isak 0.59** are *correct*. Both read `blend 0.37->0.78 on 5/5 starts` and then
  `chance 75%` — a genuine fitness flag from the feed, applied last (deliberately, see the comment
  at `core.py` on the 2026-08-26 ordering bug). `0.78 * 0.75 = 0.585`. Nothing to fix.
- **Onyeka 0.57, Pinnock 0.55** are the *fitted* path with a near-zero history prior (`absent=6`,
  prior 0.01) still taking ~35% of the blend weight. Structural, arguably too low, **not changed
  here** — it is a different question and needs its own measurement.
- **Nine were the newcomer flat mean.** That is what this decision fixes.

## The fix

Port the 2026-09-16 change verbatim: recency-weight the observed rate with
`CURRENT_SEASON_BLEND_LAMBDA`, and use the **effective** sample size `Neff = sum(lam^i)` in
`w = n/(n+k)`, so the blend cannot claim evidence it just discounted away. `k` is untouched.

`bw_model/project.py` already computed `starts_seq` for the fitted call one branch below; the
newcomer call simply was not passed it. Two lines at the call site, one block in `core.py`.

## Measurement

Walk-forward on 26-27 itself: predict each gameweek's start from the gameweeks before it only.
**165 newcomers, 564 out-of-sample player-gameweeks (GW2–5).** Log loss:

| variant | log loss | vs shipped |
|---|---|---|
| price prior only | 0.6241 | +0.2733 |
| flat mean, k=0.5 — *the old behaviour* | 0.3508 | — |
| recency, n = raw count, k=0.5 | 0.3400 | −0.0107 |
| **recency, n = Neff, k=0.5 — SHIPPED** | **0.3380** | **−0.0128** |

λ sweep at k=0.5: `0.5 → 0.3326`, `0.6 → 0.3349`, `0.7 → 0.3380`, `0.8 → 0.3417`,
`0.9 → 0.3460`, `1.0 (flat) → 0.3508`. k=0.5 is optimal at **every** λ tested, so the existing
constant stands and this change adds **no new free parameter**.

**λ=0.5 is nominally better and was not shipped.** It would say a newcomer's role moves faster
than an established player's, which is plausible. But that optimum is selected on the same 564
rows it is scored on, whereas 0.7 was fitted independently on 5,370 rows of 25-26 and still takes
~85% of the available gain. Re-test 0.5 out-of-sample around GW15 and switch only if it holds.

## Effect on the live GW6 projection

It corrects in **both** directions, which is the reason to trust it — a change that only ever
raised P(start) would just be a thumb on the scale. Start sequences GW1–5, before → after:

```
up      Schuster  00011  0.38 -> 0.54     Benitez   00011  0.38 -> 0.54
        Diomande  00011  0.39 -> 0.57     Elvedi    00111  0.56 -> 0.69
        Araujo    00111  0.57 -> 0.72     Charles   00111  0.57 -> 0.72
down    Maeda     11100  0.57 -> 0.38     Palacios  11100  0.57 -> 0.38
```

## Gates

- `tests/test_core.py` — availability audit **0 problems**, was 1. Note the audit's rule is
  `len(under) > 0.10 * nailed`, so this means the *systematic* blindness cleared; Havertz (0.58,
  correctly chance-flagged) and Onyeka (0.57) are still individually under 0.60 by design.
- `tests/test_gate.py` — **PASSED**, prec@20 ladder unchanged, calibration slope 1.090.
- `tests/test_optimiser.py` — **PASSED** (4 checks).
- `backtest/squad_backtest.py` — **unchanged** (h1 47.5, h2 47.8, h3 46.4, h5 46.1 pts/gw). Expected,
  not a masked regression: the backtest replays 25-26 through a code path with no newcomer branch
  at all (`backtest/replay_start_blend.py:9`). **This change is invisible to the primary metric** —
  the walk-forward replay above is the only evidence for it, and the availability audit is the only
  gate that can see it. Same blind spot that hid the 2026-09-03 newcomer bug.
- Top-20 GW6 eyeball (LEARNINGS: backtests cannot see season-boundary bugs): all established
  players, `hist_gws` 37–76, no newcomer promoted into the top 20.
