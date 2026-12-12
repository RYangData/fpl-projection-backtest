# 2026-08-26 — Availability moved into the pipeline, and a fifth live-only bug

## The bug: the season-rate floor was overriding live injury news

Found while scanning the user's squad. Elliot Anderson was flagged
**"Knock - 75% chance of playing"** and the model still reported **P(start) 0.876**.

Traced in `core.p_start_fitted`: `chance` was applied BEFORE the season-rate floor, so the
floor simply undid it.

```
fitted logistic          -> 0.84
x 75% chance             -> 0.63
season floor (0.9 x 0.97) -> 0.88   <-- the flag erased
```

The floor exists to compensate for a SHORT WINDOW (a 4-gameweek window is brittle for an
individual), not to argue with a fitness report. **Availability is now applied LAST**, after the
floor. Anderson reads 0.657; healthy players are unchanged (Senesi 0.875, Haaland 0.825).

This is the **fifth** defect that only exists in live projection. The walk-forward backtest never
reads `bootstrap.json`, so it is structurally blind to `status`, `chance_of_playing_next_round`
and every season-to-date field. The others: `starts/38`, end-of-season rotation, zero-xGC for
relegated teams, and unshrunk season-to-date rates.

## New module: `bw_model/availability.py`

The weekly availability checks were being done in throwaway scripts. They are now part of the
pipeline so every future gameweek benefits:

- `availability(el)` — status, chance, and the resulting multiplier. Note `chance = None` means
  "no news", not "100%".
- `market_signal(el, total)` — net transfers as a share of the player's **OWN owners**. Raw net
  transfers are useless for comparison: -110k out of 630k owners is a stampede, -110k out of 4m
  is noise. This is how the Anderson knock was corroborated (**-17.4% of his owners left**).
- `rotation_signal(el, live)` — realised minutes, because availability is not the same as
  starting. Enzo was "available" in GW1 and played a 25-minute cameo.
- `audit(boot)` — asserts the invariants the five bugs violated: injury flags must reduce
  P(start), hard-outs (`u`/`n`/`s`) must be zeroed, and `SEASON_TO_DATE_K` must be on. Wired into
  `tests/test_core.py`, so it now runs on every change.

## A name collision caught immediately by the new audit

The audit's first run flagged Dean Henderson (Crystal Palace, 100% fit) as a 75% doubt. Cause:
**`web_name` is not unique** — there are two Hendersons (Jordan at Sunderland is the doubt).
Added `index_by_name_team()` and switched the audit to a (name, team) key. Worth remembering: any
lookup keyed on `web_name` alone is a latent bug, and this repo has already had two
player-identity collisions (both Gomez, now both Henderson).

Also deleted `data/bw_projections_gw10_h1.csv`, a stale pre-fix file the audit correctly flagged
with six violations.

## Bug sweep, 2026-08-26 — three more found, all in the live path

A systematic sweep of every `bootstrap.json` field the model reads, plus adversarial inputs to the
optimiser. Two subagents were also tasked with narrow briefs; they had not reported at time of
writing, so everything below was verified directly.

### BUG 6 (major) — `mn_per_start` was unshrunk

Same family as the others. `minutes` and `starts` are season-to-date, so after one gameweek
`mn_per_start` is a SINGLE observation - and it is load-bearing: it gates P(clean sheet) through
`p_plays_60` and scales every per-90 rate through `mn_st_pct`.

| player | GW1 minutes | mn/start now | historical | p60 now | p60 historical |
|---|---|---|---|---|---|
| **Anderson** | subbed 62' | 62.0 | 84.4 | **0.550** | 0.952 |
| **Enzo** | 25' cameo | 25.0 | 88.5 | **0.480** | 0.972 |
| Thiago | subbed 82' | 82.0 | 87.5 | 0.940 | 0.967 |
| Haaland | full 90 | 90.0 | 87.2 | 0.980 | 0.966 |

One early substitution was permanently suppressing a player's clean-sheet term AND all his
attacking rates. Fixed with the same `SEASON_TO_DATE_K` blend.

**Material effect on advice:** Enzo went **2.42 -> 4.18/gw**. I had recommended selling him as
"your worst player"; he is mid-table once the one-match artefact is removed. Anderson 2.62 -> 3.08.

### BUG 7 (minor) — newcomer defenders got zero DC credit

The newcomer path hardcoded `p_dc = 0.0`, so 60 newcomer defenders received no
defensive-contribution credit at all. Now derived from the positional prior.

Honest sizing: this is worth only **~0.03 pts** per defender, because the positional prior
(4.46 actions/90) sits well below the threshold of 10 - it averages over all players including
low-DC ones. Fixed because 0.0 was wrong, not because it was costly.

### BUG 8 (major, robustness) — the optimiser returned SHORT squads silently

With an infeasible pool, `build()` returned fewer than 15 players and the caller then hit an
opaque `TypeError: cannot unpack non-iterable NoneType` inside `describe()`. Measured:

| adversarial pool | squad returned |
|---|---|
| only 3 clubs (38 players) | **9** |
| 16 players | **3** |
| all >= GBP 8.0m (11 players) | **9** |

A 9-man "squad" could have been acted on, and `check()` never ran. Now raises a diagnosable
`ValueError` naming the shortfall, the position counts, the spend and the pool size.

### Verified CLEAN (checked, nothing found)

- fixture team-id lookups - every id in `fixtures.json` exists in `bootstrap.json`
- `event=None` unscheduled fixtures - correctly skipped
- double/blank gameweek detection - none scheduled yet, GW2-4 all single
- `positional_priors()` - all 12 (position, field) combinations present
- optimiser determinism - two runs on the same pool give an identical squad
- optimiser legality on a full pool - all seven constraint checks PASS

### New guard for a bug that has not happened yet

From ~GW18, doubles and blanks will mean a horizon file contains players with DIFFERENT fixture
counts, so `ep` will be a total over differing numbers of games. That is correct for squad
planning but wrong if read as per-game quality. `availability.audit()` now flags mixed `n_gw`
so the distortion can never be silent.

### Running tally: 8 bugs, and where they came from

| # | bug | found by |
|---|---|---|
| 1 | `starts/38` as P(start) | backtest (22.6% zero-minute picks) |
| 2 | end-of-season rotation | **the user** ("why no Arsenal?") |
| 3 | zero-xGC -> guaranteed clean sheet | implausible output (3 Ipswich defenders) |
| 4 | season-to-date rates unshrunk | **the user** ("one week off shouldn't mean such a big drop") |
| 5 | floor overrode the injury flag | availability scan |
| 6 | `mn_per_start` unshrunk | this sweep |
| 7 | newcomer DC = 0 | this sweep |
| 8 | short squads returned silently | this sweep (adversarial inputs) |

**Six of eight were invisible to the walk-forward backtest**, because it never reads
`bootstrap.json`. Two were found by the user noticing an implausible number. That is the strongest
argument for the `availability.audit()` gate and for continuing to sanity-check outputs by eye.

## Optimiser audit — bug 9, plus everything else verified clean

### BUG 9 (major) — the vice-captain term scored a vice the code would never field

`best_xi()` computed the vice term as `max EP among all other XI players`, while `describe()`
correctly picks the best player from a **different club** (a same-club vice is no insurance - a
postponed fixture or a rotated XI removes both at once).

So the objective could credit a vice that would never actually be selected. Constructed proof:

| | player | club | EP |
|---|---|---|---|
| captain | F1 | ZZZ | 9.00 |
| what `best_xi` scored | F2 | **ZZZ (same)** | 8.00 |
| what `describe()` picks | M1 | HHH | **4.20** |

The objective overstated that XI by `(1 - 0.80) x (8.00 - 4.20)` = **0.76 pts**, so it could
prefer a squad on the strength of insurance it does not have. Fixed: `best_xi` now restricts the
vice to a different club, with a fallback if the whole XI is somehow one club.

Note this did NOT change the current recommendation - Senesi is the vice either way today. It is a
latent bug that fires whenever the captain's own club holds the second-best EP.

### Objective decomposition, verified term by term

| term | value | check |
|---|---|---|
| XI EP sum | 131.520 | |
| + captain EP | 14.840 | **correct to double-count** - a captain scores twice |
| + vice term | 2.436 | `(1 - 0.82) x 13.92` |
| + bench term | 4.180 | `0.15 x sum(ep x P(start))` |
| − correlation penalty | 0.600 | fires on TOT having 3 CS-dependent players |
| **= total** | **152.376** | matches `best_xi` return exactly |

### Verified CLEAN

- **termination**: 2.32s, 32,681 `best_xi` evaluations, no cycling
- **`ids` sync**: 15 players, 15 unique ids after all mutations - no duplicates
- **determinism**: identical squad across 3 runs
- **tilt consistency**: the drafts genuinely differ, and in the intended direction -
  A balanced 19.0% mean ownership / pDC 0.226; B differential **13.7%** / 0.272;
  C dc-aware 16.5% / **0.307**

### Final tally: 9 bugs

| # | bug | severity | found by |
|---|---|---|---|
| 1 | `starts/38` as P(start) | critical | backtest |
| 2 | end-of-season rotation | major | **the user** |
| 3 | zero-xGC -> guaranteed clean sheet | critical | implausible output |
| 4 | season-to-date rates unshrunk | major | **the user** |
| 5 | floor overrode the injury flag | major | availability scan |
| 6 | `mn_per_start` unshrunk | major | bug sweep |
| 7 | newcomer DC = 0 | minor | bug sweep |
| 8 | short squads returned silently | major | adversarial inputs |
| 9 | vice term used a same-club player | major | optimiser audit |

**Six of nine were invisible to the walk-forward backtest.** Two were found by the user noticing an
implausible number. The test suite now stands at 94 assertions, including targeted guards for
bugs 3, 5, 6, 8 and 9.

### Note on the agent team

Four subagents were spawned across this session with narrow briefs. All four went idle without
returning findings. Every item on every brief was therefore verified directly. This is worth
recording: the subagent path was not productive here, and the findings above came from scripted
sweeps plus adversarial input construction.

## Optimiser audit round 2 — an independent agent found five more, all confirmed

The `bug-optimiser` subagent did eventually report, and its findings were specific, quantified and
correct. I verified each before acting. It also correctly cleared the captain term, loop
termination, `ids` sync and determinism, matching my own audit.

### BUG 10 (high) — the bench term DOUBLE-DISCOUNTED availability

`BENCH_WEIGHT * sum(p["ep"] * p["start_prob"])`. But `ep` already has P(start) baked in -
measured `ep / (if_start * start_prob)` has **median 1.0335** across the 260-player filtered pool.

This is the *same mistake* my own comment three lines above says was fixed for the captain,
left in place for the bench. Cost scales with rotation risk: a 3.12 EP player at P(start) 0.31 was
scored **0.97 - 69% understated**.

Fixed, and simultaneously wired in the published per-slot weights. `control.BENCH_SLOT_WEIGHTS =
(0.30, 0.10, 0.03)` has claimed since 2026-08-22 to "supersede the flat 0.15 in
model/pick_squad.py" - but `pick_squad` only ever imported `CAPTAIN_POS_TILT`, **so the
supersession never happened**. Flat 0.15 x 4 = 0.60 total against the published 0.46, and the flat
shape contradicts the autosub ordering my own comment describes. Bench is now ordered by
`ep * start_prob` (slot 1 only pays if that player actually plays) and weighted per slot.

Effect: bench changed from `[Dubravka, Calvert-Lewin, Shaw, Beto]` to
`[Dubravka, Calvert-Lewin, Konsa, Beto]` - exactly as the agent predicted.

### BUG 11 (high) — `check()` reported ALL PASS on illegal squads

It counted POSITIONS but never DISTINCT ids. A squad of 14 players with one appearing twice still
counted 2/5/5/3 and passed every check. Also unverified: bench size, XI/bench overlap, and a
single captain/vice.

And it **hardcoded `100.0`**, so it could not see a reduced budget. A `--bank 5.0` run (cap 95.0)
emitting a 100.0m squad reported `budget<=100: True` - the one check that would catch the
`--bank` path failing was blind to it.

Now checks 11 conditions including `15 DISTINCT`, `bench=4`, `XI/bench disjoint`,
`one C, one V`, and spend against the ACTUAL `BUDGET`.

### BUG 12 (medium) — the captain tie-break was INVERTED between the two code paths

`best_xi` used `max(key=(ep*tilt, name))` which breaks ties on the LARGEST name; `describe()`
used `sorted(key=(-ep*tilt, name))[0]` which takes the SMALLEST. Two forwards both at EP 9.0 meant
the objective optimised for `Omega` while the armband went on `Alpha`. Fixed with shared
`_captain()` / `_vice()` helpers - one definition, used everywhere.

### BUG 13 (medium) — the tilt was applied to the XI only

The greedy seed sorted by `val(p)/price` over all 15 and the pair shortlist by `val(p)`, but
`obj()` applied the tilt to `b[1]` - the XI. So a differential BENCH player earned `own_bonus` in
the seed and nothing in the objective the search actually optimises. Now applied over all 15.
The differential draft's mean ownership dropped from 13.7% to **12.2%**, so the tilt is working
harder.

### BUG 14 (medium) — my own infeasibility guard raised on FEASIBLE pools

The guard added earlier today inspected only the greedy seed, and value-per-million greedy strands
itself: it spends the budget on good value, then cannot afford the cheapest legal completion. It
raised at every reduced budget.

One correction to the agent's report: it listed caps 60/65/70/75 as false positives. **60 and 65
are genuinely infeasible** - the cheapest legal 15 from this pool is **£68.5m**, so raising there
is correct. Only 70 and 75 were true false positives.

Fixed by rebuilding from the cheapest legal 15 when the seed strands (appending cheap players
cannot work - the budget is already spent). £70m+ now succeeds; 3-club and 16-player pools still
raise correctly.

### Deliberately NOT changed

**The vice term's `1 - start_prob`.** The agent is right that this is P(not in XI) rather than
P(zero minutes), and that a benched player who comes on still keeps the armband - so the term is
inflated (Haaland priced at P(absent) 0.175 when true P(zero minutes) is ~0.05). But the correct
expression needs P(sub appearance), which the projection CSV does not carry. Recorded as
outstanding rather than guessed at.

**Widening the pair-swap shortlist.** The agent proved the downgrade leg cannot be generated
(raising the `load()` threshold from 0.35 to 0.0 gives a byte-identical squad) - a real structural
limitation. But it also measured an unrestricted pair swap over all 494 players finding
**+0.000** on this data. Cheap to add, zero measured gain; deferred rather than shipped on
theory alone.

### Final tally: 14 bugs

Test suite now **97 assertions**. Gate holds at prec@20 4.261.

## Live-path audit round 2 — a ROOT CAUSE, not five separate bugs

The `bug-live-path` subagent reported, and its central insight was better than my own sweep: the
five findings I would have logged separately share **one cause in the data layer**.

### THE ROOT CAUSE (critical) — `history.py` never loaded five columns

`load_player_history()` loaded 16 fields. It did **not** load `saves`, `yellow_cards`,
`red_cards`, `own_goals` or `penalties_missed` - all of which are present in the CSVs
(columns 28, 40, 26, 23, 24).

`project.py` blends a season-to-date rate against the historical rate. With those keys absent,
`sum(g.get("saves", 0) ...)` was always **0.0**, so both blends shrank toward **zero** rather than
toward the player's real rate. Two critical consequences:

**BUG 15 — disciplinary was structurally always 0.0.** `hist_disc` read
`g.get("yc", g.get("yellow_cards", 0))`; neither key existed. 275 players with minutes got exactly
0.000 against a true mean of 0.188 pts/90 - the model was specifically rewarding whoever happened
to avoid a card in GW1. Pool-wide mean error **-0.210 per fixture, one-sided.**

**BUG 16 — every keeper lost save points.** Verified after the fix: Verbruggen's historical rate is
**2.64 saves/90**, and he was modelled at **0.00** because he made none in GW1. Pickford 2.95,
Raya 1.61. Mean **0.551 pts/fixture across all 67 keepers** = 1.65 EP over a 3-gameweek horizon.

One edit to `history.py` fixed both.

### BUG 17 (major) — DC had no shrinkage, unlike xG/xA fifteen lines above

`player_rates()` shrank xG and xA at k=9 but trusted DC from the *same window* completely. Because
`DC_DISPERSION["DEF"] is None`, the DEF Poisson tail at threshold 10 is very rate-sensitive.
Measured: Senesi pDC **0.708 -> 0.577**, Canvot 0.704 -> 0.459, Lacroix 0.634 -> 0.487.

Senesi and Lacroix were 4th and 15th in the shipped top-15 largely *because* of the unshrunk DC
term.

### BUG 18 (major) — the DC positional prior was diluted 1.75x

`positional_priors()` summed `dc` over both seasons but divided by **both seasons' minutes**.
Verified: the 2024-25 DC sum is **exactly 0.0 across 738,645 minutes** (DC did not exist then), so
the denominator was roughly double the numerator's span.

| position | diluted prior | true (25-26 only) | ratio |
|---|---|---|---|
| DEF | 4.459 | **7.816** | 1.75x |
| MID | 4.644 | **8.415** | 1.81x |
| FWD | 2.428 | **4.472** | 1.82x |

The agent's warning was important and correct: **fix 17 and 18 together, never 17 alone.** Shrinking
toward a target that is itself 1.75x too low would have made the dilution bite immediately.

### BUG 19 (major) — the disciplinary denominator was one match of minutes

`per90 = minutes / 90`, so after GW1 a card rate came from a single cameo. Gomes: one red in 39
minutes = `3 / 0.433` = **6.923 points docked every fixture** (20.8 over three). Millar: one yellow
in 19 minutes = 4.737. Capped at `CARD_RATE_CAP = 1.0` - the worst real full-season rate is well
under 1 pt/90, so anything above that is a small-sample artefact.

### Accepted as latent, not fixed

The agent was careful to distinguish live defects from latent ones, and I have kept that
distinction rather than fixing everything reflexively:

- **`positional_priors` returning an empty dict** silently reverts to shrink-toward-zero via
  `pri.get(..., 0.0)`. All four positions qualify today (GK 26 / DEF 124 / MID 173 / FWD 38).
  Worth a loud failure eventually; not urgent.
- **`starts == 0` with no historical start** still floors `cs_lambda` at 0.05, giving
  P(CS) 0.951. Down from 63 players to 13, all low-ownership. The agent's counterfactual is the
  decisive evidence: of 90 sub-only players in GW1, **zero played 60+ minutes and zero got a clean
  sheet**, against a model P(60+) of 0.480.
- **`if_start` and `ep` sit on different venue bases** (`if_start_sum` is venue-neutral,
  `true_total_states` applies `ha_mult` internally), so `ep / if_start` is not the clean P(start)
  ratio a reader would assume. Reporting only - no EP impact.
- **`bonus_estimate` is unbounded below**, so negative season BPS with no historical start yields
  negative bonus (van Ewijk -0.125). Three such players in the output; zero in the main loop.
- **`bonus_estimate`'s `starts` parameter is never read** and `C.BONUS_STARTS_FILTER = 5` is unused
  anywhere. Dead, harmless.

### Final tally: 21 bugs

Test suite now **116 assertions**, including guards on history-loader completeness (asserting the
values are non-trivial, not merely present), DC prior magnitude, and the card-rate cap. Gate holds
at prec@20 4.261.

**Where they came from:** 2 from the backtest, 2 from the user spotting implausible output, 8 from
my own sweeps, 9 from two subagents. The subagents were slow and four of six never reported at all -
but the two that did produced the single best finding of the session, because they traced five
symptoms to one cause in the data layer rather than patching each in turn.
