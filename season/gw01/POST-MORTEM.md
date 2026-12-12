# GW1 post-mortem — 32 points vs a 50 average

Scored from the live FPL API, not estimated.

## What happened

| | |
|---|---|
| your score | **32** |
| gameweek average | **50** |
| gap | **-18** |
| highest score in the game | 131 |

Your XI raw total was 30 (32 with the captain doubled). Against the average score for each
player's own position-and-price band, the same XI "should" have returned **46** — so about
**16 of the 18 points** is your specific players underperforming comparable alternatives, and
the rest is squad structure.

| player | £ | you | band avg | delta |
|---|---|---|---|---|
| Thiago | 8.0 | 0 | 5.67 | **-5.67** |
| Enzo | 7.0 | 1 | 5.54 | **-4.54** |
| Anderson | 6.5 | 2 | 5.64 | **-3.64** |
| Maguire | 5.0 | 1 | 3.41 | -2.41 |
| Schade | 6.0 | 3 | 4.62 | -1.62 |
| Senesi | 6.0 | 3 | 4.19 | -1.19 |
| Petrović | 4.5 | 2 | 3.19 | -1.19 |
| Haaland (C) | 15.5 | 2 | 2.00 | 0.00 |
| Semenyo | 8.5 | 2 | 2.00 | 0.00 |
| Tarkowski | 6.0 | 6 | 4.19 | +1.81 |
| Szoboszlai | 7.0 | 8 | 5.54 | +2.46 |

## How the MODEL did, separately from the team

| metric | backtest expectation | GW1 actual |
|---|---|---|
| prec@20 | 4.26 | **3.45** |
| Spearman | 0.70 | **0.450** |
| R^2 (all players) | +0.30 | **+0.084** |
| zero-minute picks in top 20 | ~9% | **1 of 20 (5%)** |

**The availability model held up** — only one of its top 20 (Gyökeres) failed to play. That is
the component I was most confident in and it delivered. Everything else degraded sharply
against backtest.

One gameweek is a tiny sample and prec@20 of 3.45 is within normal variance of 4.26. But three
of the findings below are structural, not variance.

## FINDING 1 (biggest): 94 available players are INVISIBLE to the model

The model projects **exactly 0.00 EP** for 94 available players, so the optimiser can never
pick them. These are players with no Premier League history — summer signings, promoted-club
players, academy graduates.

**They are not fringe players.** Tzolis is owned by **25.7%** of managers. van Ewijk 13.4%,
Hughes 11.4%.

And they scored:

| GW1 points | player | model EP |
|---|---|---|
| 15 | Mendy | **0.00** |
| 10 | Tzolakis | **0.00** |
| 9 | Emersonn | **0.00** |

Across everyone who played GW1, the 60 players (19% of the pool) with fewer than 20 gameweeks
of history averaged **2.85 actual points** while the model projected them at **0.24**.
Established players averaged 3.12 with an EP of 2.67. So thin-history players scored *almost as
well as established ones* and the model rated them at essentially zero.

This is the single largest structural defect. It is a whole-pool blind spot, and it was flagged
in the README as a known limitation without appreciating that it removes a fifth of the
playable universe.

## FINDING 2: the DC thesis did not pay, and the top scores show why

The model's core edge was supposed to be cheap high-DC defenders. In GW1:

| | n | mean actual points |
|---|---|---|
| pDC >= 0.50 | 14 | **3.57** |
| pDC < 0.20 | 97 | **4.00** |

High-DC players scored **less**. And the reason is visible in what the big hauls were actually
made of:

| player | pts | breakdown |
|---|---|---|
| De Cuyper | 17 | 1 goal, 1 assist, CS, DC 4, **bonus 2** |
| Hinshelwood | 16 | 2 goals, CS, DC 3, **bonus 3** |
| Mendy | 15 | 1 goal, CS, DC 13, **bonus 1** |
| M.Sangaré | 14 | 2 assists, CS, DC 13, **bonus 3** |
| Stach | 13 | 1 goal, CS, DC 16, **bonus 3** |

**Every one of them scored via a goal or assist plus bonus.** DC contributed a flat +2 at most.
DC is a *floor* mechanic — it cannot produce a 13-point haul, and hauls are what separate a
50-point week from a 32-point week.

The model optimises expected points, which rewards a reliable floor. But the field's average of
50 is being set by managers who own players with attacking upside.

## FINDING 3: the DC probability is over-confident at the top

| model pDC band | model says | actual hit rate |
|---|---|---|
| 0-30% | ~15% | 10% |
| 30-60% | ~45% | **41%** |
| 60%+ | ~80% | **45%** |

Well calibrated in the low and middle bands, badly over-confident above 60% — which is exactly
the band the model's favourite picks (Canvot at 0.84, Senesi at 0.73) sit in. Senesi did record
16 defensive actions and still returned only 3 points, because he had no attacking return and
no clean sheet.

## What this means for the model

The model is good at "will he play" and poor at "will he do something". Its objective —
expected points — systematically prefers a **high floor** over **upside**, and in a game where
the average is 50 and the top is 131, floor-maximising is a losing strategy against the field.

Concrete changes to test, in order:

1. **Price the no-history players.** Use price and position as a prior (FPL prices reflect the
   market's expectation), plus non-PL league data where available. Anything is better than 0.00
   for a fifth of the pool. Even setting them to the positional median EP would help.
2. **Add an upside term to selection, not just captaincy.** The captaincy tilt toward forwards
   already measured +29%. The same logic belongs in squad selection — currently it is pure
   expected points.
3. **Recalibrate pDC above 0.60.** It is over-confident by ~35 percentage points in that band.
4. **Reconsider the DC weighting overall.** DC is worth a flat +2 with no tail. A model that
   loads up on DC is buying floor in a game decided by ceiling.

## What NOT to conclude

- **This is one gameweek.** prec@20 3.45 vs 4.26 is inside normal variance; do not re-tune the
  whole model on 38 fixtures.
- **The availability work is sound** and should not be touched — it delivered.
- **Haaland as captain was not the error.** He returned 2 and the average £15.5m forward
  returned 2.00. That was variance, not a bad call.
