# GW2 — required moves

Deadline **Fri 28 Aug 2026, 17:30 UTC**. Model: prec@20 4.258 after 50 measured rounds.

## 1. TRANSFER (1 free, no hit)

**OUT: Maguire (MUN, £5.0m)  →  IN: Canvot (CRY, £5.0m)**  ·  +2.72 EP  ·  £0.0m

| | EP | if starts | P(start) | DC% | GW2 fixture |
|---|---|---|---|---|---|
| Maguire | 2.37 | 2.93 | 76% | 15% | IPS (H), easy |
| Canvot | 5.09 | 6.02 | 80% | 84% | MCI (H), hard |

Canvot has the HARDER fixture and still wins, because defensive contributions rise when you
defend more: **11.75 defensive actions per 90 against Maguire's 4.00**. Maguire's problem is
not rotation (76% start probability) - it is that he contributes almost nothing beyond a
clean sheet.

## 2. STARTING XI (3-4-3)

GK Dubravka · DEF Canvot, Senesi, Van Hecke · MID Szoboszlai, Enzo, Anderson, Semenyo ·
FWD Haaland (C), Thiago, Calvert-Lewin

- **Captain: Haaland.** The model ranks Canvot higher on EP, but captaincy multiplies the
  CEILING and the model only sees the FLOOR. Measured: forwards return 15+ points on 1.4% of
  starts against defenders' 1.0%, with a higher mean too. Do not captain a £5.0m defender.
- **Vice: Senesi** - deliberately in a different match from the captain, so one postponement
  or surprise benching cannot take out both.

## 3. BENCH ORDER

1. Schade  2. N.Williams  3. Tarkowski  4. Petrović (GK, order irrelevant - a GK only ever
substitutes for your GK)

**Bench principle, newly measured:** at the SAME price, a nailed £4.0-4.5m player returns
**2.92** expected points when the autosub fires versus **0.42** for cheap fodder - 7x more
for the same money, worth ~+47 pts over a season. 40.5% of gameweeks fire at least one
autosub. Your N.Williams (36 starts last season) and Van Hecke (36) are the right profile.
Do NOT pay up for a better bench: going £4.5m -> £6.0m across three slots costs ~53 pts of XI
quality and buys only ~9 pts of autosub value.

## 4. CHIPS — hold all four

GW2 has **no double gameweek and no blanks**; all 20 teams play exactly once. Measured value
of firing a chip in a plain gameweek: Triple Captain ~3.7 pts, Bench Boost ~7.7 pts. Both
roughly DOUBLE on a broad double gameweek.

Deadline to be aware of: there are two of each chip, one for GW1-19 and one for GW20-38, and
an unused first-half chip is **lost at GW19**. Doubles typically appear from ~GW18 once cup
rounds are drawn. Run `python3 model/chip_watch.py` weekly.

## 5. BEFORE YOU CONFIRM

- [ ] Run `fpl-lineup-check` after Friday's press conferences. **No team news is in these
      numbers**, and team news is the one input that beats this model.
- [ ] Verify Canvot specifically - he is 0.3% owned with 34 gameweeks of history. If he is
      flagged or rotated, do not make the transfer; bring Van Hecke into the XI and roll the
      free transfer instead (free transfers bank up to 5).
- [ ] Confirm the final team in the ledger: `python3 model/ledger.py confirm --gw 2 --draft A`

## Honest caveats

- The model's EP **ordering** is informative; the **values** are rough. A 0.3 EP gap is noise.
- R^2 on starters only is **negative** - conditional on a player starting, this model does not
  know how many points he will score. Its skill is in predicting who plays.
- FPL's own published `xP` still outscores this engine (6.98 vs 4.77 prec@20 on comparable
  gameweeks). It has team news; we do not.
