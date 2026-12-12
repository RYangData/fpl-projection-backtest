# 2026-09-03 — Weekly transfer / injury / crowd scan

## Trigger
The user: *"Ndiaye just got traded right"*. He was. **Iliman Ndiaye moved Everton → Man City**
and the GW3 wildcard squad I had just recommended listed him as `EVE`, because it was built from
a bootstrap fetched before the move landed in the feed. Nothing in the weekly routine would ever
have caught it.

## What was missing
Three inputs the projection structurally cannot derive:
1. **Club changes** — a player's own per-90 rates are carried over from his old side.
2. **Injuries** — `status` / `news` live only in `bootstrap.json`, which the backtest never
   reads, so no amount of backtesting catches a stale flag.
3. **What the crowd is doing** — `transfers_out_event` is the earliest public signal that a
   press conference went badly.

## New module: `bw_model/market.py`
- `club_changes` — current club vs last club in the history files (catches the summer window).
- `since_last_week` — diffs a stored roster snapshot (catches **in-season** moves, new flags,
  recoveries). Safe on a cold start.
- `new_to_the_game` — registered after GW1, i.e. absent from an earlier gameweek's element
  list. Keeps a fresh signing off the zero-minute cap.
- `flagged` — everyone not fully available, hard-out first then by ownership.
- `crowd` — most dropped / bought, raw **and as a share of the player's own owners**.
- `save_snapshot` / `load_prev_snapshot` — `data/roster_snapshots/YYYY-MM-DD.json`.

## Two bugs found while building it
**False-positive transfers.** History records `Ipswich`, bootstrap records `Ipswich Town`, so
every Ipswich player read as transferred — **83 moves instead of 67**. Fixed with an explicit
`CLUB_ALIASES` map. Deliberately not fuzzy-matched: a fuzzy match would happily equate
"Man City" and "Man Utd". `audit_club_vocab` re-derives the mismatch list and `club_changes`
**raises** if any history club maps to nothing and is not a known departure — the fourth
instance of this repo's recurring join-vocabulary bug, and the first one that fails loudly.

**`your_dropped` was always empty.** It filtered the *global top-15* by squad membership, which
is empty for almost any real squad. Now computed over all 652 players.

## Correcting an overstatement of mine
I first wrote that a transferred player's projection is "built on form at the old club". That
overstates it. Verified: `team_id = p["team"]` comes from bootstrap, so **team strength,
clean-sheet odds and fixtures already use the NEW club** — Ndiaye correctly projects against
Coventry, Man Utd and Sunderland on Man City's xGC. Only his own per-90 output (xG 0.194,
xA 0.171) is carried over from Everton. The real exposure is a changed **role**, not a wrong
opponent, and minutes at the new club is the read on that. HTML wording corrected.

## Findings on the live feed
- **67 players** have changed club, including **Morgan Rogers (Aston Villa → Chelsea, 24.5%
  owned)** — the user asked me "is morgan rogers solid?" earlier and I answered without knowing
  he had moved.
- In the user's own squad: **Van Hecke** (Brighton → Spurs), **Senesi** (Bournemouth → Spurs),
  **Anderson** (Nott'm Forest → Man City). All have 90–180 minutes at the new club, so the roles
  look intact.
- **Six of the user's fifteen are losing >15% of their owners**: Senesi 25.7%, Van Hecke 21.8%,
  Anderson 19.3%, Thiago 16.8%, Tavernier 16.2%, Semenyo 16.1%. The top three are all the
  club-changers.
- 162 flagged players, including several *"has joined X permanently"* departures still sitting
  in the game — **Beto** was on an earlier recommended bench and has joined Fiorentina.
- 42 players registered after GW1, Barcola among them.

## Wiring
- Now **step 4** of the weekly routine, deliberately placed *before* re-projecting: read the
  team news before reading any expected-points number.
- New "Your squad — anything changed?" section at the top of `weekly-checklist.html`, plus
  full league-wide tables. Wrapped in try/except so a feed problem degrades to a visible
  warning instead of breaking the checklist.
- `render_weekly.py --squad "name,name,..."`; step numbers are now derived in source order
  rather than hand-typed (they had already drifted to two 9s).
- `tests/test_market.py`, 24 assertions — vocabulary agreement, the join guard, share-based
  drops, flag ordering, cold-start safety, and a doctored-snapshot warm diff.

## Still open
The projection does not adjust a moved player's own rates for his new side. Options are a
team-quality scaling on carried-over rates, or faster current-season weighting for movers. Not
attempted here: it needs its own measurement, and `CURRENT_SEASON_BLEND_K` already pulls role
evidence in quickly. Flagged rather than guessed at.
