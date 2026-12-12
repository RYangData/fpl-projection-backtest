# FPL OPTIMIZATION SPEC — shared brief for all algorithm agents
Season 2026/27. GW1 deadline: 21 Aug 2026. Data pulled 2026-07-28.

## HARD CONSTRAINTS (a squad violating ANY of these is invalid)
- Squad = exactly 15 players: **2 GK, 5 DEF, 5 MID, 3 FWD**
- Total price <= **£100.0m** (prices are `now_cost/10`)
- **Max 3 players per club**
- Starting XI = 11: exactly **1 GK**, **3-5 DEF**, **2-5 MID**, **1-3 FWD** (sums to 11)
- Nominate a **captain** (doubles points) and vice-captain from the XI
- Prefer players with `status == 'a'` (available). Flag any doubt.

## FPL SCORING (2026/27)
- Playing 1-59 min: +1 ; 60+ min: +2
- Goal: GK/DEF +6, MID +5, FWD +4  (note: GK goal +10)
- Assist: +3
- Clean sheet (60+ min): GK/DEF +4, MID +1
- GK: +1 per 3 saves; GK/DEF: -1 per 2 goals conceded
- Yellow -1, Red -3, OG -2, Pen miss -2, Pen save +5
- **Defensive Contribution (new)**: DEF +2 if CBIT >= 10 in a match; MID/FWD +2 if CBIT+tackles >= 12
- Bonus points (BPS): top 3 in a match get +3/+2/+1

## DATA (absolute paths — read these)
- `data/bootstrap.json` — official FPL API.
  `elements` = 563 players. Key fields: `id, web_name, team, element_type` (1=GK,2=DEF,3=MID,4=FWD),
  `now_cost, status, selected_by_percent, minutes, starts, points_per_game, total_points, form,
  goals_scored, assists, clean_sheets, goals_conceded, saves, bonus, bps, ict_index,
  expected_goals, expected_assists, expected_goals_conceded, expected_goals_per_90,
  expected_assists_per_90, expected_goals_conceded_per_90, clearances_blocks_interceptions,
  tackles, recoveries, influence, creativity, threat`.
  `teams` = 20 clubs (`id, short_name, strength_overall_home/away`).
  `events` = 38 gameweeks.
- `data/fixtures.json` — all 380 fixtures:
  `event` (GW), `team_h`, `team_a`, `team_h_difficulty`, `team_a_difficulty` (FDR 1=easy..5=hard).
- `data/projections.csv` — MY baseline EP model
  (cols: id,name,team,team_id,pos,etype,price,own,ppg,form,start_prob,status,n_fix,ep,ep_per_m).
  You may use it as a reference/benchmark but you should build YOUR OWN valuation per your technique.

## ENVIRONMENT WARNING
**numpy / scipy / pulp are NOT installed and pip install does not work.** You MUST implement in
**pure Python 3** (stdlib only: math, random, json, csv, itertools, statistics, collections).
Do not attempt to import numpy/scipy/pandas/pulp — it will fail. Implement your algorithm from scratch.

## HORIZON
Optimize for the **first 6 gameweeks (GW1-6)** unless your technique explicitly needs a different
horizon (if so, say why). Pre-season: last-season per-90 stats are the only prior available.

## WHAT TO RETURN (strict)
1. **TECHNIQUE**: name + 3-5 sentence explanation of the algorithm and WHY it suits FPL.
2. **THE SQUAD**: a markdown table of all 15 — pos, name, club, price, your valuation, XI-or-bench,
   captain marked. Plus formation, total spend, and per-club counts.
3. **CONSTRAINT SELF-CHECK**: explicitly verify 2/5/5/3, <=£100.0m, <=3 per club, valid XI shape.
   State PASS/FAIL for each. A FAIL means fix it before returning.
4. **KEY INSIGHT**: what does your method see that a naive mean-EP optimizer misses?
5. **WEAKNESS**: honest limitation of your approach.
6. Save your working script to `agents/<your_slug>.py`.
