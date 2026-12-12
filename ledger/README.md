# Season ledger — what was ACTUALLY played, and what it scored

`season.json` is the source of truth for MY real team each gameweek, as distinct from the
drafts the model proposed. Without this the model can never be validated: proposals are
cheap, realised points are the only feedback signal.

One record per gameweek:
  gw            : gameweek number
  draft_used    : which proposed draft was entered ("A"/"B"/"C"/"D"), or "custom"
  status        : "proposed" -> "confirmed" -> "scored"
  squad         : the 15 actually entered (xi/bench, captain, vice)
  transfers     : moves made that week, and any points hit
  chip          : chip played (wildcard / bboost / 3xc / freehit), if any
  points        : realised score, once known
  rank          : overall rank, once known
  model_ep      : what the model projected for that XI  <- the accuracy check
  notes         : anything worth remembering

Update it with `python3 model/ledger.py` (see --help).

## Where the real team lives

`season.json` has a top-level `team` block holding the links, so nobody has to ask again:

| | |
|---|---|
| **Live squad** | <https://fantasy.premierleague.com/en/my-team> |
| Points / history | `https://fantasy.premierleague.com/en/entry/{entry_id}/event/{gw}` |

`/my-team` is the only view of the **pre-deadline** squad — the team as currently set, including
transfers not yet made. It **requires the user's login**: `urllib` and `curl` get the logged-out
shell, not the team, so reading it means either the Playwright extension MCP (`.mcp.json`, the
same route as the UCL model — note it exposes every logged-in session in that browser) or the
user pasting a screenshot.

**`team.entry_id` is still null, and filling it is worth doing.** With the entry id, two public
endpoints need no login at all:

```
api/entry/{id}/event/{gw}/picks/   # exact 15, captain, vice, bench order, chip, bank
api/entry/{id}/history/            # points + overall rank per gw  (already wired below)
```

That turns ledger upkeep from transcription into a fetch, and removes the transcription errors
`LEARNINGS.md` #4a keeps warning about. The catch: `picks/` only serves **finished** gameweeks,
so it verifies the past — it can never show the squad before a deadline. Ask the user for the
number in their own `/entry/<id>/` URL, then:

```bash
python3 model/ledger.py score --gw <n> --entry-id <id>   # persists it into season.json
```
