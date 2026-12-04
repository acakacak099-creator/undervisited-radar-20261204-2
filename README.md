# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/acakacak099-creator/undervisited-radar-20261204-2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/acakacak099-creator/undervisited-radar-20261204-2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout".

`main.py` (Python 3.13, standard library only) reads one snapshot of Roblox
game records from `/input/<id>.in` and writes a ranked shortlist of at most 10
eligible game ids (under 25,000 visits) to `/output/<id>.out` — the games most
likely to pass 100,000 visits within the 30 days after the snapshot.

How it works:

- Per-game features from the 14 daily visit counts: recent level, growth over
  the game's active window and over the last 7 days, last-week vs first-week
  ratio, favorites share, session length, one-day-spike and variance penalties,
  the daily rate still needed to reach 100k, acceleration, and days since
  release.
- A logistic ranker fitted on the 12 public practice snapshots turns those
  features into a breakout probability per eligible game.
- A week gate outputs an empty list when the whole week looks like a
  no-breakout week (platform drifting down, few games growing).
- The pick count (0–10) is chosen by a greedy expected-score rule, so extra
  picks are only listed while they are expected to raise the score.

Deterministic: two runs on the same snapshot write byte-identical output.
Offline: no network access. Fast: well under the 2-second cap per test.
