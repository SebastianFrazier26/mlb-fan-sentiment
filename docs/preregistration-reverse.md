# Pre-registration: how fans react to performance (reverse-direction study)

Status: DRAFT (2026-12-17; owner rulings of 2026-12-20 and of 2026-12-21 folded in
2026-12-21). Not frozen, not approved. No confirmatory analysis may run.

This file fixes the confirmatory tests of the reverse-direction study before any backfilled
season's sentiment is looked at. The design it implements is
`docs/superpowers/specs/2026-11-23-reverse-direction-design.md`; where the two differ, this
file wins once frozen. It is written for the owner's standing decisions of 2026-11-23 (S1-S6,
three seasons, each replicating on its own). Points that still need the owner are marked
**OPEN** and collected in "Open points" at the end. The file cannot be frozen while any of
them is unresolved.

Freezing: the owner resolves the open points, the "Pinned inputs" section is completed, and
the status line above is replaced by `Status: FROZEN` with a UTC timestamp, in its own commit.
The study commands refuse every season other than 2026 unless given `--confirmatory`, and
refuse `--confirmatory` on 2026 (owner ruling 2026-12-21; this replaced a check for the frozen
marker in a file passed on the command line). That flag is used only after the freeze. A
confirmatory run also refuses analysis code (`src/`, `pyproject.toml`, `uv.lock`) that differs
from the checked-out commit, and every run records in its metadata file (`s1_meta.csv` ...
`s7_meta.csv`) the season read from the game logs' dates (a run stops if they are from another
year), `confirmatory`, `analysis_commit` and `analysis_dirty`.

## Why this exists

The 2026 study asked whether fan sentiment predicts next-week performance; the registered
test did not confirm it (`docs/results-2026-11.md`). The other direction is plainly there:
sentiment follows results. This study measures that reaction and asks whether fans react in
proportion to what a game says about a player's talent, and more to skill than to luck.
2026 has been looked at many times and is exploratory. The backfilled seasons are the test.

## Expected outcomes, stated up front

- **Fanbase ranking (S3): we expect no difference.** In 2026 the heterogeneity tests gave
  p = 0.84 (dL) and p = 0.95 (OI), and the power table below puts the chance of passing in
  all three seasons near zero unless fanbases differ far more than 2026 suggests. The ranking
  stays registered (owner decision 2026-12-20) so the question gets a clean answer, and
  "no detectable difference between fanbases" is the expected, publishable result.
- **Were the fans right? (A23): we expect no.** In 2026, first-half sentiment tracked
  first-half performance and said nothing about the second half once the first half is known.
- **Reaction (A1-A3) and team-sub hitter overreaction (A4): we expect them to replicate.**

## What has already been seen

Everything below was known when this draft was written. Nothing else was.

1. **All of 2026.** Analyses A1-A22 and the pre-game robustness run R7 were run on 2026
   (`data/league_v2/runs/2026-11-23-*`). The directions registered below come from those
   results.
2. **A post hoc 2026 check that was not on the analysis list** (2026-12-17): first-half
   mean sentiment per player-fanbase against second-half runs per exposure, split at July 1,
   units with at least 20 first-half mentions and at least 100 PA or 80 batters faced in each
   half. Team subs: r(sentiment, first-half performance) = +0.46 hitters, +0.36 pitchers;
   r(sentiment, second-half performance) = -0.03 [-0.16, +0.11] hitters, +0.02
   [-0.10, +0.12] pitchers (player-block bootstrap). It motivated A23. It was
   chosen after seeing 2026. The owner added it on 2026-12-20 as the secondary test A23.
3. **Alias-discovery samples of backfilled text (disclosed deviation, design item 3a).**
   One seeded draw per season, 2,000 comment bodies each, subreddit and body only:

   | Season | UTC time of draw | Seed | Returned | Frame (comments) | Source day files |
   |---|---|---|---|---|---|
   | 2025 | 2026-12-17T23:12:05Z | 20261217 | 2,000 | 10,593,407 | 6,468 |
   | 2024 | 2026-12-17T23:12:23Z | 20261217 | 2,000 | 8,824,825 | 6,468 |

   (Copied from `data/seasons/alias_review_log.jsonl`.) The review listed capitalised tokens
   that match no rostered name and read a short context window around the name-like ones.
   Whoever did this saw how fans in those seasons write, including praise and complaints in
   the snippets, but no sentiment score, no statistics, no comment time, author or id. The
   only output is 25 alias rows (`source=backfill_sample_2025` or `_2024`): 22 nicknames
   and 3 misspellings for 23 players, each resolving to one rostered player as written.
   Ambiguous candidates were left out. The samples were drawn and reviewed before either
   season was matched or scored. **No sample has been drawn for 2023** (its text is not
   collected yet); see O1.
4. **Collection and pipeline counts for 2024 and 2025** (allowed by design item 2): raw
   comments per subreddit-day, matched mentions, relevance-kept mentions, and the panel
   counts in "Counts" below. They were produced by `fansent qa-counts`, which builds the
   analysis panel from mention keys and the relevance flag and never opens `sentiment.csv`.
5. **2026 runs made on 2026-12-21, after the owner's rulings** (2026 only, exploratory):
   A23 as coded (`fansent accuracy`) and the robustness runs R2, R4, R5 and R6
   (`fansent react` switches), with results under "Robustness" below. The base S1 run was
   repeated with the new code and matched the 2026-11-23 run to every printed digit.
   Later the same day, after the owner's second rulings: R6 re-run with the alignment gate
   (2026 passes) and R3 run on a VADER-scored copy of 2026 (results under "Robustness").
6. **Not seen:** any backfilled sentiment score, any summary or plot of one, any join of
   backfilled sentiment to performance. `sentiment.csv` for 2024 and 2025 exists on disk
   (scored 2026-12-17 with the frozen models) and has only been hashed as bytes. The same
   holds for the VADER copies `sentiment_vader.csv` of 2024 and 2025 (written 2026-12-21 by
   `fansent score-vader`, whose progress lines carry counts and speed only). Neither the R6
   gate nor R3 has been run on a backfilled season: both join sentiment to performance, so
   they run with the confirmatory analysis of each season, after the freeze.
7. **2026 S1, S2 and S4 re-run at 999 draws** (2026-12-21, merged code `af85f43`, clean, 2026
   only, exploratory; accepted by `fansent homers`). Runs, under `data/league_v2/runs/`:
   `2026-12-21-react-999` (S1), `2026-12-21-skill-luck-999` (S2), `2026-12-21-homers` (S4).
   - S1: the bootstrap now gives 999-draw intervals. A4 OI, team subs: hitters 0.89
     [0.57, 1.23], pitchers 0.45 [0.19, 0.72]. A5 OI, r/baseball: hitters 1.08
     [0.18, 2.19], pitchers 0.96 [0.27, 2.02].
   - S2: dL is unchanged; the bootstrap SE and p are new. A6 hitters dL 0.066
     [-0.149, 0.238], p = 0.534, q = 0.534. A7 pitchers dL 0.332 [0.060, 0.402], p = 0.006,
     q = 0.012. p is now 2 (1 + c) / (n + 1). The earlier 199-draw run
     (`2026-11-23-skill-luck`, older p formula) reported A7 p = 0.015, q = 0.030; the new
     formula on those same 199 draws gives p = 0.020. A7's z (dL / SE) moves from 3.5 to 3.7.
   - S4: A12 and A13 are unchanged. A14 and A15 gaps are unchanged; with 999-draw inputs
     their z are -0.35 and -1.03 (A14) and 1.09 and 0.28 (A15), hitters and pitchers. None
     of the four is near significance.

## Data

- **Seasons.** Confirmatory: 2023, 2024, 2025 regular seasons, each on its own (owner
  decision 2026-11-23, confirmed 2026-12-20). On disk and scored: 2024 and 2025. **2023 is
  being collected:** the pull stopped when the machine shut down on 2026-11-27 (4 of 33
  subreddits done) and was restarted on 2026-12-21. See O1.
- **Windows** (MLB `seasons` endpoint): 2023-03-30 to 10-02, 2024-03-20 to 09-30,
  2025-03-18 to 09-28. Regular-season games only (`gameType` R).
- **Fanbases.** The 30 team fanbases (own-team rule by week from `player_teams.csv`;
  Athletics = r/OaklandAthletics + r/SacramentoAthletics, Mets = r/NewYorkMets + r/Mets)
  and r/baseball. Mapping: `src/fansent/team_subreddits.csv`, unchanged.
- **Mentions.** Arctic Shift comments and posts, matched by the private collector's league
  matcher with the alias list pinned below, relevance-filtered and scored by the frozen
  models. A mention counts when the relevance model keeps it.
- **Performance.** MLB Stats API game logs; Statcast plate-appearance rows for expected
  stats; weekly 40-man rosters; schedule first-pitch times (robustness only).
- **Excluded days.** Fixed from counts alone. 2024 and 2025: none. No subreddit has an
  empty day in 2025. In 2024 only r/SacramentoAthletics has empty days (102 of 196; the
  team had not moved and the forum had 341 comments all season); the Athletics fanbase is
  the two subreddits combined, so no fanbase-day is empty. 2023: the June 2023 Reddit
  protest days, per subreddit, to be listed from counts once 2023 is collected (O1).
- **Small forums, kept as they are.** Five 2024 subreddits are much smaller than in 2026
  (r/Mets 0.26x, r/whitesox 0.32x, r/redsox 0.40x, r/miamimarlins 0.42x, and
  r/SacramentoAthletics above). Day-level counts show no gaps: no empty days and at most 3
  days under a tenth of the forum's median day. Checked against the archive's own monthly
  comment counts (Arctic Shift `time_series`, 2026-12-21): for April to September 2024 the
  collected files hold exactly the archive's count in every one of these subreddits, and
  the archive shows the same small size in 2023 (table in O5). So nothing was missed in
  collection; the forums were small. An undercount inside the archive itself cannot be
  ruled out from the archive alone. Owner decision 2026-12-21: kept as they are (was O5;
  the archive table is under O5 in "Open points").

### Counts (2024, 2025; 2026 for reference)

| Count | 2024 | 2025 | 2026 |
|---|---|---|---|
| Raw comments collected (33 subreddits) | 8,919,224 | 10,746,288 | 10,829,601 |
| Matched mention rows (comments and posts) | 3,170,100 | 3,795,576 | 3,758,876 |
| Relevance-kept mentions | 2,994,392 | 3,596,486 | 3,559,854 |
| Kept mentions in the panel, team subs, hitting | 1,585,579 | 1,935,373 | 1,886,131 |
| Kept mentions in the panel, team subs, pitching | 857,380 | 1,050,237 | 1,055,490 |
| Kept mentions in the panel, r/baseball, hitting | 239,388 | 254,899 | 281,738 |
| Kept mentions in the panel, r/baseball, pitching | 124,085 | 125,160 | 138,398 |
| Player-days, team subs, hitting | 82,927 | 84,788 | 83,790 |
| Player-days, team subs, pitching | 74,817 | 77,929 | 76,004 |
| Player-days, r/baseball, hitting | 38,293 | 41,233 | 43,637 |
| Player-days, r/baseball, pitching | 30,140 | 29,663 | 30,816 |
| Player-weeks, team subs, hitting | 15,413 | 15,056 | 14,802 |
| Player-weeks, team subs, pitching | 17,921 | 18,003 | 17,389 |
| Units (player x fanbase), team subs, hitting | 787 | 803 | 791 |
| Units (player x fanbase), team subs, pitching | 1,046 | 1,056 | 1,045 |
| S4 pairs, hitting | 8,468 | 8,713 | 9,140 |
| S4 pairs, pitching | 6,544 | 6,550 | 6,848 |
| Trade events (S6) | 235 | 251 | 244 |
| Team fanbases with data | 30 | 30 | 30 |
| Fewest kept mentions in a team fanbase | 6,035 | 7,352 | 8,006 |
| Median kept mentions per team fanbase | 68,334 | 61,029 | 81,002 |
| Fewest player-days in a team fanbase | 2,136 | 2,131 | 2,264 |

## Pinned inputs

| Input | Pin |
|---|---|
| Sentiment classifier | `models/clf_big.npz`, md5 `ef341169262465dee55838ec0c4c0b64` (trained 2026-11-16, unchanged) |
| Relevance model | `models/relevance_league_weekly2.npz`, md5 `8d592411a032dccbc65b5a38274bad34`, threshold 0.7478 (unchanged) |
| Alias list | private collector `aliases.csv`, 78 rows, sha256 `367d9d88682082dab42dd1820ee44f1bfafc87e3f37149574f40381851306410` |
| Matcher | private collector commit `3ac6087` (matching code as of `5f384a8`) |
| Scoring code | this repo, `sentiment.py` and `classifier/` unchanged since `de21c31` |
| Analysis code | this repo, commit **to be filled at freeze**; each confirmatory run records it as `analysis_commit` |
| R3 comparison scorer | `vaderSentiment` 3.3.2 (pinned in `pyproject.toml`; lexicon as shipped, no baseball overlay), compound of the comment body, applied by `fansent score-vader` to exactly the relevance-kept rows of `sentiment.csv` |
| Bootstrap and permutation | B = 999 for every bootstrap and permutation, seed 0 (owner decision 2026-12-20; the code default since 2026-12-21; see D1). A draw whose resample cannot be fitted (NaN) is left out of the interval and counted beside it (`boot_dropped`, since 2026-12-21) |

Data manifest (bytes, newline count and sha256 of each file; `fansent qa-counts --manifest`):

| Season | File | Bytes | Lines | sha256 |
|---|---|---|---|---|
| 2024 | `texts.csv` | 757,387,484 | 3,170,101 | `bd7f8fedf477365c8ef81317105d011e978e32e4f1aead1955ec040ad9762468` |
| 2024 | `reddit_attribution.csv` | 117,528,056 | 3,170,101 | `c2eee83999b67184a1716060a41ff28c9618298fed945067bcf5270396dd804a` |
| 2024 | `parent_texts.csv` | 80,658,725 | 835,042 | `ae807761021b78cc33ff772c95ec83063d20d8a42c63b20162bfd368b00ab08b` |
| 2024 | `relevance.csv` | 78,900,247 | 3,170,101 | `ba24656a23898312de025ca98af0f35ad36a661541df5a2378e0c555759252cf` |
| 2024 | `sentiment.csv` | 216,230,077 | 2,994,393 | `859f23c9fd0bfa5580dd6824183fb962595f33e691c349dedaf50ab19b78fcbb` |
| 2024 | `sentiment_vader.csv` (R3) | 213,180,722 | 2,994,393 | `374aad4c2c173d2ca0f665234ada4f3864c9a3ec1993c13e5ba09627aca504fc` |
| 2024 | `players.csv` | 101,696 | 1,595 | `0fe0914992af8c0381323540996600dd166480ff987c2263d5e1bed2cbd02134` |
| 2024 | `player_teams.csv` | 873,961 | 37,998 | `216e7050fc187ebe8702e5ca5b48cf10d8fc5b54287d0842cf967e80364305db` |
| 2024 | `teams.csv` | 806 | 31 | `c18e90c04346216180d8fe58df05685fe896a0e628e686371f5101595eeeaa51` |
| 2024 | `schedule.csv` | 126,538 | 2,433 | `075d204826cbb229d43eddebcfdc3d51dd3f0eab621596480528efe14ae20888` |
| 2024 | `statcast_pa.csv` | 18,164,857 | 182,766 | `71b1faf8726f05cb4926bcdfd9d93d9e27d64afec3c6ed426aa8d360e6cddf95` |
| 2024 | `savant_oaa_monthly.csv` | 182,545 | 2,330 | `70d0d0aff6826198be6ae46355e6ab92df33825b489a1fb335e09a0b7a38a1b6` |
| 2025 | `texts.csv` | 903,175,897 | 3,795,577 | `8bddce33c27ecabda6a3d23561329c855e9cfb4b4ffe9fb46982676404af0d3d` |
| 2025 | `reddit_attribution.csv` | 140,580,144 | 3,795,577 | `a366c58850268dafbaaa44c7910b0c3db4b3339e858e57af1e9038807881746a` |
| 2025 | `parent_texts.csv` | 92,803,561 | 945,071 | `6b518a0ffefbe7dcb514ad348d327ed9eca05eeb9b561e703c4cffaa20eb3f30` |
| 2025 | `relevance.csv` | 94,468,328 | 3,795,577 | `be9b055c104f87fdd608addc302fac9df61305950480511d7697d4e3d977b08d` |
| 2025 | `sentiment.csv` | 259,613,485 | 3,596,487 | `dffb386d6d80aec789b6bc65f15b69c2e8f7fdc25e9d0acd6a63547014a69cef` |
| 2025 | `sentiment_vader.csv` (R3) | 255,905,763 | 3,596,487 | `ee529908bd160645e136990176e9a4c89dde5c982e3eee14e09a4835991ac8a7` |
| 2025 | `players.csv` | 102,152 | 1,602 | `5680aebb34b0dbd065e02ad00e4bef30e3e070770aacbd4d8f9eb8a7b559ab36` |
| 2025 | `player_teams.csv` | 842,451 | 36,628 | `b0616ba3169bef470157242ee395f368feab9847f00e486f31032d7f914237ff` |
| 2025 | `teams.csv` | 798 | 31 | `4bd3579df7a84193b0c2e0e8de21edd0730976c8d00d5186c82ea3048e7965d7` |
| 2025 | `schedule.csv` | 126,642 | 2,435 | `30b7c57286ef1f04c368a346f7e06fb3105293a6a296b2606207ca8ae624a40a` |
| 2025 | `statcast_pa.csv` | 18,231,047 | 183,246 | `9b8741cd4dcfa58e70327c8cc2375771732246ec7b10d858845605ff75afe3e4` |
| 2025 | `savant_oaa_monthly.csv` | 185,032 | 2,362 | `aba10f9bdd7d95601a946fd88f3d9c5ad0f803fd6755a18f4cdac97c18b88a4b` |

The 2023 rows are added when that season exists. If 2023 needs a third alias sample, the
alias list pin changes and 2024 and 2025 are re-matched and re-scored with the final list
before freezing, so all three seasons use one list (O1).

## Tests

Notation and models are those of the design spec and the code at the pinned commit:
within-unit weighted least squares (unit = fanbase x player, weights = mentions), standard
errors clustered by player (CR1, small-sample factor G/(G-1) (n-1)/(n-k) with k counting the
absorbed unit fixed effects; the cautious form, kept by owner ruling 2026-12-21), player-block
bootstrap for ratio statistics. The S2
tests (A6, A7) use the two-sided bootstrap p = 2 (1 + c) / (n + 1), capped at 1, where n is
the number of usable draws and c the smaller of the counts of draws at or below zero and at
or above zero (owner ruling 2026-12-21). Fan-day
cutoff 05:00 local. Daily lags 0-7, weekly lags 0-3. Every test is two-sided at the level
below. "Direction" is the sign seen in 2026; a test only counts as passed in a season if it
rejects **with that sign**. Tests with no direction pass on rejection alone, and count as
confirmed only if the sign is the same in every season.

| Family | ID | Test | Statistic | 2026 estimate (z) | Direction |
|---|---|---|---|---|---|
| F1 reaction | A1 | S1a daily, hitters, team subs | b_0; B_7 | 0.046 (36.1); 0.103 (29.5) | + |
| F1 | A2 | S1a daily, pitchers, team subs | b_0; B_7 | 0.049 (37.5); 0.137 (24.0) | + |
| F1 | A3 | S1b weekly, hitters and pitchers | B_3 | 0.026 (17.6); 0.049 (22.3) | + |
| F1 | A4 | S1c overreaction, team subs, hitters and pitchers (team-won control) | B_s | OI 0.89 (5.4); 0.45 (3.5) | + |
| F1 | A5 | S1c overreaction, r/baseball, hitters and pitchers | B_s | OI 1.08 (2.6); 0.96 (2.8) | + |
| F1s | A4u, A5u | A4, A5 without the team-won control (secondary) | B_s | 5.9; 4.7; 2.5; 3.3 | + |
| F2 skill/luck | A6 | S2 luck overweight, hitters | dL | 0.07 (0.6) | none |
| F2 | A7 | S2 luck overweight, pitchers | dL | 0.33 (3.7) | + |
| F3 fanbases | A9 | S3 heterogeneity of OI_k | permutation p | p = 0.95 | n/a |
| F3 | A10 | S3 heterogeneity of dL_k | permutation p | p = 0.84 | n/a |
| F4 homers | A12 | S4 level gap (team - r/baseball), hitters; pitchers | mean gap | -0.016 (-4.0); -0.023 (-6.3) | - |
| F4 | A13 | S4 reaction gap, hitters; pitchers | slope gap | 0.012 (4.2); 0.021 (4.7) | + |
| F4 | A14 | S4 overreaction gap, hitters; pitchers | OI gap | -0.19 (-0.4); -0.51 (-1.0) | none |
| F4 | A15 | S4 luck gap, hitters; pitchers | dL gap | 0.20 (1.1); 0.04 (0.3) | none |
| F5 context | A16 | S5 x team won, hitters; pitchers | interaction | 0.007 (3.0); 0.034 (8.9) | + |
| F5 | A17 | S5 x team win%, hitters; pitchers | interaction | 0.001 (0.8); 0.007 (4.1) | none; + |
| F5 | A18 | S5 x new to team, hitters; pitchers | interaction | 0.012 (2.2); 0.006 (1.1) | none |
| F5 | A19 | S5 x rookie, hitters; pitchers | interaction | -0.014 (-3.3); -0.000 (-0.1) | -; none |
| F6 trades | A21 | S6 honeymoon gap | gap | 0.024 (2.7) | + |
| F6 | A22 | S6 early-slope gap | gap | -0.015 (-5.1) | - |
| F7 fans right (secondary) | A23 | "Were the fans right?", team subs, hitters; pitchers | partial slope | -0.0046 (-1.9); -0.0028 (-1.2) | none |

Each row with two groups is two tests. A1 and A2 each contribute two tests (b_0 and B_7).
Family sizes: F1 10, F1s 4, F2 2, F3 2, F4 8, F5 8, F6 2, F7 2.

**A23, were the fans right?** (secondary, owner decision 2026-12-20; chosen after seeing
2026, so it is labelled secondary in every report and is its own family, which never rescues
or sinks F1-F6). Per season, team subs, one unit per fanbase x player. Split at July 1.
Units need at least 20 kept first-half mentions and at least 100 PA (hitters) or 80 batters
faced (pitchers) in each half. y1, y2 = runs above average per PA or batter faced in each
half (the S1 game values); s1 = first-half mean sentiment, z-scored within the group. The
statistic is the OLS slope of y2 on z(s1) with y1 as a control, CR1 standard errors by
player; positive means first-half sentiment knew something about the second half that the
first-half numbers did not. Reported beside it, as description: the partial correlation
and r(s1, y1), r(s1, y2), each with a 999-draw player-block bootstrap interval.
`fansent accuracy`. In 2026: hitters partial r -0.11 [-0.22, +0.00], r(s1, y1) +0.46,
r(s1, y2) -0.03 (279 units); pitchers partial r -0.07 [-0.18, +0.05], +0.36, +0.02 (318).
No direction is registered; at these 2026 values the chance of a same-signed rejection in
all three seasons is small, and "fans saw nothing beyond the numbers" is the expected
result.

The component slopes (A8) and the shrunk per-fanbase indices, ranks and tiers (A11) are run
and reported as description, as are the robustness runs. They carry no confirmatory weight
except that R6 is also the alignment gate (decision rule 4).

### Robustness (S1, every season, description only)

All are switches on `fansent react`, built 2026-12-21 (R1 and R7 earlier):

| ID | What changes | Switch |
|---|---|---|
| R1 | fan-day starts at 04:00 or 06:00 local | `--cutoff-hour 4`, `--cutoff-hour 6` |
| R2 | explicit mentions only (reply-inherited dropped) | `--explicit-only` |
| R3 | VADER instead of the classifier | `--sentiment-file <VADER-scored file>` |
| R4 | xwRAA (Statcast expected runs) instead of wRAA as the game value; player-games with no Statcast row dropped | `--value xwraa` |
| R5 | fan-days with at least 2 or 5 mentions | `--min-mentions 2`, `--min-mentions 5` |
| R6 | lead placebo: the next fan-day's game added to S1a; its slope must be about 0. Also the alignment gate (decision rule 4) | `--lead-placebo` |
| R7 | comments before the team's first pitch that fan-day dropped | `--drop-pregame` |

2026 results (run 2026-12-21, no bootstrap; base: A1 hitting b_0 0.046 (z 36.1), A4 OI
0.89 / 0.45):

| Run | A1 hit b_0 (z) | A2 pitch b_0 (z) | A3 hit; pitch B_3 (z) | A4 OI hit; pitch (z of B_s) | A5 OI hit; pitch (z) |
|---|---|---|---|---|---|
| base | 0.046 (36.1) | 0.049 (37.5) | 17.6; 22.3 | 0.89 (5.4); 0.45 (3.5) | 1.08 (2.6); 0.96 (2.8) |
| R2 explicit only | 0.054 (37.1) | 0.059 (40.9) | 17.3; 22.4 | 0.95 (5.8); 0.51 (4.1) | 1.00 (2.3); 0.94 (2.6) |
| R4 xwRAA | 0.037 (25.8) | 0.044 (29.4) | 12.8; 16.7 | 1.11 (8.3); 0.42 (2.4) | 1.04 (3.6); 0.85 (2.1) |
| R5 min 2 mentions | 0.046 (36.0) | 0.049 (37.4) | 17.6; 22.1 | 0.89 (5.4); 0.46 (3.5) | 1.19 (2.7); 1.06 (2.6) |
| R5 min 5 mentions | 0.046 (35.7) | 0.049 (36.9) | 17.3; 21.4 | 0.91 (5.5); 0.46 (3.3) | 1.84 (3.1); 0.81 (1.9) |
| R3 VADER | 0.013 (17.2) | 0.030 (30.0) | 15.0; 18.1 | 0.99 (3.7); 0.87 (4.1) | 2.75 (2.5); 0.47 (0.7) |

R6 lead slope, 2026: hitters -0.0013 (z -1.9, p 0.063), pitchers -0.0013 (z -0.9, p 0.34),
against b_0 of 0.046 and 0.049: under 3% of the same-day reaction. **2026 passes the
alignment gate** (decision rule 4) in both groups: neither lead slope is significant, and
neither is above 10% of b_0. Run `data/league_v2/runs/2026-12-21-react-r6-gate`. 2024, 2025
and 2023: not run (see "What has already been seen", item 6); the gate is evaluated in each
season's confirmatory run.

R3 (run 2026-12-21, `data/league_v2/runs/2026-12-21-react-r3-vader`): plain VADER, which
is not target-aware, gives a smaller same-day reaction (b_0 about a quarter of the
classifier's for hitters, 0.6 for pitchers) with the same sign and z of 17 to 30, so the
reaction finding (A1-A3) does not depend on the classifier. Team-sub overreaction (A4) also
holds: OI 0.99 (hitters) and 0.87 (pitchers), B_s z 3.7 and 4.1. The r/baseball OI (A5) is
not stable across scorers: hitters 2.75 (z 2.5), pitchers 0.47 (z 0.7, the classifier gave
z 2.8). The power table already puts A5 below 0.5 for three seasons; R3 is one more reason
to read an A5 result cautiously. Uncontrolled OI (A4u; A5u), VADER: 0.93 (4.2), 0.86 (5.1);
2.26 (2.7), 0.56 (1.2).

## Decision rules

1. **Within a season.** Benjamini-Hochberg within each family at q < 0.05; Holm reported
   beside it. F1s is its own family and never rescues or sinks F1. A test whose p-value
   cannot be computed stays in its family, which keeps its planned size, and is scored as
   p = 1, so it can never be significant and never makes the others easier to pass (owner
   ruling 2026-12-21). The number of such tests is written beside the q-values
   (`tests_untestable`).
2. **Across seasons (owner decision Q1).** A claim is **confirmed** only if its test passes
   rule 1, with the registered direction, in 2023 and in 2024 and in 2025 separately. There
   is no pooled test. A pooled three-season estimate may be shown as description. **OPEN
   O1:** this rule cannot be evaluated until 2023 exists.
3. **Everything is reported** whichever way it comes out, season by season. "Not confirmed"
   means "not shown", not "absent"; the power table says how likely a true effect was to
   pass.
4. **Alignment gate (R6; owner decision 2026-12-21).** In each season, for hitters and
   for pitchers in team subs, the lead slope b_-1 of the R6 run is compared with the same
   group's same-day reaction b_0 from the registered S1a fit. A group fails if b_-1 rejects
   zero at 0.05 (two-sided, CR1) **and** |b_-1| > 0.10 |b_0|. A season fails alignment if
   either group fails. A season that fails is reported in full, with its S1 results marked
   "failed alignment"; they do not count toward confirmation under rule 2. If a group's
   lead test cannot be computed (its SE is 0 or not finite, or the lead or b_0 is not
   finite) the gate is **undefined** for that group, and the season is undefined unless the
   other group fails. An undefined season counts as not passed, like a failed one (owner
   ruling 2026-12-21, O8). Code: `fansent react --lead-placebo` (`reaction.alignment_gate`;
   the season's `alignment` and `alignment_passed` in `s1_meta.csv` and on every S1 row of
   `s1_results.csv`, the row's own group result in `group_gate`). With b_0 = 0 any
   significant lead fails.
   Agent reading, for the owner to correct: the comparison is in absolute
   size, so a large significant negative lead fails too; "failed alignment" applies to the
   S1 tests (F1, F1s) that are built on the fan-day panel.
5. **One run.** Each season is analysed once with the pinned code and inputs. A rerun is
   allowed only for a crash or a bug that makes the output wrong on its face; the reason,
   both outputs and the diff are published.

## What may be published

- Any confirmed claim, with all three seasons' estimates.
- For S3 (design, "Publishable fanbase claims", unchanged): a ranking, tier or named
  per-fanbase value only if the heterogeneity test for that index rejects in every season;
  the knows-ball score `C_k = -(2 z(dL_k) + z(OI_k)) / 3` only if the dL test does; a tier
  only for fanbases in the same tier in every season; fanbases with split-half reliability
  under 0.3 are not ranked. Otherwise the statement is "no detectable difference between
  fanbases", with the posterior of omega as the upper bound.
- 2026-only fanbase rankings are never published as findings.
- Only aggregate numbers. No comment text, ids or usernames.

## Power

Method: each 2026 z is taken as the expected z in a season with the same amount of data and
scaled by the square root of the season's count ratio to 2026 (the count that carries the
test: player-days for daily models, player-weeks for weekly ones, matched pairs for S4,
trade events for S6). Power in one season is P(z > 1.96) in the registered direction; BH is
ignored, which flatters power slightly. Shown at the 2026 effect size and at 0.75x and 0.5x,
because first-look estimates run large. Counts only; computed by `fansent repl-power`.

| Test | 2026 z | Count ratio 2024 / 2025 | One season 2024 / 2025 | Both (1.0x) | Both (0.75x) | Both (0.5x) | Three, if 2023 were like the weaker (1.0x / 0.75x / 0.5x) |
|---|---|---|---|---|---|---|---|
| A1 hitting B_7 | 29.5 | 0.99 / 1.01 | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 / 1.00 |
| A1 hitting b_0 | 36.1 | 0.99 / 1.01 | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 / 1.00 |
| A2 pitching B_7 | 24.0 | 0.98 / 1.03 | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 / 1.00 |
| A2 pitching b_0 | 37.5 | 0.98 / 1.03 | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 / 1.00 |
| A3 hitting B_3 | 17.6 | 1.04 / 1.02 | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 / 1.00 |
| A3 pitching B_3 | 22.3 | 1.03 / 1.04 | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 / 1.00 |
| A4 team subs hitting OI | 5.4 | 0.99 / 1.01 | 1.00 / 1.00 | 1.00 | 0.97 | 0.60 | 1.00 / 0.95 / 0.47 |
| A4 team subs pitching OI | 3.5 | 0.98 / 1.03 | 0.94 / 0.94 | 0.88 | 0.56 | 0.18 | 0.83 / 0.42 / 0.07 |
| A4u team subs, no win control hitting OI | 5.9 | 0.99 / 1.01 | 1.00 / 1.00 | 1.00 | 0.99 | 0.70 | 1.00 / 0.98 / 0.58 |
| A4u team subs, no win control pitching OI | 4.8 | 0.98 / 1.03 | 1.00 / 1.00 | 0.99 | 0.90 | 0.44 | 0.99 / 0.84 / 0.29 |
| A5 r/baseball hitting OI | 2.6 | 0.88 / 0.94 | 0.67 / 0.70 | 0.47 | 0.20 | 0.05 | 0.31 / 0.09 / 0.01 |
| A5 r/baseball pitching OI | 2.8 | 0.98 / 0.96 | 0.79 / 0.78 | 0.62 | 0.29 | 0.08 | 0.48 / 0.16 / 0.02 |
| A5u r/baseball, no win control hitting OI | 2.5 | 0.88 / 0.94 | 0.64 / 0.67 | 0.43 | 0.18 | 0.05 | 0.28 / 0.08 / 0.01 |
| A5u r/baseball, no win control pitching OI | 3.3 | 0.98 / 0.96 | 0.91 / 0.90 | 0.82 | 0.48 | 0.14 | 0.74 / 0.33 / 0.05 |
| A6 hitting | 0.6 | 1.04 / 1.02 | 0.09 / 0.09 | 0.01 | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 |
| A7 pitching | 3.5 | 1.03 / 1.04 | 0.94 / 0.94 | 0.89 | 0.57 | 0.18 | 0.83 / 0.43 / 0.08 |
| A12 hitters | -4.0 | 0.93 / 0.95 | 0.97 / 0.97 | 0.95 | 0.69 | 0.24 | 0.92 / 0.57 / 0.12 |
| A12 pitchers | -6.3 | 0.96 / 0.96 | 1.00 / 1.00 | 1.00 | 0.99 | 0.75 | 1.00 / 0.99 / 0.66 |
| A13 hitters | 4.2 | 0.93 / 0.95 | 0.98 / 0.98 | 0.96 | 0.73 | 0.27 | 0.94 / 0.62 / 0.14 |
| A13 pitchers | 4.7 | 0.96 / 0.96 | 1.00 / 1.00 | 0.99 | 0.86 | 0.40 | 0.99 / 0.80 / 0.25 |
| A14 hitters | -0.3 | 0.93 / 0.95 | 0.05 / 0.05 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 |
| A14 pitchers | -1.0 | 0.96 / 0.96 | 0.17 / 0.17 | 0.03 | 0.01 | 0.01 | 0.00 / 0.00 / 0.00 |
| A15 hitters | 1.0 | 0.93 / 0.95 | 0.17 / 0.17 | 0.03 | 0.01 | 0.01 | 0.00 / 0.00 / 0.00 |
| A15 pitchers | 0.3 | 0.96 / 0.96 | 0.04 / 0.04 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 |
| A16 hitting won | 3.0 | 0.99 / 1.01 | 0.85 / 0.86 | 0.74 | 0.39 | 0.11 | 0.63 / 0.24 / 0.04 |
| A16 pitching won | 8.9 | 0.98 / 1.03 | 1.00 / 1.00 | 1.00 | 1.00 | 0.99 | 1.00 / 1.00 / 0.98 |
| A17 hitting winpct_z | 0.8 | 0.99 / 1.01 | 0.13 / 0.13 | 0.02 | 0.01 | 0.00 | 0.00 / 0.00 / 0.00 |
| A17 pitching winpct_z | 4.1 | 0.98 / 1.03 | 0.98 / 0.99 | 0.97 | 0.75 | 0.29 | 0.95 / 0.65 / 0.15 |
| A18 hitting new_to_team | 2.2 | 0.99 / 1.01 | 0.58 / 0.59 | 0.34 | 0.14 | 0.04 | 0.20 / 0.05 / 0.01 |
| A18 pitching new_to_team | 1.1 | 0.98 / 1.03 | 0.19 / 0.19 | 0.04 | 0.02 | 0.01 | 0.01 / 0.00 / 0.00 |
| A19 hitting rookie | -3.3 | 0.99 / 1.01 | 0.91 / 0.91 | 0.83 | 0.49 | 0.14 | 0.76 / 0.34 / 0.05 |
| A19 pitching rookie | -0.1 | 0.98 / 1.03 | 0.03 / 0.03 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 / 0.00 |
| A21 | 2.7 | 0.96 / 1.03 | 0.75 / 0.78 | 0.58 | 0.27 | 0.07 | 0.43 / 0.14 / 0.02 |
| A22 | -5.1 | 0.96 / 1.03 | 1.00 / 1.00 | 1.00 | 0.93 | 0.51 | 1.00 / 0.90 / 0.36 |

S3 heterogeneity tests (`fanbase_rank.het_power`; the 2026 bootstrap SE of each fanbase scaled
by its count ratio; true fanbase values spread as normal quantiles with SD omega, averaged
over 20 assignments):

| Index | omega (x median 2026 SE) | Median SE 2024 / 2025 | One season 2024 / 2025 | Both | Three, if 2023 were like the weaker |
|---|---|---|---|---|---|
| dL | 0.5x | 0.077 / 0.076 | 0.23 / 0.23 | 0.05 | 0.01 |
| dL | 1.0x | 0.077 / 0.076 | 0.90 / 0.90 | 0.81 | 0.73 |
| dL | 1.5x | 0.077 / 0.076 | 1.00 / 1.00 | 1.00 | 1.00 |
| OI | 0.5x | 0.514 / 0.514 | 0.10 / 0.11 | 0.01 | 0.00 |
| OI | 1.0x | 0.514 / 0.514 | 0.40 / 0.50 | 0.20 | 0.08 |
| OI | 1.5x | 0.514 / 0.514 | 0.93 / 0.97 | 0.90 | 0.84 |

The A7, A14 and A15 rows were computed from the 199-draw z values (A7 3.5). The 999-draw
re-run (item 7 of "What has already been seen") gives A7 z = 3.7, so its row is slightly
conservative; the table has not been recomputed.

Reading:

- 2024 and 2025 are about the size of 2026 where it matters (player-day ratios 0.98-1.03
  in team subs, 0.88-0.98 in r/baseball), so the picture is the design's: reaction (A1-A3)
  and hitter overreaction in team subs (A4) will very likely replicate if real; tests near
  z = 3.5 in 2026 (A4 pitchers, A7) have about 0.88 power for two seasons at the 2026 effect
  size and under 0.6 if the true effect is three quarters of it; A6, A14, A15 and the weak
  S5 rows are untestable.
- The last column is not a forecast of 2023. It multiplies in a third season as good as the
  weaker of the two on disk. The only 2023 evidence is raw volume in the two subreddits that
  finished collecting (r/Dodgers and r/NYYankees: 0.74x of their 2024 comments), which
  suggests 2023 is smaller, so that column is probably optimistic.
- S3: unless fanbases differ by about 1.5 per-fanbase standard errors, the heterogeneity
  tests will not pass in every season. In 2026 the pooled model put omega for dL at about
  0.4 standard errors. The expected S3 outcome remains "no detectable difference".
- The S3 rows come from a local script around `het_power`, not yet from `fansent
  repl-power`; it should be folded into the command before freezing so the table can be
  regenerated with 2023.

## Deviations from the design spec

- **D1. Bootstrap size.** The spec says B = 999; the 2026 exploratory runs used the old code
  default of 199 for the bootstrap (permutations were 999). Owner decision 2026-12-20: 999
  everywhere. Since 2026-12-21 every reverse-study command defaults to 999, and 2026 S1, S2
  and S4 were re-run at 999 (item 7 of "What has already been seen").
- **D5. A23 added after seeing 2026** (owner decision 2026-12-20), as a secondary family.
- **D2. Alias sample** (design item 3a), described in "What has already been seen".
- **D3. Power basis.** The spec's table took each backfill season to be the size of 2026;
  this one uses the real counts for 2024 and 2025.
- **D4. Carried over from the 2026 code, unchanged:** week components in S2 are not
  EB-shrunk (exposure floors of 10 PA / 12 batters faced instead); S5 has no games-back
  interaction; the S1c test of OI = 0 is the CR1 test of B_s = 0.

## Known limits

- The classifier and relevance model were trained on 2026 text and are applied unchanged. There are no hand labels for 2023-2025, so their accuracy on
  those seasons is unknown. A classifier that is merely noisier there lowers power; one
  whose errors depend on the player's recent results would bias the reaction estimates.
  Ratio statistics (OI, dL) cancel a per-fanbase scale factor but not that.
- The alias list is thin outside the Cubs and Red Sox (78 rows league-wide), in every
  season including 2026. Nickname-only mentions of most players are missed.
- Sentiment partly measures enjoyment of a good game. The team-won control removes some of
  that, not all; B_s > 0 is not by itself irrational.
- Rosters, forum sizes and the fans themselves overlap across seasons, so the three seasons
  are not fully independent replications.

## Open points (owner)

Resolved 2026-12-20: three seasons stay (was O2); B = 999 (D1); A23 added as a secondary
test (was O3); the S3 ranking stays, with "no difference" stated as the expectation (was O4).
Resolved 2026-12-21: O5 and O6 (below, kept for the record).

- **O1. 2023 is not collected yet.** Restarted 2026-12-21 (about two days). Then: a 2023
  alias sample, matching and scoring, the protest-day exclusion list, and the 2023 rows of
  the counts, power and manifest tables. If the 2023 sample adds aliases, 2024 and 2025 are
  re-matched and re-scored with the final list. Until then this file cannot be frozen.
- **O5 (closed 2026-12-21, owner: keep them as they are). Small 2024 forums.** Archive monthly totals (Arctic Shift `time_series`, comments,
  April 1 to September 30; fetched 2026-12-21) against what was collected:

  | Subreddit | Collected 2024 | Archive 2024 | Archive 2023 | Archive 2025 | Archive 2026 |
  |---|---|---|---|---|---|
  | r/Mets | 35,422 | 35,422 | 26,099 | 145,013 | 141,588 |
  | r/whitesox | 100,080 | 100,080 | 140,910 | 89,019 | 337,227 |
  | r/redsox | 204,770 | 204,770 | 257,233 | 503,330 | 553,122 |
  | r/miamimarlins | 24,237 | 24,237 | 53,376 | 40,493 | 62,217 |
  | r/SacramentoAthletics | 341 | 341 | 0 | 22,994 | 19,154 |

  Collected equals archive in every month. The forums were small in 2024 by the archive's
  own count, and 2023 looks similar. Kept as they are; an undercount inside the archive
  itself cannot be ruled out.
- **O6 (closed 2026-12-21, owner).** (a) R6 is the alignment gate, decision rule 4.
  (b) R3 runs: VADER copies exist for 2026, 2025 and 2024 (about 3 minutes per season on
  one core). 2023 gets one after it is matched and scored:
  `uv run fansent --data-dir data/seasons/2023 score-vader`.
- **O7. Public timestamp.** Pushing the freeze commit gives it one; held by the owner
  (design Q6).
- **O8 (closed 2026-12-21, owner: follow the recommendation). Undefined alignment gate.**
  When the R6 lead test cannot be computed in a group, the gate is "undefined" and the
  season counts as not passed (decision rule 4).

## Anything not specified here

Any analysis not listed above is exploratory and will be labeled as such.
