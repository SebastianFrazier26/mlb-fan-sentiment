# fansent — agent guide

Public repo (Apache-2.0). Fan sentiment vs. MLB player performance — "are the fans
always right?" Read `AGENTS.md` (repo rules) and `.agent/CONTINUITY.md` (decisions,
progress; read at session start, update on meaningful deltas).

## Commands

- Install: `uv sync` (or `make setup`)
- Test: `uv run pytest` (or `make test`)
- Lint/format: `uv run ruff check .` and `uv run ruff format --check .` (`make check` = lint + test)
- Run: `uv run fansent {rosters,stats,score,correlate} ...` — see README for the pipeline
- Audit (as CI does): `uv export --locked --format requirements.txt --no-dev --no-emit-project -o requirements.txt && uvx pip-audit@2.10.1 -r requirements.txt --disable-pip --require-hashes`

## Layout

- `src/fansent/cli.py` — argparse entry point `fansent`
- `src/fansent/rosters.py`, `stats.py` — MLB Stats API -> `players.csv`, weekly `stats.csv`
- `src/fansent/sentiment.py` — VADER over `texts.csv` -> `sentiment.csv`; `fansent score-vader` = plain-VADER copy of the kept rows (`sentiment_vader.csv`, input of R3)
- `src/fansent/classifier/` — from-scratch target-aware sentiment classifier, lexicon overlay, eval harness (`clf-eval`, `clf-train`, `score --scorer`)
- `src/fansent/analyze.py` — legacy lagged partial correlations (`correlate --method partial`)
- `src/fansent/panel.py`, `composite.py`, `inference.py`, `multitest.py`, `correlate.py` — panel builder, composite index, fit + permutation null (Freedman-Lane default, `--null shuffle` legacy; centered two-sided p; `--estimator mundlak` = opt-in within-player estimand, adds `beta_between`; default `pooled` is the registered one and `confirm` never uses mundlak without a new pre-registration), BH/Holm, `correlate` orchestration
- `src/fansent/confirm.py` — `fansent confirm`: the pre-registered confirmatory test (`docs/preregistration.md`), spec hard-coded (registered shuffle null; Freedman-Lane only as supplementary fields); never run on league data for exploration
- `src/fansent/hierarchical.py` — Gibbs-sampled hierarchical model (`fit` -> `FitResult`); `diagnostics.py` (split-R-hat, bulk ESS); `model_data.py` (panel -> arrays)
- `src/fansent/power.py` — `fansent power`: simulated power curves and MDE of the fanbase test
- `src/fansent/daypanel.py`, `reaction.py` — reverse-direction study (spec `docs/superpowers/specs/2026-11-23-reverse-direction-design.md`): fan-day panel with local-time alignment (`team_timezones.csv`), per-game runs-above-average, EB talent update/surprise; `fansent react` = S1 distributed lags + overreaction index; robustness R1-R7 are its switches (`reaction.Variant`); R6 is also the alignment gate (`alignment_gate`: pass / fail / undefined; only pass counts, owner ruling 2026-12-21). Seasons other than 2026 need `--confirmatory` (refused on 2026; needs committed analysis code; owner ruling 2026-12-21), and backfilled seasons (`data/seasons/<YYYY>/`) must not be analysed before the pre-registration is frozen. Every S1-S7 run writes `sN_meta.csv` with the season read from the game logs, `confirmatory`, `analysis_commit`, `analysis_dirty`; confirmatory runs add `prereg_sha256` (of `docs/preregistration-reverse.md` as read at run time) and `prereg_matches_commit` (recorded only, never a refusal; owner ruling 2026-12-21).
- `src/fansent/accuracy.py` — `fansent accuracy`: A23 "were the fans right?" (secondary family F7; same season guard as `react`)
- `src/fansent/backfill_qa.py` — `fansent qa-counts` (counts only, never reads `sentiment.csv`; allowed on closed backfill seasons) and `fansent repl-power` (per-season replication power from those counts)
- `src/fansent/names.py`, `util.py` — name matching, paths, CSV I/O (also imported by `fansent-collect`)
- `src/fansent/label.py` — `fansent label`: localhost-only labeling page for eval CSVs (data stays local, gitignored)
- `src/fansent/site.py` — `fansent snapshot` (run -> aggregate-only `results/published/<run-id>.json`, schema-validated; `--section SCOPE=RUN_DIR` + `--confirm` = schema 2, several runs and the pre-registered result on one page) and `fansent site` (snapshot -> static `site/`, gitignored); only aggregate numbers may ever be published
- `src/fansent/figures.py` — `fansent figures`: standalone static SVGs for the README (`docs/img/`) from a schema-2 snapshot; a test fails if the committed figures drift from the snapshot
- `tests/` — pytest; `.github/workflows/ci.yml` — lint, format, test, pip-audit. No Pages deploy: the site was retired 2026-11-22 (`fansent site` is a local preview only; public results are the README figures)
- `data/` — generated CSVs, gitignored; location overridable via `fansent --data-dir DIR` / `$FANSENT_DATA_DIR` (`util.resolve_data_dir`, resolved once in `cli.main` and passed to each `run(..., data_dir)`; modules hold filename constants only, never full paths)

## Conventions

- Collectors (Reddit dumps/API, GDELT) live in the PRIVATE `fansent-collect` repo
  (`../fansent-collect`), which depends on this package via a uv editable path source.
  Never add scrapers/collectors here. Its CSV columns (`texts.csv`, `news_tone.csv`)
  are a contract — keep `names.py` / `util.py` APIs stable or update both repos together.
- `uv.lock` is committed; CI runs `uv sync --locked`.
- Ruff, line length 100. Comments load-bearing only. User-visible changes get a dated
  `CHANGELOG.md` entry.
- No secrets in the repo; remote APIs are read-only GETs.
