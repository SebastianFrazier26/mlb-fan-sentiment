"""Counts-only QA of a season data dir, and the per-season replication power table.

Spec: docs/superpowers/specs/2026-11-23-reverse-direction-design.md (integrity protocol item
2, "Power under per-season replication").

Backfilled seasons are closed until the pre-registration is frozen, so nothing here opens
`sentiment.csv`: mentions come from `texts.csv` keys and the `kept` flag of `relevance.csv`,
and go through the same fan-day / own-team rules as the analyses (`daypanel.mention_days`)
with a constant in place of the score. That is why this module has no season guard.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import daypanel as dp
from .homers import pairs
from .panel import load_fanbase_teams, load_team_subreddits
from .reaction import LEAGUE_FANBASE
from .trades import trade_events
from .util import PLAYER_TEAMS_FILE, PLAYERS_FILE, RELEVANCE_FILE, TEXTS_FILE

TEAM_SCOPE = "team_subs"
LEAGUE_SCOPE = "baseball"
COUNT_COLUMNS = ["mentions", "player_days", "player_weeks", "units", "players"]

# Count that carries each analysis's information: (scope, column). Daily models scale with
# player-days, weekly ones with player-weeks, S4 with matched pairs, S6 with trade events.
ANALYSIS_BASIS = {
    "A1": (TEAM_SCOPE, "player_days"),
    "A2": (TEAM_SCOPE, "player_days"),
    "A3": (TEAM_SCOPE, "player_weeks"),
    "A4": (TEAM_SCOPE, "player_days"),
    "A4u": (TEAM_SCOPE, "player_days"),
    "A5": (LEAGUE_SCOPE, "player_days"),
    "A5u": (LEAGUE_SCOPE, "player_days"),
    "A6": (TEAM_SCOPE, "player_weeks"),
    "A7": (TEAM_SCOPE, "player_weeks"),
    "A12": ("pairs", "pairs"),
    "A13": ("pairs", "pairs"),
    "A14": ("pairs", "pairs"),
    "A15": ("pairs", "pairs"),
    "A16": (TEAM_SCOPE, "player_days"),
    "A17": (TEAM_SCOPE, "player_days"),
    "A18": (TEAM_SCOPE, "player_days"),
    "A19": (TEAM_SCOPE, "player_days"),
    "A21": ("trades", "events"),
    "A22": ("trades", "events"),
}


def load_kept_mentions(data_dir: Path) -> pd.DataFrame:
    """Relevance-kept Reddit mention keys with a constant `compound`; no sentiment is read."""
    key = ["text_id", "player_id"]
    ts = pd.read_csv(
        data_dir / TEXTS_FILE,
        usecols=["text_id", "source", "subreddit", "player_id", "created_utc"],
        dtype={"text_id": str, "player_id": str},
    ).drop_duplicates(key)
    ts = ts[ts["source"] == dp.REDDIT_SOURCE]
    rel = pd.read_csv(
        data_dir / RELEVANCE_FILE,
        usecols=["text_id", "player_id", "kept"],
        dtype={"text_id": str, "player_id": str},
    ).drop_duplicates(key)
    m = ts.merge(rel, on=key, how="inner")
    return m[m["kept"] == 1].drop(columns="kept").assign(compound=0.0)


def mention_day_counts(data_dir: Path) -> pd.DataFrame:
    """(fanbase, player_id, fan_day, n_mentions, group) for kept own-team/league mentions."""
    days = dp.mention_days(
        load_kept_mentions(data_dir),
        pd.read_csv(data_dir / PLAYER_TEAMS_FILE, dtype={"player_id": str}),
        load_team_subreddits(),
        load_fanbase_teams(),
    )
    group = dp.player_group(pd.read_csv(data_dir / PLAYERS_FILE, dtype={"player_id": str}))
    days["group"] = days["player_id"].map(group)
    return days[days["group"].notna()].drop(columns="sent").reset_index(drop=True)


def _weeks(days: pd.DataFrame) -> pd.DataFrame:
    week = days["fan_day"] - pd.to_timedelta(days["fan_day"].dt.weekday, unit="D")
    return (
        days.assign(week=week)
        .groupby(["fanbase", "player_id", "group", "week"], as_index=False)["n_mentions"]
        .sum()
    )


def _summarise(days: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    week = days["fan_day"] - pd.to_timedelta(days["fan_day"].dt.weekday, unit="D")
    out = days.groupby(by).agg(
        mentions=("n_mentions", "sum"),
        player_days=("fan_day", "size"),
        players=("player_id", "nunique"),
    )
    out["units"] = days.drop_duplicates(["fanbase", "player_id"]).groupby(by).size()
    unit_weeks = days.assign(week=week).drop_duplicates(["fanbase", "player_id", "week"])
    out["player_weeks"] = unit_weeks.groupby(by).size()
    return out.reset_index()[[*by, *COUNT_COLUMNS]]


def scope_counts(days: pd.DataFrame, player_teams: pd.DataFrame) -> pd.DataFrame:
    """Long table (scope, group, count, value): team subs pooled, r/baseball, S4 pairs, trades."""
    scope = np.where(days["fanbase"] == LEAGUE_FANBASE, LEAGUE_SCOPE, TEAM_SCOPE)
    wide = _summarise(days.assign(scope=scope), ["scope", "group"])
    long = wide.melt(["scope", "group"], var_name="count", value_name="value")
    wk = _weeks(days).assign(sent=0.0)
    group = days.drop_duplicates("player_id").set_index("player_id")["group"]
    p = pairs(wk)
    n_pairs = p["player_id"].map(group).value_counts()
    rows = [
        {"scope": "pairs", "group": g, "count": "pairs", "value": int(n_pairs.get(g, 0))}
        for g in ("hitting", "pitching")
    ]
    rows.append(
        {
            "scope": "trades",
            "group": "all",
            "count": "events",
            "value": len(trade_events(player_teams)),
        }
    )
    return pd.concat([long, pd.DataFrame(rows)], ignore_index=True)


def fanbase_counts(days: pd.DataFrame) -> pd.DataFrame:
    """Per-fanbase counts over both player groups (S3 precision scales with these)."""
    return _summarise(days, ["fanbase"])


def one_season_power(z: float, ratio: float, shrink: float = 1.0, alpha: float = 0.05) -> float:
    """P(pass a two-sided test in the right direction) when the expected z is the reference
    z scaled by `shrink` (effect) and sqrt(`ratio`) (information relative to the reference)."""
    if ratio <= 0:
        return 0.0
    return float(norm.cdf(abs(z) * shrink * np.sqrt(ratio) - norm.isf(alpha / 2)))


def replication_power(
    z: float, ratios: list[float], shrink: float = 1.0, alpha: float = 0.05
) -> float:
    """Power to pass in every season separately (independent seasons, no pooling)."""
    return float(np.prod([one_season_power(z, r, shrink, alpha) for r in ratios]))


def _lookup(counts: pd.DataFrame, scope: str, group: str, count: str) -> float:
    c = counts[(counts["scope"] == scope) & (counts["count"] == count)]
    if scope == "trades":
        return float(c["value"].sum())
    return float(c.loc[c["group"] == group, "value"].sum())


def power_table(
    z_ref: pd.DataFrame,
    ref_counts: pd.DataFrame,
    season_counts: dict[int, pd.DataFrame],
    shrinks: tuple[float, ...] = (1.0, 0.75, 0.5),
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Per-season and all-season power per analysis row.

    z_ref: analysis, group, label, z (reference-season z); rows whose analysis has no basis
    in ANALYSIS_BASIS are dropped. Counts are `scope_counts` tables."""
    rows = []
    for r in z_ref.itertuples(index=False):
        if r.analysis not in ANALYSIS_BASIS:
            continue
        scope, count = ANALYSIS_BASIS[r.analysis]
        base = _lookup(ref_counts, scope, r.group, count)
        ratios = {
            s: (_lookup(c, scope, r.group, count) / base if base > 0 else 0.0)
            for s, c in sorted(season_counts.items())
        }
        row = {"analysis": r.analysis, "group": r.group, "label": r.label, "z_ref": r.z}
        row |= {f"ratio_{s}": v for s, v in ratios.items()}
        for sh in shrinks:
            row |= {f"p_{s}_{sh}": one_season_power(r.z, v, sh, alpha) for s, v in ratios.items()}
            row[f"p_all_{sh}"] = replication_power(r.z, list(ratios.values()), sh, alpha)
        rows.append(row)
    return pd.DataFrame(rows)


def load_z_ref(path: Path) -> pd.DataFrame:
    """Reference z table (columns analysis, label, z2026) -> analysis, group, label, z. The
    player group is read from the label; rows without one (S6) get group 'all'."""
    df = pd.read_csv(path).fillna({"label": ""})
    group = np.select(
        [df["label"].str.contains("hitting"), df["label"].str.contains("pitching")],
        ["hitting", "pitching"],
        default="all",
    )
    return pd.DataFrame(
        {"analysis": df["analysis"], "group": group, "label": df["label"], "z": df["z2026"]}
    )


def run_power(z_path: Path, ref_dir: Path, season_dirs: dict[int, Path]) -> pd.DataFrame:
    """Power table from qa_scope_counts.csv files written by `run`."""
    name = "qa_scope_counts.csv"
    return power_table(
        load_z_ref(z_path),
        pd.read_csv(ref_dir / name),
        {s: pd.read_csv(d / name) for s, d in season_dirs.items()},
    )


MANIFEST_FILES = (
    "texts.csv",
    "reddit_attribution.csv",
    "parent_texts.csv",
    "relevance.csv",
    "sentiment.csv",
    "players.csv",
    "player_teams.csv",
    "teams.csv",
    "schedule.csv",
    "statcast_pa.csv",
    "savant_oaa_monthly.csv",
)


def file_manifest(data_dir: Path, names: tuple[str, ...] = MANIFEST_FILES) -> pd.DataFrame:
    """(file, bytes, lines, sha256) for the pre-registration manifest. Files are hashed as
    bytes and never parsed; `lines` counts newlines (multi-line CSV fields count each line)."""
    rows = []
    for name in names:
        path = data_dir / name
        if not path.exists():
            rows.append({"file": name, "bytes": 0, "lines": 0, "sha256": "missing"})
            continue
        digest, lines = hashlib.sha256(), 0
        with open(path, "rb") as f:
            while block := f.read(1 << 20):
                digest.update(block)
                lines += block.count(b"\n")
        rows.append(
            {
                "file": name,
                "bytes": path.stat().st_size,
                "lines": lines,
                "sha256": digest.hexdigest(),
            }
        )
    return pd.DataFrame(rows)


def run(data_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write qa_scope_counts.csv and qa_fanbase_counts.csv for one season data dir."""
    days = mention_day_counts(data_dir)
    player_teams = pd.read_csv(data_dir / PLAYER_TEAMS_FILE, dtype={"player_id": str})
    scope = scope_counts(days, player_teams)
    fanbase = fanbase_counts(days)
    out_dir.mkdir(parents=True, exist_ok=True)
    scope.to_csv(out_dir / "qa_scope_counts.csv", index=False)
    fanbase.to_csv(out_dir / "qa_fanbase_counts.csv", index=False)
    return scope, fanbase
