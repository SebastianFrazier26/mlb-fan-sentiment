"""S1: how fan sentiment reacts to game results (reverse-direction study, exploratory).

Spec: docs/superpowers/specs/2026-11-23-reverse-direction-design.md (S1, analyses A1-A5).

Every model is within-unit (unit = fanbase x player) weighted least squares: unit fixed effects
absorbed by weighted demeaning, weights = mentions on the day/week, CR1 standard errors
clustered by player (a player appears in his team sub and in r/baseball, so the player, not
the unit, is the independent block).

S1c overreaction: sentiment on the player's EB talent update `u` and raw surprise `s` at lags
0..L. A fan tracking expected future value responds only through u, so B_s = sum of the s
lags is 0. OI = B_s / (B_s + B_u / (N_med + k)) is the share of the response to a one-run
surprise, at median pre-game exposure, that the talent update does not justify.

Robustness variants (design R1-R7; descriptive, no tests) are switches on `run`: R1
`cutoff_hour`, R2 `explicit_only`, R3 `sentiment_file`, R4 `value="xwraa"`, R5
`min_mentions`, R6 `lead_placebo`, R7 `drop_pregame`. R6 is also a validity gate
(`alignment_gate`: pass / fail / undefined per group; the season result is `alignment` in
s1_meta.csv and every S1 row carries its group's result).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import daypanel as dp
from .multitest import correct
from .panel import load_fanbase_teams, load_team_subreddits
from .schedule import SCHEDULE_FILE
from .util import (
    PLAYER_TEAMS_FILE,
    PLAYERS_FILE,
    REDDIT_ATTRIBUTION_FILE,
    RELEVANCE_FILE,
    SENTIMENT_FILE,
    TEXTS_FILE,
)

EXPLORATORY_SEASON = 2026
LEAGUE_FANBASE = "baseball"
# Owner decision 2026-12-20: 999 for every bootstrap and permutation in the reverse study.
REGISTERED_DRAWS = 999
VALUES = ("wraa", "xwraa")
# R6 validity gate, owner decision 2026-12-21.
GATE_ALPHA = 0.05
GATE_RATIO = 0.10


GATE_PASS, GATE_FAIL, GATE_UNDEFINED, GATE_NOT_RUN = "pass", "fail", "undefined", "not run"


def alignment_gate(lead: float, lead_se: float, b0: float) -> str:
    """R6 gate for one group: "fail" if its lead slope rejects at GATE_ALPHA and is larger in
    size than GATE_RATIO of the same-day reaction b_0 (sizes absolute, so a strong negative
    lead fails too; with b_0 = 0 any significant lead fails), "pass" otherwise, "undefined"
    when the test cannot be computed (lead, its SE or b_0 not finite, or SE <= 0)."""
    if not np.isfinite([lead, lead_se, b0]).all() or lead_se <= 0:
        return GATE_UNDEFINED
    p = 2 * norm.sf(abs(lead / lead_se))
    return GATE_FAIL if p < GATE_ALPHA and abs(lead) > GATE_RATIO * abs(b0) else GATE_PASS


def season_alignment(gates: dict[str, str]) -> str:
    """A season fails if either group fails; otherwise it is undefined if either is."""
    if not gates:
        return GATE_NOT_RUN
    for result in (GATE_FAIL, GATE_UNDEFINED):
        if result in gates.values():
            return result
    return GATE_PASS


def mark_alignment(res: pd.DataFrame, gate: dict[str, str]) -> pd.DataFrame:
    """Every S1 row gets the season's gate result (decision rule 4: the season fails if either
    group fails, and then no S1 row counts) as `alignment` / `alignment_passed`; `group_gate`
    keeps the row's own group result for the reader."""
    season = season_alignment(gate)
    group = res["label"].str.extract("(hitting|pitching)", expand=False)
    return res.assign(
        alignment=season,
        alignment_passed=alignment_passed(season),
        group_gate=group.map(gate).fillna(GATE_NOT_RUN),
    )


def alignment_passed(result: str) -> bool:
    """Whether S1 results under this gate result may count toward confirmation."""
    return result == GATE_PASS


# Analysis code a run depends on; `:/` anchors each pathspec at the repository root.
ANALYSIS_PATHS = (":/src", ":/pyproject.toml", ":/uv.lock")
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PREREG_FILE = "docs/preregistration-reverse.md"


def analysis_commit() -> tuple[str, bool]:
    """(HEAD of the checkout this package runs from, whether the analysis code differs from it,
    untracked files under src/ included). ("unknown", True) outside a git checkout, or when the
    enclosing repository is not this package's own (an install nested in another repo would
    otherwise report that repo's commit)."""
    here = Path(__file__).resolve().parent
    try:
        top = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if Path(top).resolve() != PACKAGE_ROOT:
            return "unknown", True
        here = str(here)
        head = subprocess.run(
            ["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", here, "status", "--porcelain", "--untracked-files=all", "--"]
            + list(ANALYSIS_PATHS),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return head, bool(status.strip())


def prereg_record(commit: str, root: Path = PACKAGE_ROOT) -> dict:
    """Digest of the pre-registration as read now, and whether it equals the copy at `commit`
    (owner ruling 2026-12-21: recorded on confirmatory runs, never a reason to refuse one).
    The document is outside ANALYSIS_PATHS, so a clean commit does not imply it matches."""
    try:
        now = hashlib.sha256((root / PREREG_FILE).read_bytes()).hexdigest()
    except OSError:
        return {"prereg_sha256": "missing", "prereg_matches_commit": False}
    try:
        then = subprocess.run(
            ["git", "-C", str(root), "show", f"{commit}:{PREREG_FILE}"],
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"prereg_sha256": now, "prereg_matches_commit": False}
    return {"prereg_sha256": now, "prereg_matches_commit": hashlib.sha256(then).hexdigest() == now}


def data_season(data_dir: Path, season: int) -> int:
    """The year the game logs filed under `season` actually cover, read from their dates."""
    gl = gamelog_dir(data_dir, season)
    years = sorted(int(y) for y in dp.read_game_logs(gl)["date"].dt.year.unique())
    if len(years) != 1:
        raise SystemExit(f"{gl}: game logs span {years}; a run covers one season")
    return years[0]


def open_run(data_dir: Path, season: int, confirmatory: bool) -> dict:
    """Run-metadata fields every study command records, after its checks (owner ruling
    2026-12-21, replacing the FROZEN-file guard). Only 2026 is exploratory: every other
    season needs `confirmatory`, and 2026 refuses it. The season is the one the game logs
    contain, and must match the request. A confirmatory run needs committed analysis code, so
    `analysis_commit` names exactly the code that produced it, and records the
    pre-registration it ran under (`prereg_record`)."""
    if confirmatory and season == EXPLORATORY_SEASON:
        raise SystemExit(f"season {season} is exploratory; it cannot be a confirmatory run")
    if not confirmatory and season != EXPLORATORY_SEASON:
        raise SystemExit(
            f"season {season} is a confirmatory season: pass --confirmatory. Confirmatory runs "
            f"are for after the pre-registration ({PREREG_FILE}) is frozen"
        )
    found = data_season(data_dir, season)
    if found != season:
        raise SystemExit(f"requested season {season}, but the game logs are from {found}")
    commit, dirty = analysis_commit()
    if confirmatory and dirty:
        raise SystemExit(
            f"confirmatory run needs committed analysis code (commit {commit}; src/, "
            "pyproject.toml or uv.lock differ from it, or this is not a git checkout)"
        )
    meta = {
        "season": found,
        "confirmatory": confirmatory,
        "analysis_commit": commit,
        "analysis_dirty": dirty,
    }
    return meta | prereg_record(commit) if confirmatory else meta


@dataclass
class WLSResult:
    names: list[str]
    coef: np.ndarray
    se: np.ndarray
    vcov: np.ndarray
    n_obs: int
    n_units: int
    n_clusters: int

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"term": self.names, "coef": self.coef, "se": self.se})


def _demean(a: np.ndarray, unit: np.ndarray, w: np.ndarray) -> np.ndarray:
    n_units = int(unit.max()) + 1
    wsum = np.bincount(unit, weights=w, minlength=n_units)
    if a.ndim == 1:
        return a - (np.bincount(unit, weights=w * a, minlength=n_units) / wsum)[unit]
    means = (
        np.stack(
            [np.bincount(unit, weights=w * a[:, j], minlength=n_units) for j in range(a.shape[1])],
            axis=1,
        )
        / wsum[:, None]
    )
    return a - means[unit]


def within_wls(
    y: np.ndarray,
    X: np.ndarray,
    unit: np.ndarray,
    w: np.ndarray,
    cluster: np.ndarray,
    names: list[str],
    absorb: bool = True,
) -> WLSResult:
    """WLS of y on X with unit FE absorbed (or a plain intercept when absorb=False), CR1 SEs."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    unit = np.unique(np.asarray(unit), return_inverse=True)[1]
    cl = np.unique(np.asarray(cluster), return_inverse=True)[1]
    if absorb:
        yd, Xd = _demean(y, unit, w), _demean(X, unit, w)
        n_fe = int(unit.max()) + 1
    else:
        Xd = np.column_stack([np.ones(len(y)), X])
        yd = y
        names = ["const", *names]
        n_fe = 0
    sw = np.sqrt(w)
    Xw, yw = Xd * sw[:, None], yd * sw
    xtx_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = xtx_inv @ (Xw.T @ yw)
    resid = yw - Xw @ beta
    G = int(cl.max()) + 1
    scores = np.zeros((G, Xw.shape[1]))
    np.add.at(scores, cl, Xw * resid[:, None])
    n, p = Xw.shape
    # Owner ruling 2026-12-21: keep this cautious factor, absorbed fixed effects counted in
    # the residual df (reghdfe would drop those nested in the clusters); tests pin it.
    adj = G / (G - 1) * (n - 1) / max(n - p - n_fe, 1)
    vcov = adj * xtx_inv @ (scores.T @ scores) @ xtx_inv
    return WLSResult(names, beta, np.sqrt(np.clip(np.diag(vcov), 0, None)), vcov, n, n_fe, G)


def _lag_names(cols: list[str], n_lags: int) -> list[str]:
    return [f"{c}_l{lag}" for c in cols for lag in range(n_lags + 1)]


def _sum_stat(res: WLSResult, terms: list[str]) -> tuple[float, float]:
    idx = [res.names.index(t) for t in terms]
    a = np.zeros(len(res.names))
    a[idx] = 1.0
    return float(a @ res.coef), float(np.sqrt(a @ res.vcov @ a))


def _dow(days: pd.Series) -> np.ndarray:
    d = days.dt.weekday.to_numpy()
    return np.stack([(d == k).astype(float) for k in range(1, 7)], axis=1)


def fit_daily_dl(
    panel: pd.DataFrame, n_lags: int, value: str = "vz", lead: bool = False
) -> WLSResult:
    """S1a: y_{j,d} on value lags 0..L, played-flags 0..L and day of week. lead adds the next
    fan-day's game (`{value}_f1`, `played_f1`): the R6 placebo, whose slope must be ~0 if
    comments are placed on the right fan-day."""
    cols = _lag_names([value], n_lags) + [f"played_l{lag}" for lag in range(n_lags + 1)]
    if lead:
        cols += [f"{value}_f1", "played_f1"]
    X = np.column_stack([panel[cols].to_numpy(float), _dow(panel["fan_day"])])
    names = cols + [f"dow{k}" for k in range(1, 7)]
    return within_wls(
        panel["sent"].to_numpy(),
        X,
        panel["unit"].to_numpy(),
        panel["n_mentions"].to_numpy(),
        panel["player_id"].to_numpy(),
        names,
    )


def fit_weekly_dl(wk: pd.DataFrame, n_lags: int, value: str = "vz") -> WLSResult:
    """S1b: fan-week sentiment on weekly summed value lags 0..L and exposure lags."""
    cols = _lag_names([value, "n"], n_lags)
    return within_wls(
        wk["sent"].to_numpy(),
        wk[cols].to_numpy(float),
        wk["unit"].to_numpy(),
        wk["n_mentions"].to_numpy(),
        wk["player_id"].to_numpy(),
        cols,
    )


def fit_overreaction(panel: pd.DataFrame, n_lags: int, control_win: bool = True) -> WLSResult:
    """S1c: y_{j,d} on u and s lags 0..L plus played-flags and day of week. control_win adds
    the team-won flags at each lag (owner decision 2026-11-23: the primary OI is net of the
    team result; the uncontrolled one is secondary)."""
    cols = _lag_names(["u", "s"], n_lags) + [f"played_l{lag}" for lag in range(n_lags + 1)]
    if control_win:
        cols += [f"team_win_l{lag}" for lag in range(n_lags + 1)]
    X = np.column_stack([panel[cols].to_numpy(float), _dow(panel["fan_day"])])
    return within_wls(
        panel["sent"].to_numpy(),
        X,
        panel["unit"].to_numpy(),
        panel["n_mentions"].to_numpy(),
        panel["player_id"].to_numpy(),
        cols + [f"dow{k}" for k in range(1, 7)],
    )


def oi_from(res: WLSResult, n_lags: int, scale: float) -> tuple[float, float, float]:
    """(OI, B_u, B_s); scale = N_med + k converts a one-run surprise into its talent update."""
    b_u, _ = _sum_stat(res, [f"u_l{lag}" for lag in range(n_lags + 1)])
    b_s, _ = _sum_stat(res, [f"s_l{lag}" for lag in range(n_lags + 1)])
    denom = b_s + b_u / scale
    return (b_s / denom if denom != 0 else float("nan")), b_u, b_s


def block_bootstrap_oi(
    panel: pd.DataFrame,
    n_lags: int,
    scale: float,
    n_boot: int,
    seed: int,
    control_win: bool = True,
) -> np.ndarray:
    """OI over player-block bootstrap resamples (the whole player history in every unit)."""
    rng = np.random.default_rng(seed)
    players = panel["player_id"].unique()
    by_player = {p: idx for p, idx in panel.groupby("player_id").indices.items()}
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(players, size=len(players), replace=True)
        parts, units = [], []
        for rep, p in enumerate(pick):
            idx = by_player[p]
            parts.append(idx)
            units.append(np.full(len(idx), rep))
        rows = np.concatenate(parts)
        sub = panel.iloc[rows].copy()
        rep_id = np.concatenate(units)
        sub["unit"] = sub["unit"].astype(str).to_numpy() + "#" + rep_id.astype(str)
        sub["player_id"] = sub["player_id"].astype(str).to_numpy() + "#" + rep_id.astype(str)
        out[b] = oi_from(fit_overreaction(sub, n_lags, control_win), n_lags, scale)[0]
    return out


def boot_summary(draws) -> tuple[float, float, float, int]:
    """(SE, 2.5% and 97.5% quantiles, number of draws dropped) over the finite bootstrap
    draws. A draw is NaN when its resample cannot be fitted; the count is reported beside
    the interval rather than dropped silently."""
    d = np.asarray(draws, dtype=float)
    ok = d[np.isfinite(d)]
    dropped = int(d.size - ok.size)
    if ok.size < 2:
        return float("nan"), float("nan"), float("nan"), dropped
    lo, hi = np.quantile(ok, [0.025, 0.975])
    return float(np.std(ok, ddof=1)), float(lo), float(hi), dropped


def check_sentiment_file(data_dir: Path, name: str) -> None:
    """R3's scored file must be named by a path inside the data dir (not absolute, no `..`)
    and be an existing file. The name is checked, not its symlink target: data dirs link
    shared inputs from a sibling dir, and the link is placed by whoever owns the data."""
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise SystemExit(
            f"--sentiment-file {name!r} must be a relative path inside the data dir {data_dir} "
            "(no absolute path, no '..')"
        )
    path = Path(data_dir) / rel
    if not path.is_file():
        raise SystemExit(f"--sentiment-file {name!r}: {path} is not a file")


def require_unique_keys(df: pd.DataFrame, path: Path) -> None:
    dup = int(df.duplicated(["text_id", "player_id"]).sum())
    if dup:
        raise SystemExit(
            f"{path}: {dup} duplicated (text_id, player_id) rows; merging would count those "
            "mentions more than once. Deduplicate the file first."
        )


def load_inputs(
    data_dir: Path, sentiment_file: str = SENTIMENT_FILE, explicit_only: bool = False
) -> dict[str, pd.DataFrame]:
    """Kept Reddit mentions with timestamps, plus players and weekly rosters. sentiment_file
    swaps the scorer (R3: a VADER-scored file); explicit_only drops reply-inherited mentions
    (R2), keeping only rows the attribution sidecar marks `explicit`."""
    check_sentiment_file(data_dir, sentiment_file)
    sent = pd.read_csv(
        data_dir / sentiment_file,
        usecols=["text_id", "source", "subreddit", "player_id", "compound"],
        dtype={"text_id": str, "player_id": str},
    )
    require_unique_keys(sent, data_dir / sentiment_file)
    sent = sent[sent["source"] == dp.REDDIT_SOURCE]
    rel_path = data_dir / RELEVANCE_FILE
    if rel_path.exists():
        rel = pd.read_csv(
            rel_path,
            usecols=["text_id", "player_id", "kept"],
            dtype={"text_id": str, "player_id": str},
        )
        require_unique_keys(rel, rel_path)
        sent = sent.merge(rel, on=["text_id", "player_id"], how="left", validate="many_to_one")
        sent = sent[sent["kept"].fillna(1) == 1].drop(columns="kept")
    ts = pd.read_csv(
        data_dir / TEXTS_FILE,
        usecols=["text_id", "player_id", "created_utc"],
        dtype={"text_id": str, "player_id": str},
    ).drop_duplicates(["text_id", "player_id"])
    mentions = sent.merge(ts, on=["text_id", "player_id"], how="inner")
    if explicit_only:
        attr = pd.read_csv(
            data_dir / REDDIT_ATTRIBUTION_FILE,
            usecols=["text_id", "player_id", "attribution"],
            dtype={"text_id": str, "player_id": str},
        ).drop_duplicates(["text_id", "player_id"])
        attr = attr[attr["attribution"] == "explicit"].drop(columns="attribution")
        mentions = mentions.merge(attr, on=["text_id", "player_id"], how="inner")
    return {
        "mentions": mentions,
        "players": pd.read_csv(data_dir / PLAYERS_FILE, dtype={"player_id": str}),
        "player_teams": pd.read_csv(data_dir / PLAYER_TEAMS_FILE, dtype={"player_id": str}),
    }


@dataclass(frozen=True)
class Variant:
    """Robustness switches; the default is the registered specification."""

    explicit_only: bool = False
    sentiment_file: str = SENTIMENT_FILE
    value: str = "wraa"
    min_mentions: int = 1
    lead_placebo: bool = False


REGISTERED = Variant()
REGISTERED_LAGS = 7
REGISTERED_CUTOFF_HOUR = 5
S1_META_FILE = "s1_meta.csv"


def registered_s1_meta(season: int, confirmatory: bool = False) -> dict:
    """s1_meta.csv fields a run must carry to count as the registered S1 run of `season`."""
    return {
        "season": season,
        "confirmatory": confirmatory,
        "n_lags": REGISTERED_LAGS,
        "cutoff_hour": REGISTERED_CUTOFF_HOUR,
        "drop_pregame": False,
        "explicit_only": REGISTERED.explicit_only,
        "sentiment_file": REGISTERED.sentiment_file,
        "value": REGISTERED.value,
        "min_mentions": REGISTERED.min_mentions,
        "n_boot": REGISTERED_DRAWS,
    }


def gamelog_dir(data_dir: Path, season: int) -> Path:
    return Path(data_dir) / "raw" / "mlb" / "gamelogs" / str(season)


def input_digest(data_dir: Path, season: int, files: list[str]) -> str:
    """sha256 over the named data files (name + bytes; a missing file hashes as missing) and
    the season's game logs the loader reads (`*_hitting.json`, `*_pitching.json`; other files
    there, such as .DS_Store, are ignored). Recorded in run metadata so a run on another copy
    of the data with the same season label cannot pass for this one."""
    h = hashlib.sha256()
    data_dir = Path(data_dir)
    gl = gamelog_dir(data_dir, season)
    logs = sorted(p for g in dp.GROUP_FILES for p in gl.glob(f"*_{g}.json"))
    for path in [data_dir / f for f in files] + logs:
        h.update(str(path.relative_to(data_dir)).encode() + b"\0")
        if not path.is_file():
            h.update(b"<missing>\0")
            continue
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def s1_input_files(variant: Variant = REGISTERED, drop_pregame: bool = False) -> list[str]:
    from .skill_luck import STATCAST_FILE

    files = [variant.sentiment_file, RELEVANCE_FILE, TEXTS_FILE, PLAYERS_FILE, PLAYER_TEAMS_FILE]
    if variant.explicit_only:
        files.append(REDDIT_ATTRIBUTION_FILE)
    if variant.value == "xwraa":
        files.append(STATCAST_FILE)
    if drop_pregame:
        files.append(SCHEDULE_FILE)
    return files


def read_meta(path: Path) -> pd.Series:
    return pd.read_csv(path, header=None, index_col=0, dtype=str, keep_default_na=False)[1]


def require_meta(run_dir: Path, name: str, expected: dict, what: str) -> None:
    """Refuse a run directory whose metadata does not match `expected` (compared as text)."""
    path = Path(run_dir) / name
    if not path.exists():
        raise SystemExit(
            f"{path} missing: cannot verify that {run_dir} is the registered {what} run; "
            f"re-run {what} with this version, which writes it"
        )
    meta = read_meta(path)
    bad = [
        f"{k}={meta.get(k, '<missing>')} (need {v})"
        for k, v in expected.items()
        if meta.get(k) != str(v)
    ]
    if bad:
        raise SystemExit(f"{run_dir} is not the registered {what} run: " + ", ".join(bad))


def build(
    data_dir: Path,
    season: int,
    n_lags: int,
    cutoff_hour: int,
    drop_pregame: bool = False,
    variant: Variant = REGISTERED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dp.EBHyper], dict[str, float]]:
    """(day panel, week panel, EB hyperparameters and median pre-game exposure per group)."""
    if variant.value not in VALUES:
        raise ValueError(f"value must be one of {VALUES}, got {variant.value!r}")
    if variant.min_mentions < 1:
        raise ValueError(f"min_mentions must be >= 1, got {variant.min_mentions}")
    if not 0 <= cutoff_hour <= 23:
        raise ValueError(f"cutoff_hour must be 0..23, got {cutoff_hour}")
    if n_lags < 0:
        raise ValueError(f"n_lags must be >= 0, got {n_lags}")
    inp = load_inputs(data_dir, variant.sentiment_file, variant.explicit_only)
    games = dp.game_values(dp.read_game_logs(data_dir / "raw" / "mlb" / "gamelogs" / str(season)))
    if variant.value == "xwraa":
        # Imported here: skill_luck imports this module.
        from .skill_luck import STATCAST_FILE, statcast_daily

        sc = pd.read_csv(data_dir / STATCAST_FILE, dtype={"batter": str, "pitcher": str})
        games = dp.game_xvalues(games, statcast_daily(sc))
    group = dp.player_group(inp["players"])
    games = games[games["group"] == games["player_id"].map(group)]
    hypers, parts = {}, []
    for gname, g in games.groupby("group"):
        hypers[gname] = dp.eb_hyper(g)
        g = dp.add_surprise(g, hypers[gname])
        g["vz"] = g["v"] / g["v"].std(ddof=0)
        g["team_win"] = g["team_win"].astype(float)
        parts.append(g)
    games = pd.concat(parts, ignore_index=True)
    pitch_times = None
    if drop_pregame:
        pitch_times = dp.first_pitch(pd.read_csv(data_dir / SCHEDULE_FILE))
    days = dp.mention_days(
        inp["mentions"],
        inp["player_teams"],
        load_team_subreddits(),
        load_fanbase_teams(),
        cutoff_hour,
        pitch_times=pitch_times,
    )
    days["group"] = days["player_id"].map(group)
    days = days[days["group"].notna() & (days["n_mentions"] >= variant.min_mentions)]
    panel = dp.daily_lags(
        games, days, ["vz", "u", "s", "team_win"], n_lags, n_leads=int(variant.lead_placebo)
    )
    panel["unit"] = panel["fanbase"] + "|" + panel["player_id"]
    wk = dp.weekly(days, games, ["vz"], 3)
    wk["group"] = wk["player_id"].map(group)
    wk["unit"] = wk["fanbase"] + "|" + wk["player_id"]
    n_med = {str(g): float(x["N_pre"].median()) for g, x in games.groupby("group")}
    return panel, wk, hypers, n_med


def run(
    data_dir: Path,
    season: int = EXPLORATORY_SEASON,
    confirmatory: bool = False,
    n_lags: int = REGISTERED_LAGS,
    cutoff_hour: int = REGISTERED_CUTOFF_HOUR,
    n_boot: int = REGISTERED_DRAWS,
    seed: int = 0,
    out_dir: Path | None = None,
    drop_pregame: bool = False,
    variant: Variant = REGISTERED,
) -> pd.DataFrame:
    run_meta = open_run(data_dir, season, confirmatory)
    panel, wk, hypers, n_med = build(data_dir, season, n_lags, cutoff_hour, drop_pregame, variant)
    out_dir = out_dir or data_dir / "runs" / f"{dt.datetime.now(dt.UTC).date()}-react"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, coef_tables = [], []
    gate: dict[str, str] = {}

    def add(aid: str, label: str, est: float, se: float, n_obs: int, extra: dict | None = None):
        z = est / se if se > 0 else float("nan")
        rows.append(
            {
                "analysis": aid,
                "label": label,
                "estimate": est,
                "se": se,
                "z": z,
                "p_test": float(2 * norm.sf(abs(z))),
                "n_obs": n_obs,
                **(extra or {}),
            }
        )

    team = panel["fanbase"] != LEAGUE_FANBASE
    for aid, grp in (("A1", "hitting"), ("A2", "pitching")):
        sub = panel[team & (panel["group"] == grp)]
        res = fit_daily_dl(sub, n_lags)
        coef_tables.append(res.table().assign(analysis=aid))
        b0 = res.names.index("vz_l0")
        if variant.lead_placebo:
            lead = fit_daily_dl(sub, n_lags, lead=True)
            coef_tables.append(lead.table().assign(analysis=f"R6-{grp}"))
            f1 = lead.names.index("vz_f1")
            est, se, b0_est = float(lead.coef[f1]), float(lead.se[f1]), float(res.coef[b0])
            gate[grp] = alignment_gate(est, se, b0_est)
            add(
                "R6",
                f"{grp} lead b_-1",
                est,
                se,
                lead.n_obs,
                {
                    "b_0": b0_est,
                    "lead_share": est / b0_est if b0_est else np.nan,
                    "gate": gate[grp],
                },
            )
        add(aid, f"{grp} b_0", float(res.coef[b0]), float(res.se[b0]), res.n_obs)
        add(
            aid,
            f"{grp} B_{n_lags}",
            *_sum_stat(res, [f"vz_l{lag}" for lag in range(n_lags + 1)]),
            res.n_obs,
        )
    for grp in ("hitting", "pitching"):
        sub = wk[(wk["fanbase"] != LEAGUE_FANBASE) & (wk["group"] == grp)]
        res = fit_weekly_dl(sub, 3)
        coef_tables.append(res.table().assign(analysis=f"A3-{grp}"))
        add("A3", f"{grp} B_3", *_sum_stat(res, [f"vz_l{lag}" for lag in range(4)]), res.n_obs)
    oi_specs = [
        ("A4", team, "team subs", True),
        ("A5", ~team, "r/baseball", True),
        ("A4u", team, "team subs, no win control", False),
        ("A5u", ~team, "r/baseball, no win control", False),
    ]
    for aid, mask, label, control in oi_specs:
        for grp in ("hitting", "pitching"):
            sub = panel[mask & (panel["group"] == grp)]
            h = hypers[grp]
            scale = n_med[grp] + h.k
            res = fit_overreaction(sub, n_lags, control)
            coef_tables.append(res.table().assign(analysis=f"{aid}-{grp}"))
            oi, b_u, b_s = oi_from(res, n_lags, scale)
            boot = block_bootstrap_oi(sub, n_lags, scale, n_boot, seed, control) if n_boot else []
            se, lo, hi, dropped = boot_summary(boot)
            # The null of interest is OI = 0 (rational), tested through B_s and its CR1 SE
            # rather than through the bootstrap SE of a ratio.
            _, bs_se = _sum_stat(res, [f"s_l{lag}" for lag in range(n_lags + 1)])
            add(
                aid,
                f"{label} {grp} OI",
                oi,
                se,
                res.n_obs,
                {
                    "oi_lo95": lo,
                    "oi_hi95": hi,
                    "boot_dropped": dropped,
                    "B_u": b_u,
                    "B_s": b_s,
                    "B_s_se": bs_se,
                    "k": h.k,
                    "N_med": n_med[grp],
                },
            )
            rows[-1]["z"] = b_s / bs_se
            rows[-1]["p_test"] = float(2 * norm.sf(abs(b_s / bs_se)))
    res_df = pd.DataFrame(rows)
    # Uncontrolled OI rows are the secondary analysis: their own BH family, so they neither
    # dilute nor borrow from the primary F1 tests.
    res_df["family"] = np.where(res_df["analysis"].str.endswith("u"), "F1s", "F1")
    res_df.loc[res_df["analysis"] == "R6", "family"] = "R6"
    res_df["q_bh"] = np.nan
    res_df["p_holm"] = np.nan
    res_df["tests_untestable"] = 0
    tested = res_df[res_df["family"] != "R6"]
    for idx in tested.groupby("family").groups.values():
        p = res_df.loc[idx, "p_test"].to_numpy(float)
        q, h, dropped = correct(p)
        res_df.loc[idx, "q_bh"], res_df.loc[idx, "p_holm"] = q, h
        res_df.loc[idx, "tests_untestable"] = dropped
    res_df = mark_alignment(res_df, gate)
    res_df.to_csv(out_dir / "s1_results.csv", index=False)
    pd.concat(coef_tables).to_csv(out_dir / "s1_coefficients.csv", index=False)
    hyper_rows = [
        {"group": g, "m": h.m, "tau2": h.tau2, "sigma2": h.sigma2, "k": h.k, "N_med": n_med[g]}
        for g, h in hypers.items()
    ]
    pd.DataFrame(hyper_rows).to_csv(out_dir / "s1_eb_hyper.csv", index=False)
    meta = run_meta | {
        "n_lags": n_lags,
        "cutoff_hour": cutoff_hour,
        "drop_pregame": drop_pregame,
        "explicit_only": variant.explicit_only,
        "sentiment_file": variant.sentiment_file,
        "value": variant.value,
        "min_mentions": variant.min_mentions,
        "lead_placebo": variant.lead_placebo,
        "alignment": season_alignment(gate),
        "alignment_passed": alignment_passed(season_alignment(gate)),
        "n_boot": n_boot,
        "seed": seed,
        "day_rows": len(panel),
        "week_rows": len(wk),
        "units": int(panel["unit"].nunique()),
        "players": int(panel["player_id"].nunique()),
        "data_dir": str(Path(data_dir).resolve()),
        "inputs_sha256": input_digest(data_dir, season, s1_input_files(variant, drop_pregame)),
    }
    pd.Series(meta).to_csv(out_dir / S1_META_FILE, header=False)
    return res_df
