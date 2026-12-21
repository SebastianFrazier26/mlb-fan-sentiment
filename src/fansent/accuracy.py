"""Were the fans right? Secondary test of the reverse-direction study (owner decision 2026-12-20).

Per season, team subs only, one unit = fanbase x player. First-half mean sentiment (fan-days
before July 1) against second-half runs per exposure (games from July 1), given first-half
runs per exposure. If fans see something the box score does not, the partial slope is
positive. Chosen after a post hoc look at 2026 (r about 0 for the second half), so it is
registered as its own secondary family and never rescues or sinks F1-F6.

Statistic per group: OLS slope of y2 on z(s1) with y1 as a control, CR1 SE by player (a
traded player has one unit per team sub). Descriptives: partial correlation and the raw
correlations r(s1, y1), r(s1, y2), with player-block bootstrap intervals.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import daypanel as dp
from .multitest import correct
from .panel import load_fanbase_teams, load_team_subreddits
from .reaction import (
    LEAGUE_FANBASE,
    REGISTERED_DRAWS,
    boot_summary,
    load_inputs,
    require_open_season,
)

MIN_FIRST_HALF_MENTIONS = 20
MIN_EXPOSURE = {"hitting": 100, "pitching": 80}
SPLIT_MONTH_DAY = (7, 1)


def halves(
    mentions: pd.DataFrame, games: pd.DataFrame, group: str, split: pd.Timestamp
) -> pd.DataFrame:
    """mentions: fanbase, player_id, fan_day, compound (one row per kept team-sub mention).
    games: player_id, date, v, n for one group. -> one row per unit passing the floors with
    s1 (first-half mean sentiment), y1, y2 (runs per exposure in each half)."""
    m = mentions[mentions["fan_day"] < split]
    s = m.groupby(["fanbase", "player_id"], as_index=False)["compound"].agg(
        s1="mean", n_mentions="size"
    )
    s = s[s["n_mentions"] >= MIN_FIRST_HALF_MENTIONS]
    first = games["date"] < split
    perf = []
    for tag, mask in (("1", first), ("2", ~first)):
        h = games[mask].groupby("player_id")[["v", "n"]].sum()
        perf.append(h.rename(columns={"v": f"v{tag}", "n": f"n{tag}"}))
    p = pd.concat(perf, axis=1).fillna(0.0)
    floor = MIN_EXPOSURE[group]
    p = p[(p["n1"] >= floor) & (p["n2"] >= floor)]
    p["y1"] = p["v1"] / p["n1"]
    p["y2"] = p["v2"] / p["n2"]
    return s.join(p[["y1", "y2", "n1", "n2"]], on="player_id", how="inner").reset_index(drop=True)


def ols_cr1(y: np.ndarray, X: np.ndarray, cluster: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with an intercept prepended; (coef, CR1 SE), intercept first."""
    Xc = np.column_stack([np.ones(len(y)), X])
    xtx_inv = np.linalg.pinv(Xc.T @ Xc)
    beta = xtx_inv @ (Xc.T @ y)
    resid = y - Xc @ beta
    cl = np.unique(cluster, return_inverse=True)[1]
    G = int(cl.max()) + 1
    scores = np.zeros((G, Xc.shape[1]))
    np.add.at(scores, cl, Xc * resid[:, None])
    n, k = Xc.shape
    adj = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    vcov = adj * xtx_inv @ (scores.T @ scores) @ xtx_inv
    return beta, np.sqrt(np.clip(np.diag(vcov), 0, None))


def _resid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    B = np.column_stack([np.ones(len(b)), b])
    return a - B @ np.linalg.lstsq(B, a, rcond=None)[0]


def stats(u: pd.DataFrame) -> dict[str, float]:
    """Slope of y2 on z(s1) given y1, its CR1 SE, and the three correlations."""
    s1 = u["s1"].to_numpy(float)
    z = (s1 - s1.mean()) / s1.std(ddof=0)
    y1, y2 = u["y1"].to_numpy(float), u["y2"].to_numpy(float)
    beta, se = ols_cr1(y2, np.column_stack([z, y1]), u["player_id"].to_numpy())
    return {
        "slope": float(beta[1]),
        "se": float(se[1]),
        "r_partial": float(np.corrcoef(_resid(y2, y1), _resid(z, y1))[0, 1]),
        "r_s1_y1": float(np.corrcoef(s1, y1)[0, 1]),
        "r_s1_y2": float(np.corrcoef(s1, y2)[0, 1]),
    }


def bootstrap(u: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Player-block bootstrap of `stats` (every unit of a drawn player comes along)."""
    rng = np.random.default_rng(seed)
    by_player = u.groupby("player_id").indices
    players = np.array(list(by_player))
    rows = []
    for _ in range(n_boot):
        pick = rng.choice(players, size=len(players), replace=True)
        idx = np.concatenate([by_player[p] for p in pick])
        draw = u.iloc[idx].copy()
        draw["player_id"] = np.repeat(np.arange(len(pick)), [len(by_player[p]) for p in pick])
        rows.append(stats(draw))
    return pd.DataFrame(rows)


def team_mentions(data_dir: Path, cutoff_hour: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(kept team-sub mentions with fan_day, players.csv)."""
    inp = load_inputs(data_dir)
    m = dp.mention_days(
        inp["mentions"],
        inp["player_teams"],
        load_team_subreddits(),
        load_fanbase_teams(),
        cutoff_hour,
        aggregate=False,
    )
    return m[m["fanbase"] != LEAGUE_FANBASE], inp["players"]


def run(
    data_dir: Path,
    season: int,
    prereg: Path | None = None,
    n_boot: int = REGISTERED_DRAWS,
    seed: int = 0,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    require_open_season(season, prereg)
    mentions, players = team_mentions(data_dir)
    games = dp.game_values(dp.read_game_logs(data_dir / "raw" / "mlb" / "gamelogs" / str(season)))
    group_of = dp.player_group(players)
    games = games[games["group"] == games["player_id"].map(group_of)]
    mentions = mentions.assign(group=mentions["player_id"].map(group_of))
    split = pd.Timestamp(season, *SPLIT_MONTH_DAY)
    rows = []
    for group in ("hitting", "pitching"):
        u = halves(
            mentions[mentions["group"] == group], games[games["group"] == group], group, split
        )
        est = stats(u)
        z = est["slope"] / est["se"] if est["se"] > 0 else float("nan")
        row = {
            "analysis": "A23",
            "label": f"{group} fans right: y2 on z(s1) | y1",
            "estimate": est["slope"],
            "se": est["se"],
            "z": z,
            "p_test": float(2 * norm.sf(abs(z))),
            "n_units": len(u),
            "n_players": int(u["player_id"].nunique()),
            **{k: v for k, v in est.items() if k.startswith("r_")},
        }
        if n_boot:
            boot = bootstrap(u, n_boot, seed)
            for col in ("r_partial", "r_s1_y1", "r_s1_y2"):
                _, lo, hi, dropped = boot_summary(boot[col])
                row[f"{col}_lo95"], row[f"{col}_hi95"] = lo, hi
                row[f"{col}_boot_dropped"] = dropped
        rows.append(row)
    res = pd.DataFrame(rows)
    res["family"] = "F7"
    res["q_bh"], res["p_holm"], res["tests_untestable"] = correct(res["p_test"].to_numpy(float))
    out_dir = out_dir or data_dir / "runs" / f"{dt.datetime.now(dt.UTC).date()}-accuracy"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "s7_accuracy.csv", index=False)
    meta = {"season": season, "split": split.date().isoformat(), "n_boot": n_boot, "seed": seed}
    pd.Series(meta).to_csv(out_dir / "s7_meta.csv", header=False)
    return res
