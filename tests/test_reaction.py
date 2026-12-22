import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from fansent import reaction as rx


def test_within_wls_matches_dummy_regression():
    rng = np.random.default_rng(0)
    n, units = 400, 20
    unit = rng.integers(0, units, n)
    X = rng.normal(size=(n, 2))
    w = rng.uniform(0.5, 3, n)
    y = rng.normal(size=units)[unit] + X @ [0.7, -0.3] + rng.normal(0, 0.5, n)
    res = rx.within_wls(y, X, unit, w, unit, ["a", "b"])
    D = np.column_stack([X, np.eye(units)[unit]])
    sw = np.sqrt(w)
    full = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)[0]
    np.testing.assert_allclose(res.coef, full[:2], atol=1e-10)
    assert np.all(res.se > 0)
    plain = rx.within_wls(y, X, unit, w, unit, ["a", "b"], absorb=False)
    assert plain.names[0] == "const" and len(plain.coef) == 3


def _synthetic_panel(
    kind: str, seed: int = 0, n_lags: int = 1, win_effect: float = 0.0
) -> tuple[pd.DataFrame, float]:
    """Unit-days where sentiment responds to the lag-0 talent update (rational) or to the raw
    surprise (recency). k = 50; exposure varies over the season, which identifies the split."""
    rng = np.random.default_rng(seed)
    k = 50.0
    rows = []
    for p in range(150):
        n_pre = 0.0
        level = rng.normal()
        for d in range(60):
            s = rng.normal()
            win = float(rng.random() < 1 / (1 + np.exp(-1.5 * s)))
            n = 4.0
            u = s / (n_pre + n + k)
            scale_mid = 100 + k
            signal = u * scale_mid if kind == "rational" else s
            rows.append(
                {
                    "player_id": str(p),
                    "unit": f"F|{p}",
                    "fan_day": pd.Timestamp("2026-04-01") + pd.Timedelta(days=d),
                    "u_l0": u,
                    "s_l0": s,
                    "played_l0": 1.0,
                    "team_win_l0": win,
                    "sent": level + 0.2 * signal + win_effect * win + rng.normal(0, 0.3),
                    "n_mentions": 3,
                }
            )
            n_pre += n
    df = pd.DataFrame(rows)
    for col in ("u", "s", "played", "team_win"):
        df[f"{col}_l1"] = df.groupby("player_id")[f"{col}_l0"].shift(1).fillna(0.0)
    return df, 100 + k


def test_overreaction_index_rational_vs_recency():
    rational, scale = _synthetic_panel("rational")
    oi, _, _ = rx.oi_from(rx.fit_overreaction(rational, 1), 1, scale)
    assert abs(oi) < 0.15
    recency, scale = _synthetic_panel("recency")
    oi, _, b_s = rx.oi_from(rx.fit_overreaction(recency, 1), 1, scale)
    assert oi == pytest.approx(1.0, abs=0.15)
    assert b_s == pytest.approx(0.2, abs=0.03)


def test_block_bootstrap_runs():
    panel, scale = _synthetic_panel("recency")
    draws = rx.block_bootstrap_oi(panel, 1, scale, n_boot=5, seed=1)
    assert draws.shape == (5,) and np.all(np.isfinite(draws))


def test_team_win_control_removes_hedonic_bias():
    """Rational fans who also enjoy wins: player surprise correlates with the team winning, so
    without the win control the hedonic part shows up as overreaction."""
    panel, scale = _synthetic_panel("rational", seed=3, win_effect=0.3)
    oi_ctrl, _, _ = rx.oi_from(rx.fit_overreaction(panel, 1, control_win=True), 1, scale)
    oi_raw, _, _ = rx.oi_from(rx.fit_overreaction(panel, 1, control_win=False), 1, scale)
    assert abs(oi_ctrl) < 0.15
    assert oi_raw > abs(oi_ctrl) + 0.15


def _cr1_data():
    rng = np.random.default_rng(7)
    n, units, G = 120, 12, 6
    unit = rng.integers(0, units, n)
    cl = unit % G
    X = rng.normal(size=(n, 2))
    w = rng.uniform(0.5, 3, n)
    y = rng.normal(size=units)[unit] + X @ [0.4, -0.2] + rng.normal(0, 1, n)
    return y, X, unit, w, cl


def test_cr1_counts_absorbed_fixed_effects_in_the_df():
    """Owner ruling 2026-12-21: keep the cautious CR1 factor G/(G-1) (n-1)/(n-k) with k
    counting the absorbed unit effects, i.e. what the dummy regression gives."""
    y, X, unit, w, cl = _cr1_data()
    res = rx.within_wls(y, X, unit, w, cl, ["a", "b"])
    sw = np.sqrt(w)
    D = np.column_stack([X, np.eye(unit.max() + 1)[unit]]) * sw[:, None]
    bread = np.linalg.pinv(D.T @ D)
    e = y * sw - D @ (bread @ D.T @ (y * sw))
    G = cl.max() + 1
    scores = np.stack([(D[cl == g] * e[cl == g, None]).sum(0) for g in range(G)])
    n, k = D.shape
    vcov = G / (G - 1) * (n - 1) / (n - k) * bread @ scores.T @ scores @ bread
    np.testing.assert_allclose(res.se, np.sqrt(np.diag(vcov))[:2], rtol=1e-10)
    np.testing.assert_allclose(res.se, [0.13211404, 0.09348927], rtol=1e-7)


def test_ols_cr1_factor_pinned():
    from fansent import accuracy

    y, X, _, _, cl = _cr1_data()
    _, se = accuracy.ols_cr1(y, X, cl)
    np.testing.assert_allclose(se, [0.32044403, 0.14154429, 0.07357843], rtol=1e-7)


def _gamelogs(data_dir, label, dates):
    gl = rx.gamelog_dir(data_dir, label)
    gl.mkdir(parents=True)
    splits = [
        {"date": d, "player": {"id": 1}, "team": {"id": 147}, "stat": {}, "gameType": "R"}
        for d in dates
    ]
    (gl / "1_hitting.json").write_text(json.dumps({"stats": [{"splits": splits}]}))


def test_open_run_records_data_season_and_commit(tmp_path, monkeypatch):
    _gamelogs(tmp_path, 2026, ["2026-04-01", "2026-09-28"])
    monkeypatch.setattr(rx, "analysis_commit", lambda: ("abc123", True))
    assert rx.open_run(tmp_path, 2026, False) == {
        "season": 2026,
        "confirmatory": False,
        "analysis_commit": "abc123",
        "analysis_dirty": True,
    }
    with pytest.raises(SystemExit, match="2026 is exploratory"):
        rx.open_run(tmp_path, 2026, True)


def test_open_run_confirmatory_seasons(tmp_path, monkeypatch):
    _gamelogs(tmp_path, 2025, ["2025-04-01"])
    monkeypatch.setattr(rx, "analysis_commit", lambda: ("abc123", False))
    with pytest.raises(SystemExit, match="pass --confirmatory"):
        rx.open_run(tmp_path, 2025, False)
    meta = rx.open_run(tmp_path, 2025, True)
    assert meta["season"] == 2025 and meta["confirmatory"] is True
    monkeypatch.setattr(rx, "analysis_commit", lambda: ("abc123", True))
    with pytest.raises(SystemExit, match="committed analysis code"):
        rx.open_run(tmp_path, 2025, True)


def test_open_run_reads_the_season_from_the_game_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "analysis_commit", lambda: ("abc123", False))
    _gamelogs(tmp_path, 2025, ["2024-05-01"])
    with pytest.raises(SystemExit, match="game logs are from 2024"):
        rx.open_run(tmp_path, 2025, True)
    _gamelogs(tmp_path, 2023, ["2023-05-01", "2024-05-01"])
    with pytest.raises(SystemExit, match="span \\[2023, 2024\\]"):
        rx.open_run(tmp_path, 2023, True)


def test_analysis_commit_in_and_outside_a_checkout(monkeypatch):
    commit, dirty = rx.analysis_commit()
    assert len(commit) == 40 and int(commit, 16) >= 0 and isinstance(dirty, bool)

    def no_git(*a, **k):
        raise OSError("git not found")

    monkeypatch.setattr(rx.subprocess, "run", no_git)
    assert rx.analysis_commit() == ("unknown", True)


def test_analysis_commit_refuses_a_foreign_enclosing_repo(monkeypatch, tmp_path):
    real = rx.subprocess.run

    def other_toplevel(cmd, *a, **k):
        if "--show-toplevel" in cmd:
            return rx.subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}\n", stderr="")
        return real(cmd, *a, **k)

    monkeypatch.setattr(rx.subprocess, "run", other_toplevel)
    assert rx.analysis_commit() == ("unknown", True)
    _gamelogs(tmp_path, 2025, ["2025-04-01"])
    with pytest.raises(SystemExit, match="commit unknown"):
        rx.open_run(tmp_path, 2025, True)


def _git(root, *args):
    cmd = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def test_prereg_record_digest_and_match_with_commit(tmp_path):
    doc = tmp_path / rx.PREREG_FILE
    doc.parent.mkdir()
    doc.write_text("Status: DRAFT\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "prereg")
    head = _git(tmp_path, "rev-parse", "HEAD")
    digest = hashlib.sha256(b"Status: DRAFT\n").hexdigest()
    assert rx.prereg_record(head, tmp_path) == {
        "prereg_sha256": digest,
        "prereg_matches_commit": True,
    }
    doc.write_text("Status: FROZEN\n")
    edited = rx.prereg_record(head, tmp_path)
    assert edited["prereg_sha256"] == hashlib.sha256(b"Status: FROZEN\n").hexdigest()
    assert edited["prereg_matches_commit"] is False
    assert rx.prereg_record("unknown", tmp_path)["prereg_matches_commit"] is False
    doc.unlink()
    assert rx.prereg_record(head, tmp_path) == {
        "prereg_sha256": "missing",
        "prereg_matches_commit": False,
    }


def test_open_run_records_prereg_only_on_confirmatory_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "analysis_commit", lambda: ("abc123", False))
    seen = []
    record = {"prereg_sha256": "d1", "prereg_matches_commit": True}
    monkeypatch.setattr(rx, "prereg_record", lambda c: seen.append(c) or record)
    _gamelogs(tmp_path, 2025, ["2025-04-01"])
    assert rx.open_run(tmp_path, 2025, True).items() >= record.items()
    assert seen == ["abc123"]
    _gamelogs(tmp_path, 2026, ["2026-04-01"])
    assert "prereg_sha256" not in rx.open_run(tmp_path, 2026, False)


def test_unconfirmed_season_error_points_at_the_freeze(tmp_path):
    with pytest.raises(SystemExit, match="after the pre-registration .* is frozen"):
        rx.open_run(tmp_path, 2025, False)
