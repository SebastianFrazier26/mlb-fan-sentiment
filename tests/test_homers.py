import numpy as np
import pandas as pd
import pytest

from fansent import homers


def _wk(gap: float, slope_gap: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(200):
        for w in range(10):
            v = rng.normal()
            news = rng.normal()
            week = pd.Timestamp("2026-04-06") + pd.Timedelta(weeks=w)
            base = {
                "player_id": str(p),
                "week": week,
                "group": "hitting",
                "n_mentions": 5,
                "vz_l0": v,
                "vz_l1": 0.0,
                "vz_l2": 0.0,
                "vz_l3": 0.0,
                "n_l0": 20.0,
            }
            rows.append(
                {**base, "fanbase": "baseball", "sent": news + 0.1 * v + rng.normal(0, 0.1)}
            )
            rows.append(
                {
                    **base,
                    "fanbase": "Team",
                    "sent": news + gap + (0.1 + slope_gap) * v + rng.normal(0, 0.1),
                }
            )
    return pd.DataFrame(rows)


def test_pairs_level_and_reaction_gap():
    p = homers.pairs(_wk(0.2, 0.05))
    assert len(p) == 2000
    g, se, n = homers.level_gap(p)
    assert g == pytest.approx(0.2, abs=0.02) and se > 0 and n == 2000
    rg, rse, _ = homers.reaction_gap(p)
    assert rg == pytest.approx(0.05, abs=0.02) and rse > 0


def test_pairs_min_mentions():
    wk = _wk(0.0, 0.0)
    wk.loc[wk["fanbase"] == "baseball", "n_mentions"] = 2
    assert homers.pairs(wk).empty


def _write(path, meta):
    pd.Series(meta).to_csv(path, header=False)


def _data(tmp_path):
    from fansent import reaction

    d = tmp_path / "data"
    gl = reaction.gamelog_dir(d, 2026)
    gl.mkdir(parents=True)
    (gl / "1_hitting.json").write_text("{}")
    for name in ("sentiment.csv", "texts.csv", "players.csv", "player_teams.csv"):
        (d / name).write_text(f"{name}\n")
    return d


def _run(season=2026, confirmatory=False, commit="abc123"):
    return {
        "season": season,
        "confirmatory": confirmatory,
        "analysis_commit": commit,
        "analysis_dirty": False,
    }


def _s2(out, data, run=None, **over):
    from fansent import skill_luck

    kw = {
        "cutoff_hour": 5,
        "explicit_only": False,
        "sentiment_file": "sentiment.csv",
        "min_mentions": skill_luck.REGISTERED_MIN_MENTIONS,
        "n_boot": 999,
        "seed": 0,
    }
    skill_luck.write_meta(out, data, run or _run(), **(kw | over))


def test_check_runs_accepts_registered_and_refuses_mismatch(tmp_path):
    from fansent import reaction

    data = _data(tmp_path)
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    s1.mkdir()
    s2.mkdir()
    with pytest.raises(SystemExit, match="s1_meta.csv missing"):
        homers.check_runs(s1, s2, _run(), data)
    digest = reaction.input_digest(data, 2026, reaction.s1_input_files())
    good1 = reaction.registered_s1_meta(2026) | {"alignment": "not run", "inputs_sha256": digest}
    _write(s1 / "s1_meta.csv", good1)
    with pytest.raises(SystemExit, match="s2_meta.csv missing"):
        homers.check_runs(s1, s2, _run(), data)
    _s2(s2, data)
    homers.check_runs(s1, s2, _run(), data)
    with pytest.raises(SystemExit, match="season=2026 \\(need 2024\\)"):
        homers.check_runs(s1, s2, _run(2024), data)
    for field, value in [
        ("explicit_only", True),
        ("sentiment_file", "sentiment_vader.csv"),
        ("value", "xwraa"),
        ("min_mentions", 3),
        ("n_boot", 2),
    ]:
        _write(s1 / "s1_meta.csv", good1 | {field: value})
        with pytest.raises(SystemExit, match=f"react \\(S1\\) run: {field}="):
            homers.check_runs(s1, s2, _run(), data)
    _write(s1 / "s1_meta.csv", good1)
    for field, value in [
        ("cutoff_hour", 4),
        ("explicit_only", True),
        ("sentiment_file", "sentiment_vader.csv"),
        ("min_mentions", 5),
        ("n_boot", 50),
    ]:
        _s2(s2, data, **{field: value})
        with pytest.raises(SystemExit, match=f"skill-luck \\(S2\\) run: .*{field}="):
            homers.check_runs(s1, s2, _run(), data)


def test_check_runs_refuses_another_copy_of_the_data(tmp_path):
    from fansent import reaction

    data = _data(tmp_path)
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    s1.mkdir()
    s2.mkdir()
    digest = reaction.input_digest(data, 2026, reaction.s1_input_files())
    _write(s1 / "s1_meta.csv", reaction.registered_s1_meta(2026) | {"inputs_sha256": digest})
    _s2(s2, data)
    homers.check_runs(s1, s2, _run(), data)
    (data / "texts.csv").write_text("other copy\n")
    with pytest.raises(SystemExit, match="react \\(S1\\) run: inputs_sha256="):
        homers.check_runs(s1, s2, _run(), data)
    (data / "texts.csv").write_text("texts.csv\n")
    homers.check_runs(s1, s2, _run(), data)
    (reaction.gamelog_dir(data, 2026) / "2_pitching.json").write_text("{}")
    with pytest.raises(SystemExit, match="inputs_sha256="):
        homers.check_runs(s1, s2, _run(), data)


def test_homers_bootstrap_fixed_at_registered_draws(tmp_path):
    with pytest.raises(SystemExit, match="999 draws too \\(got 50\\)"):
        homers.run(tmp_path, 2026, False, tmp_path, tmp_path, tmp_path / "o", n_boot=50)


def test_input_digest_ignores_stray_files_in_gamelog_dir(tmp_path):
    from fansent import reaction

    data = _data(tmp_path)
    before = reaction.input_digest(data, 2026, reaction.s1_input_files())
    (reaction.gamelog_dir(data, 2026) / ".DS_Store").write_bytes(b"\x00\x01")
    assert reaction.input_digest(data, 2026, reaction.s1_input_files()) == before
    (reaction.gamelog_dir(data, 2026) / "2_pitching.json").write_text("{}")
    assert reaction.input_digest(data, 2026, reaction.s1_input_files()) != before


def test_check_runs_confirmatory_needs_confirmatory_runs_from_the_same_commit(tmp_path):
    from fansent import reaction

    data = _data(tmp_path)
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    s1.mkdir()
    s2.mkdir()
    digest = reaction.input_digest(data, 2026, reaction.s1_input_files())
    conf = _run(confirmatory=True)
    good1 = reaction.registered_s1_meta(2026, True) | {"inputs_sha256": digest} | conf
    _write(s1 / "s1_meta.csv", good1)
    _s2(s2, data, conf)
    homers.check_runs(s1, s2, conf, data)
    with pytest.raises(SystemExit, match="react \\(S1\\) run: confirmatory=True \\(need False\\)"):
        homers.check_runs(s1, s2, _run(), data)
    with pytest.raises(SystemExit, match="analysis_commit=abc123 \\(need def456\\)"):
        homers.check_runs(s1, s2, _run(confirmatory=True, commit="def456"), data)
    _write(s1 / "s1_meta.csv", good1 | {"analysis_dirty": True})
    with pytest.raises(SystemExit, match="analysis_dirty=True \\(need False\\)"):
        homers.check_runs(s1, s2, conf, data)
    _write(s1 / "s1_meta.csv", good1)
    _s2(s2, data, _run())
    with pytest.raises(SystemExit, match="skill-luck \\(S2\\) run: confirmatory=False"):
        homers.check_runs(s1, s2, conf, data)


def test_check_runs_refuses_runs_written_before_run_metadata(tmp_path):
    from fansent import reaction

    data = _data(tmp_path)
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    s1.mkdir()
    s2.mkdir()
    digest = reaction.input_digest(data, 2026, reaction.s1_input_files())
    old = reaction.registered_s1_meta(2026) | {"inputs_sha256": digest}
    del old["confirmatory"]
    _write(s1 / "s1_meta.csv", old)
    _s2(s2, data)
    with pytest.raises(SystemExit, match="confirmatory=<missing>"):
        homers.check_runs(s1, s2, _run(), data)
