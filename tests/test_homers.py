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


def test_check_runs_accepts_registered_and_refuses_mismatch(tmp_path):
    from fansent import reaction, skill_luck

    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    s1.mkdir()
    s2.mkdir()
    with pytest.raises(SystemExit, match="s1_meta.csv missing"):
        homers.check_runs(s1, s2, 2026)
    good1 = reaction.registered_s1_meta(2026) | {"alignment": "not run", "seed": 0}
    good2 = skill_luck.registered_s2_meta(2026) | {"seed": 0}
    _write(s1 / "s1_meta.csv", good1)
    with pytest.raises(SystemExit, match="s2_meta.csv missing"):
        homers.check_runs(s1, s2, 2026)
    _write(s2 / "s2_meta.csv", good2)
    homers.check_runs(s1, s2, 2026)
    with pytest.raises(SystemExit, match="season=2026 \\(need 2024\\)"):
        homers.check_runs(s1, s2, 2024)
    for field, value in [
        ("explicit_only", True),
        ("sentiment_file", "sentiment_vader.csv"),
        ("value", "xwraa"),
        ("min_mentions", 3),
        ("n_boot", 2),
    ]:
        _write(s1 / "s1_meta.csv", good1 | {field: value})
        with pytest.raises(SystemExit, match=f"react \\(S1\\) run: {field}="):
            homers.check_runs(s1, s2, 2026)
    _write(s1 / "s1_meta.csv", good1)
    _write(s2 / "s2_meta.csv", good2 | {"season": 2024})
    with pytest.raises(SystemExit, match="skill-luck \\(S2\\) run: season=2024"):
        homers.check_runs(s1, s2, 2026)


def test_skill_luck_meta_round_trips(tmp_path):
    from fansent import reaction, skill_luck

    skill_luck.write_meta(tmp_path, 2026, skill_luck.REGISTERED_MIN_MENTIONS, 999, 0)
    expected = skill_luck.registered_s2_meta(2026)
    reaction.require_meta(tmp_path, skill_luck.S2_META_FILE, expected, "S2")
    skill_luck.write_meta(tmp_path, 2026, 5, 999, 0)
    with pytest.raises(SystemExit, match="min_mentions=5"):
        reaction.require_meta(tmp_path, skill_luck.S2_META_FILE, expected, "S2")
