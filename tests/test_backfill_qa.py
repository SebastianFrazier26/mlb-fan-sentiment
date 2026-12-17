import hashlib

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from fansent import backfill_qa as qa
from fansent.util import PLAYER_TEAMS_FILE, PLAYERS_FILE, RELEVANCE_FILE, TEXTS_FILE


def _days():
    rows = [
        # fanbase, player, day, n, group
        ("CHICubs", "1", "2026-04-06", 4, "hitting"),
        ("CHICubs", "1", "2026-04-07", 1, "hitting"),
        ("CHICubs", "1", "2026-04-14", 2, "hitting"),
        ("CHICubs", "2", "2026-04-06", 5, "pitching"),
        ("baseball", "1", "2026-04-08", 3, "hitting"),
        ("baseball", "2", "2026-04-06", 1, "pitching"),
    ]
    d = pd.DataFrame(rows, columns=["fanbase", "player_id", "fan_day", "n_mentions", "group"])
    d["fan_day"] = pd.to_datetime(d["fan_day"])
    d["team_id"] = 112
    return d


def _teams():
    return pd.DataFrame(
        {
            "player_id": ["1", "1", "1", "2", "2", "2"],
            "team_id": [112, 112, 112, 112, 112, 111],
            "week_start": ["2026-03-30", "2026-04-06", "2026-04-13"] * 2,
        }
    )


def _value(counts, scope, group, count):
    c = counts[(counts.scope == scope) & (counts.group == group) & (counts["count"] == count)]
    return c["value"].item()


def test_scope_counts_days_weeks_pairs_trades():
    c = qa.scope_counts(_days(), _teams())
    assert _value(c, "team_subs", "hitting", "mentions") == 7
    assert _value(c, "team_subs", "hitting", "player_days") == 3
    assert _value(c, "team_subs", "hitting", "player_weeks") == 2
    assert _value(c, "team_subs", "hitting", "units") == 1
    assert _value(c, "baseball", "pitching", "player_days") == 1
    # Player 1, week of 04-06: 5 own-sub and 3 r/baseball mentions. Player 2 has 1 in r/baseball.
    assert _value(c, "pairs", "hitting", "pairs") == 1
    assert _value(c, "pairs", "pitching", "pairs") == 0
    assert _value(c, "trades", "all", "events") == 1


def test_fanbase_counts_pool_groups():
    f = qa.fanbase_counts(_days()).set_index("fanbase")
    assert f.loc["CHICubs", ["mentions", "player_days", "player_weeks", "units"]].tolist() == [
        12,
        4,
        3,
        2,
    ]


def test_one_season_power_matches_normal_approximation():
    assert qa.one_season_power(1.96, 1.0) == pytest.approx(0.5, abs=1e-3)
    assert qa.one_season_power(-3.5, 1.0) == pytest.approx(norm.cdf(3.5 - 1.96), abs=1e-3)
    assert qa.one_season_power(3.0, 4.0) == pytest.approx(qa.one_season_power(6.0, 1.0))
    assert qa.one_season_power(3.0, 1.0, shrink=0.5) == pytest.approx(qa.one_season_power(1.5, 1.0))
    assert qa.one_season_power(3.0, 0.0) == 0.0


def test_replication_power_is_product_over_seasons():
    p = [qa.one_season_power(3.5, r) for r in (1.0, 0.8)]
    assert qa.replication_power(3.5, [1.0, 0.8]) == pytest.approx(np.prod(p))


def test_power_table_scales_by_the_analysis_basis():
    ref = qa.scope_counts(_days(), _teams())
    half = ref.assign(value=np.where(ref["count"] == "player_days", ref["value"] / 2, ref["value"]))
    z = pd.DataFrame(
        {
            "analysis": ["A1", "A3", "A21", "ZZ"],
            "group": ["hitting", "hitting", "all", "hitting"],
            "label": ["", "", "", ""],
            "z": [4.0, 4.0, 3.0, 9.0],
        }
    )
    t = qa.power_table(z, ref, {2025: ref, 2024: half}).set_index("analysis")
    assert list(t.index) == ["A1", "A3", "A21"]
    assert t.loc["A1", "ratio_2024"] == pytest.approx(0.5)
    assert t.loc["A3", "ratio_2024"] == pytest.approx(1.0)
    assert t.loc["A21", "ratio_2025"] == pytest.approx(1.0)
    assert t.loc["A1", "p_all_1.0"] == pytest.approx(
        qa.one_season_power(4.0, 1.0) * qa.one_season_power(4.0, 0.5)
    )
    assert t.loc["A1", "p_2024_0.5"] == pytest.approx(qa.one_season_power(4.0, 0.5, 0.5))


def test_load_z_ref_reads_group_from_label(tmp_path):
    path = tmp_path / "z.csv"
    path.write_text(
        "analysis,label,z2026\nA4,team subs pitching OI,3.5\nA21,,2.7\nA6,hitting,0.6\n"
    )
    z = qa.load_z_ref(path)
    assert z["group"].tolist() == ["pitching", "all", "hitting"]
    assert z["z"].tolist() == [3.5, 2.7, 0.6]


def test_run_never_needs_sentiment_and_applies_relevance_and_own_team(tmp_path):
    # 2026-04-07 18:00 UTC is a Tuesday afternoon in Chicago.
    t0 = int(pd.Timestamp("2026-04-07 18:00", tz="UTC").timestamp())
    texts = pd.DataFrame(
        {
            "text_id": ["a", "b", "c", "d"],
            "source": ["reddit_arctic"] * 4,
            "subreddit": ["CHICubs", "CHICubs", "CHICubs", "baseball"],
            "date": ["2026-04-07"] * 4,
            "created_utc": [t0, t0 + 60, t0 + 120, t0],
            "player_id": ["1", "1", "9", "1"],
            "player_name": ["x"] * 4,
            "text": ["never read"] * 4,
        }
    )
    texts.to_csv(tmp_path / TEXTS_FILE, index=False)
    pd.DataFrame(
        {
            "text_id": ["a", "b", "c", "d"],
            "player_id": ["1", "1", "9", "1"],
            "p_relevant": [0.9, 0.1, 0.9, 0.9],
            "kept": [1, 0, 1, 1],
        }
    ).to_csv(tmp_path / RELEVANCE_FILE, index=False)
    pd.DataFrame(
        {
            "player_id": ["1", "9"],
            "team_id": [112, 111],
            "week_start": ["2026-04-06", "2026-04-06"],
        }
    ).to_csv(tmp_path / PLAYER_TEAMS_FILE, index=False)
    pd.DataFrame({"player_id": ["1", "9"], "is_pitcher": [False, True]}).to_csv(
        tmp_path / PLAYERS_FILE, index=False
    )
    scope, fanbase = qa.run(tmp_path, tmp_path / "qa")
    # b is relevance-dropped; c is a Red Sox player in the Cubs sub (own-team rule).
    assert _value(scope, "team_subs", "hitting", "mentions") == 1
    assert _value(scope, "baseball", "hitting", "mentions") == 1
    assert not ((scope.scope == "team_subs") & (scope.group == "pitching")).any()
    assert set(fanbase["fanbase"]) == {"CHICubs", "baseball"}
    assert (tmp_path / "qa" / "qa_scope_counts.csv").exists()


def test_file_manifest_hashes_bytes_and_flags_missing(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"x,y\n1,2\n")
    m = qa.file_manifest(tmp_path, ("a.csv", "b.csv")).set_index("file")
    assert m.loc["a.csv", ["bytes", "lines"]].tolist() == [8, 2]
    assert m.loc["a.csv", "sha256"] == hashlib.sha256(b"x,y\n1,2\n").hexdigest()
    assert m.loc["b.csv", "sha256"] == "missing"
