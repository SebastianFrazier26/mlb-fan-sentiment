"""End-to-end checks of the S1 robustness switches (R2-R6) and the fan-accuracy test on a
small synthetic season: one fanbase (r/CHICubs, team 112) plus r/baseball; also the run
metadata every S3-S6 run writes."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from fansent import accuracy, context, fanbase_rank, homers, reaction, skill_luck, trades
from fansent import daypanel as dp

TEAM = 112
START, N_DAYS = pd.Timestamp("2026-04-01"), 160


def _mentions(rng, texts, sent, attr, tid, pid, date, signal, offset_days):
    # 23:00 Chicago time on the fan-day (UTC-5 in summer) -> 04:00 UTC the next day.
    created = date + pd.Timedelta(hours=28) - pd.Timedelta(days=offset_days)
    for _ in range(int(rng.integers(1, 5))):
        for sub in ("CHICubs",) + (("baseball",) if rng.random() < 0.3 else ()):
            tid += 1
            texts.append(
                {
                    "text_id": f"t{tid}",
                    "player_id": pid,
                    "created_utc": int(created.tz_localize("UTC").timestamp()),
                }
            )
            sent.append(
                {
                    "text_id": f"t{tid}",
                    "source": dp.REDDIT_SOURCE,
                    "subreddit": sub,
                    "player_id": pid,
                    "compound": float(np.clip(signal + rng.normal(0, 0.3), -1, 1)),
                }
            )
            kind = "explicit" if rng.random() < 0.7 else "reply_inherited"
            attr.append({"text_id": f"t{tid}", "player_id": pid, "attribution": kind})
    return tid


def _season(tmp_path, seed=0, comment_offset_days=0, n_hit=24, n_pitch=16):
    """Writes a data dir. Sentiment on a fan-day follows the z-scored value of that day's game
    (plus a player-level talent signal); comment_offset_days moves every comment that many
    days earlier, which is what a broken fan-day alignment would look like."""
    rng = np.random.default_rng(seed)
    gl = tmp_path / "raw" / "mlb" / "gamelogs" / "2026"
    gl.mkdir(parents=True)
    players, texts, sent, attr, sc = [], [], [], [], []
    tid = 0
    for i in range(n_hit + n_pitch):
        pid = str(1000 + i)
        pitcher = i >= n_hit
        players.append({"player_id": pid, "is_pitcher": pitcher, "full_name": f"P {pid}"})
        talent = rng.normal(0, 0.03)
        splits = []
        for d in range(N_DAYS):
            date = START + pd.Timedelta(days=d)
            off = (pitcher and d % 5 != i % 5) or (not pitcher and rng.random() < 0.1)
            if off:
                # Off-day chatter, so the day before a start has rows (the R6 lead needs them).
                if rng.random() < 0.4:
                    tid = _mentions(rng, texts, sent, attr, tid, pid, date, 5 * talent, 0)
                continue
            if pitcher:
                er = int(rng.poisson(max(0.3, 2.5 - 30 * talent)))
                stat = {"outs": 18, "battersFaced": 24, "earnedRuns": er, "hits": er + 3}
                good = -er
            else:
                hr = int(rng.random() < 0.08 + talent)
                h = hr + int(rng.binomial(3, 0.22 + talent))
                stat = {"plateAppearances": 4, "atBats": 4, "hits": h, "homeRuns": hr}
                good = h + 2 * hr
                for pa in range(4):
                    sc.append(
                        {
                            "game_date": date.date().isoformat(),
                            "batter": pid,
                            "pitcher": str(1000 + n_hit + pa % n_pitch),
                            "woba_denom": 1,
                            "woba_value": 0.9 if pa < h else 0.0,
                            "estimated_woba_using_speedangle": (0.7 if pa < h else 0.1)
                            + rng.normal(0, 0.05),
                        }
                    )
            splits.append(
                {
                    "player": {"id": int(pid)},
                    "date": date.date().isoformat(),
                    "gameType": "R",
                    "team": {"id": TEAM},
                    "isWin": bool(rng.random() < 0.5),
                    "stat": stat,
                }
            )
            signal = 0.35 * np.tanh(good - (3 if pitcher else 1)) + 5 * talent
            tid = _mentions(rng, texts, sent, attr, tid, pid, date, signal, comment_offset_days)
        group = "pitching" if pitcher else "hitting"
        (gl / f"{pid}_{group}.json").write_text(json.dumps({"stats": [{"splits": splits}]}))
    weeks = pd.date_range(START - pd.Timedelta(days=START.weekday()), periods=26, freq="7D")
    pd.DataFrame(players).to_csv(tmp_path / "players.csv", index=False)
    pd.DataFrame(
        [
            {"player_id": p["player_id"], "team_id": TEAM, "week_start": w.date().isoformat()}
            for p in players
            for w in weeks
        ]
    ).to_csv(tmp_path / "player_teams.csv", index=False)
    pd.DataFrame(texts).to_csv(tmp_path / "texts.csv", index=False)
    s = pd.DataFrame(sent)
    s.to_csv(tmp_path / "sentiment.csv", index=False)
    s.assign(compound=-s["compound"]).to_csv(tmp_path / "sentiment_flipped.csv", index=False)
    pd.DataFrame(attr).to_csv(tmp_path / "reddit_attribution.csv", index=False)
    pd.DataFrame(sc).to_csv(tmp_path / "statcast_pa.csv", index=False)
    return tmp_path


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    return _season(tmp_path_factory.mktemp("season"))


def _react(data_dir, out, **variant):
    res = reaction.run(data_dir, 2026, n_boot=2, out_dir=out, variant=reaction.Variant(**variant))
    return res.set_index(["analysis", "label"])


def test_registered_run_has_no_r6_rows(season, tmp_path):
    res = _react(season, tmp_path)
    assert "R6" not in res.index.get_level_values(0)
    assert res.loc[("A1", "hitting b_0"), "z"] > 3
    meta = pd.read_csv(tmp_path / "s1_meta.csv", header=None, index_col=0)[1]
    assert meta["value"] == "wraa" and meta["lead_placebo"] == "False"
    digest = reaction.input_digest(season, 2026, reaction.s1_input_files())
    assert meta["inputs_sha256"] == digest
    assert meta["data_dir"] == str(season.resolve())
    commit, _ = reaction.analysis_commit()
    assert meta["season"] == "2026" and meta["confirmatory"] == "False"
    assert meta["analysis_commit"] == commit and meta["analysis_dirty"] in ("True", "False")


def test_lead_placebo_null_when_aligned_and_fires_when_shifted(season, tmp_path):
    res = _react(season, tmp_path / "ok", lead_placebo=True)
    for grp in ("hitting", "pitching"):
        row = res.loc[("R6", f"{grp} lead b_-1")]
        assert abs(row["z"]) < 3
        assert row["family"] == "R6" and np.isnan(row["q_bh"])
    # BH over F1 is unchanged by the placebo rows.
    base = _react(season, tmp_path / "base")
    f1 = base[base["family"] == "F1"]
    np.testing.assert_allclose(res.loc[f1.index, "q_bh"], f1["q_bh"])

    shifted = _season(tmp_path / "shifted", comment_offset_days=1)
    bad = _react(shifted, tmp_path / "bad", lead_placebo=True)
    assert bad.loc[("R6", "hitting lead b_-1"), "z"] > 5


def _alignment(out):
    return pd.read_csv(out / "s1_meta.csv", header=None, index_col=0)[1]["alignment"]


def test_alignment_gate_passes_aligned_and_fails_shifted(season, tmp_path):
    ok = _react(season, tmp_path / "ok", lead_placebo=True)
    assert ok.loc[("R6", "hitting lead b_-1"), "gate"] == "pass"
    assert _alignment(tmp_path / "ok") == "pass"
    f1 = ok[ok["family"].isin(["F1", "F1s"])]
    assert (f1["alignment"] == "pass").all() and f1["alignment_passed"].all()
    base = _react(season, tmp_path / "base")
    assert _alignment(tmp_path / "base") == "not run"
    assert (base["alignment"] == "not run").all() and not base["alignment_passed"].any()

    shifted = _season(tmp_path / "shifted", comment_offset_days=1)
    bad = _react(shifted, tmp_path / "bad", lead_placebo=True)
    row = bad.loc[("R6", "hitting lead b_-1")]
    assert row["gate"] == "fail" and abs(row["lead_share"]) > reaction.GATE_RATIO
    assert _alignment(tmp_path / "bad") == "fail"
    assert bad.loc[("A1", "hitting b_0"), "alignment"] == "fail"
    assert not bad.loc[("A4", "team subs hitting OI"), "alignment_passed"]


@pytest.mark.parametrize(
    ("lead", "se", "b0", "result"),
    [
        (0.010, 0.002, 0.05, "fail"),  # z 5, 20% of b_0
        (0.004, 0.001, 0.05, "pass"),  # z 4 but only 8%: precise and small passes
        (0.010, 0.006, 0.05, "pass"),  # 20% but z 1.67: not significant
        (-0.010, 0.002, 0.05, "fail"),  # a large negative lead is misalignment too
        (0.010, 0.0052, 0.05, "pass"),  # z 1.92, p 0.054
        (0.010, 0.002, 0.0, "fail"),  # b_0 = 0: any significant lead fails
        (0.001, 0.002, 0.0, "pass"),  # b_0 = 0, lead not significant
        (0.010, 0.0, 0.05, "undefined"),
        (0.010, float("nan"), 0.05, "undefined"),
        (float("nan"), 0.002, 0.05, "undefined"),
        (0.010, 0.002, float("nan"), "undefined"),
    ],
)
def test_alignment_gate_rule(lead, se, b0, result):
    assert reaction.alignment_gate(lead, se, b0) == result


@pytest.mark.parametrize(
    ("gate", "season"),
    [
        ({"hitting": "pass", "pitching": "fail"}, "fail"),
        ({"hitting": "undefined", "pitching": "pass"}, "undefined"),
        ({"hitting": "pass", "pitching": "pass"}, "pass"),
        ({}, "not run"),
    ],
)
def test_every_s1_row_carries_the_season_gate(gate, season):
    res = pd.DataFrame(
        {
            "analysis": ["A1", "A2", "A4", "A5u"],
            "label": ["hitting b_0", "pitching b_0", "team subs hitting OI", "x pitching OI"],
            "family": ["F1", "F1", "F1", "F1s"],
        }
    )
    out = reaction.mark_alignment(res, gate)
    assert (out["alignment"] == season).all()
    assert (out["alignment_passed"] == (season == "pass")).all()
    expected = [gate.get(g, "not run") for g in ("hitting", "pitching", "hitting", "pitching")]
    assert list(out["group_gate"]) == expected


def test_season_alignment_and_undefined_not_passed():
    assert reaction.season_alignment({}) == "not run"
    assert reaction.season_alignment({"h": "pass", "p": "pass"}) == "pass"
    assert reaction.season_alignment({"h": "undefined", "p": "pass"}) == "undefined"
    assert reaction.season_alignment({"h": "undefined", "p": "fail"}) == "fail"
    assert reaction.alignment_passed("pass")
    for result in ("fail", "undefined", "not run"):
        assert not reaction.alignment_passed(result)
    # Settled by the owner 2026-12-21: no switch left that could make undefined pass.
    assert not hasattr(reaction, "UNDEFINED_GATE_COUNTS_AS_PASS")


def test_explicit_only_drops_reply_inherited(season):
    all_m = reaction.load_inputs(season)["mentions"]
    explicit = reaction.load_inputs(season, explicit_only=True)["mentions"]
    attr = pd.read_csv(season / "reddit_attribution.csv", dtype={"player_id": str})
    n_explicit = int((attr["attribution"] == "explicit").sum())
    assert len(explicit) == n_explicit < len(all_m)


def test_duplicate_relevance_keys_fail_loudly(tmp_path):
    data = _season(tmp_path / "d", n_hit=2, n_pitch=1)
    s = pd.read_csv(data / "sentiment.csv", dtype={"player_id": str})
    rel = s[["text_id", "player_id"]].assign(kept=1)
    rel.to_csv(data / "relevance.csv", index=False)
    n = len(reaction.load_inputs(data)["mentions"])
    rel.iloc[:3].assign(kept=0).to_csv(data / "relevance.csv", index=False)
    assert len(reaction.load_inputs(data)["mentions"]) == n - 3
    pd.concat([rel, rel.iloc[:2]]).to_csv(data / "relevance.csv", index=False)
    with pytest.raises(SystemExit, match="2 duplicated"):
        reaction.load_inputs(data)


def test_duplicate_sentiment_keys_fail_loudly(tmp_path):
    data = _season(tmp_path / "d", n_hit=2, n_pitch=1)
    n = len(reaction.load_inputs(data)["mentions"])
    s = pd.read_csv(data / "sentiment.csv", dtype={"player_id": str})
    pd.concat([s, s.iloc[:4]]).to_csv(data / "sentiment_dup.csv", index=False)
    with pytest.raises(SystemExit, match="sentiment_dup.csv: 4 duplicated"):
        reaction.load_inputs(data, "sentiment_dup.csv")
    assert len(reaction.load_inputs(data)["mentions"]) == n


def test_sentiment_file_swaps_scorer(season, tmp_path):
    res = _react(season, tmp_path, sentiment_file="sentiment_flipped.csv")
    assert res.loc[("A1", "hitting b_0"), "z"] < -3


def test_min_mentions_drops_exactly_the_thin_fan_days(season, tmp_path):
    keys = ["fanbase", "player_id", "fan_day"]
    base, *_ = reaction.build(season, 2026, 7, 5)
    thin, *_ = reaction.build(season, 2026, 7, 5, variant=reaction.Variant(min_mentions=3))
    assert 0 < len(thin) < len(base) and thin["n_mentions"].min() >= 3
    expected = base[base["n_mentions"] >= 3].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(thin.sort_values(keys).reset_index(drop=True), expected)

    res = _react(season, tmp_path, min_mentions=3)
    sub = expected[(expected["fanbase"] != reaction.LEAGUE_FANBASE)]
    sub = sub[sub["group"] == "hitting"]
    fit = reaction.fit_daily_dl(sub, 7)
    row = res.loc[("A1", "hitting b_0")]
    assert row["n_obs"] == len(sub)
    assert row["estimate"] == pytest.approx(fit.coef[fit.names.index("vz_l0")], rel=1e-12)
    meta = pd.read_csv(tmp_path / "s1_meta.csv", header=None, index_col=0)[1]
    assert meta["min_mentions"] == "3" and int(meta["day_rows"]) == len(thin)


def test_xwraa_value_runs(season, tmp_path):
    res = _react(season, tmp_path, value="xwraa")
    assert res.loc[("A1", "hitting b_0"), "z"] > 3
    with pytest.raises(ValueError):
        _react(season, tmp_path, value="ops")


def test_game_xvalues_by_hand():
    games = pd.DataFrame(
        {
            "player_id": ["a", "p", "z"],
            "date": pd.to_datetime(["2026-05-01"] * 3),
            "group": ["hitting", "pitching", "hitting"],
            "v": [9.0, 9.0, 9.0],
            "n": [4.0, 4.0, 4.0],
        }
    )
    sc = pd.DataFrame(
        {
            "player_id": ["a", "b", "p"],
            "group": ["hitting", "hitting", "pitching"],
            "date": pd.to_datetime(["2026-05-01"] * 3),
            "xw_num": [2.0, 0.4, 2.4],
            "w_den": [4.0, 4.0, 8.0],
        }
    )
    out = dp.game_xvalues(games, sc).set_index("player_id")
    lg = 2.4 / 8
    assert "z" not in out.index
    assert out.loc["a", "v"] == pytest.approx((2.0 - lg * 4) / dp.WOBA_SCALE)
    assert out.loc["p", "v"] == pytest.approx(-(2.4 - lg * 8) / dp.WOBA_SCALE)


def test_daily_lags_leads():
    games = pd.DataFrame(
        {"player_id": ["a", "a"], "date": pd.to_datetime(["2026-05-03", "2026-05-04"]), "v": [1, 2]}
    )
    days = pd.DataFrame({"player_id": ["a"], "fan_day": pd.to_datetime(["2026-05-03"])})
    out = dp.daily_lags(games, days, ["v"], 0, n_leads=1).iloc[0]
    assert (out["v_l0"], out["v_f1"], out["played_f1"]) == (1.0, 2.0, 1.0)


def _units(kind, n=600, seed=0):
    rng = np.random.default_rng(seed)
    talent = rng.normal(0, 1, n)
    y1 = talent + rng.normal(0, 1, n)
    y2 = talent + rng.normal(0, 1, n)
    s1 = (talent if kind == "insight" else y1) + rng.normal(0, 0.5, n)
    return pd.DataFrame({"player_id": np.arange(n).astype(str), "s1": s1, "y1": y1, "y2": y2})


def test_accuracy_partial_slope_separates_insight_from_echo():
    echo = accuracy.stats(_units("echo"))
    assert abs(echo["slope"] / echo["se"]) < 3
    assert echo["r_s1_y1"] > 0.6 and echo["r_s1_y2"] > 0.2
    insight = accuracy.stats(_units("insight"))
    assert insight["slope"] / insight["se"] > 5 and insight["r_partial"] > 0.2


def test_accuracy_ols_cr1_matches_textbook_when_one_row_per_cluster():
    u = _units("echo", n=200, seed=1)
    X = u[["s1", "y1"]].to_numpy()
    beta, se = accuracy.ols_cr1(u["y2"].to_numpy(), X, u["player_id"].to_numpy())
    Xc = np.column_stack([np.ones(len(u)), X])
    ref = np.linalg.lstsq(Xc, u["y2"].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(beta, ref, atol=1e-10)
    assert np.all(se > 0)


def test_halves_floors():
    games = pd.DataFrame(
        {
            "player_id": ["a"] * 4 + ["b"] * 2,
            "date": pd.to_datetime(
                ["2026-05-01", "2026-06-01", "2026-07-02", "2026-08-01", "2026-05-01", "2026-08-01"]
            ),
            "v": [1.0, 1.0, 2.0, 0.0, 1.0, 1.0],
            "n": [60.0, 60.0, 60.0, 60.0, 200.0, 50.0],
        }
    )
    m = pd.DataFrame(
        {
            "fanbase": ["F"] * 25 + ["F"] * 25,
            "player_id": ["a"] * 25 + ["b"] * 25,
            "fan_day": pd.to_datetime(
                ["2026-06-15"] * 20 + ["2026-07-15"] * 5 + ["2026-06-15"] * 25
            ),
            "compound": [0.5] * 20 + [-1.0] * 5 + [0.1] * 25,
        }
    )
    out = accuracy.halves(m, games, "hitting", pd.Timestamp("2026-07-01"))
    assert out["player_id"].tolist() == ["a"]  # b misses the second-half exposure floor
    row = out.iloc[0]
    assert (row["s1"], row["y1"], row["y2"]) == (0.5, 2 / 120, 2 / 120)


def test_accuracy_run_end_to_end(season, tmp_path):
    res = accuracy.run(season, 2026, n_boot=5, out_dir=tmp_path)
    assert list(res["label"].str.split().str[0]) == ["hitting", "pitching"]
    assert (res["n_units"] > 10).all() and (res["family"] == "F7").all()
    assert res["r_s1_y1"].iloc[0] > 0
    assert (res["r_partial_boot_dropped"] == 0).all() and (res["tests_untestable"] == 0).all()
    meta = pd.read_csv(tmp_path / "s7_meta.csv", header=None, index_col=0)[1]
    assert meta["season"] == "2026" and meta["confirmatory"] == "False"
    with pytest.raises(SystemExit, match="pass --confirmatory"):
        accuracy.run(season, 2025, n_boot=0, out_dir=tmp_path)
    with pytest.raises(SystemExit, match="exploratory"):
        accuracy.run(season, 2026, confirmatory=True, n_boot=0, out_dir=tmp_path)


def test_boot_summary_counts_dropped_draws():
    se, lo, hi, dropped = reaction.boot_summary([1.0, 2.0, np.nan, 3.0, np.inf])
    assert dropped == 2 and se == pytest.approx(1.0)
    assert lo == pytest.approx(1.05) and hi == pytest.approx(2.95)
    assert np.isnan(reaction.boot_summary([])[0]) and reaction.boot_summary([])[3] == 0


def test_oi_rows_report_dropped_draws(season, tmp_path):
    res = _react(season, tmp_path)
    oi = res[res.index.get_level_values(1).str.endswith("OI")]
    assert (oi["boot_dropped"] == 0).all()


def test_skill_luck_boot_p_standard_form():
    from fansent import skill_luck

    d = np.array([0.5] * 18 + [-0.5] * 2)
    with_nan = np.concatenate([d, [np.nan] * 20])
    assert skill_luck.boot_p(with_nan) == pytest.approx(skill_luck.boot_p(d))
    assert skill_luck.boot_p(d) == pytest.approx(2 * (1 + 2) / 21)
    assert skill_luck.boot_p(np.ones(199)) == pytest.approx(2 / 200)
    assert skill_luck.boot_p(np.r_[np.ones(10), -np.ones(10)]) == 1.0


def _s4_inputs(out):
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "analysis": ["A4", "A5", "A4", "A5"],
            "label": ["hitting t", "hitting b", "pitching t", "pitching b"],
            "estimate": [0.2, 0.1, 0.3, 0.1],
            "se": [0.05] * 4,
        }
    ).to_csv(out / "s1_results.csv", index=False)
    pd.DataFrame(
        {"group": ["hitting", "pitching"], "dL": [0.1, 0.2], "se_boot": [0.05, 0.05]}
    ).to_csv(out / "s2_results.csv", index=False)
    return out


@pytest.fixture
def stub_fits(monkeypatch):
    """The one-team synthetic season cannot fit S2's skill/luck regressions or S3's per-fanbase
    estimators; these stand-ins let S3, S4 and S6 run through to the metadata they write."""

    class Fit:
        coef, names, dL, n_fan = np.ones(3), ["a", "b", "c"], 0.1, 10

    per_fanbase = lambda *a: lambda p: p.groupby("fanbase").size().astype(float)
    monkeypatch.setattr(skill_luck, "fit_bench", lambda b, g: Fit())
    monkeypatch.setattr(skill_luck, "fit_s2", lambda f, b, g: Fit())
    monkeypatch.setattr(skill_luck, "luck_share", lambda c, g: 0.5)
    monkeypatch.setattr(
        skill_luck, "bootstrap_dl", lambda f, b, g, n, s: pd.DataFrame({"dL": np.linspace(0, 1, n)})
    )
    monkeypatch.setattr(fanbase_rank, "dl_estimator", per_fanbase)
    monkeypatch.setattr(fanbase_rank, "oi_estimator", per_fanbase)
    monkeypatch.setattr(homers, "check_runs", lambda *a: None)
    monkeypatch.setattr(trades, "early_slope_gap", lambda ev: (0.1, 0.05, 3, 2))


STUDIES = {
    "s3": lambda d, c, o: fanbase_rank.run(d, 2026, c, n_perm=9, n_boot=5, out_dir=o),
    "s4": lambda d, c, o: homers.run(
        d, 2026, c, _s4_inputs(o / "in"), o / "in", o, n_boot=reaction.REGISTERED_DRAWS
    ),
    "s5": lambda d, c, o: context.run(d, 2026, c, o),
    "s6": lambda d, c, o: trades.run(d, 2026, c, o),
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("confirmatory", [False, True])
@pytest.mark.parametrize("study", sorted(STUDIES))
def test_study_runs_write_run_metadata(
    study, confirmatory, season, tmp_path, monkeypatch, stub_fits
):
    if confirmatory:
        # Makes the synthetic 2026 season a confirmatory one, as 2023-2025 are.
        monkeypatch.setattr(reaction, "EXPLORATORY_SEASON", 2099)
    monkeypatch.setattr(reaction, "analysis_commit", lambda: ("abc123", not confirmatory))
    STUDIES[study](season, confirmatory, tmp_path)
    meta = pd.read_csv(tmp_path / f"{study}_meta.csv", header=None, index_col=0)[1]
    assert meta["season"] == "2026"
    assert meta["confirmatory"] == str(confirmatory)
    assert meta["analysis_commit"] == "abc123"
    assert meta["analysis_dirty"] == str(not confirmatory)
    assert meta["data_dir"] == str(season.resolve())
    if confirmatory:
        doc = (reaction.PACKAGE_ROOT / reaction.PREREG_FILE).read_bytes()
        assert meta["prereg_sha256"] == hashlib.sha256(doc).hexdigest()
        assert meta["prereg_matches_commit"] == "False"  # abc123 is not a commit
    else:
        assert "prereg_sha256" not in meta
