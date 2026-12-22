"""Input validation at the CLI boundary: bad values exit with a usage error before any work."""

import pytest

from fansent import cli, reaction


def _exit(argv, capsys) -> str:
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code not in (0, None)
    return capsys.readouterr().err + str(e.value.code)


@pytest.mark.parametrize(
    ("argv", "msg"),
    [
        (["react", "--cutoff-hour", "24"], "out of range (allowed: 0..23)"),
        (["react", "--cutoff-hour", "-1"], "out of range"),
        (["react", "--min-mentions", "0"], "out of range (allowed: >= 1)"),
        (["react", "--min-mentions", "-3"], "out of range"),
        (["react", "--lags", "-1"], "out of range (allowed: >= 0)"),
        (["react", "--boot", "1"], "allowed: >= 2 or 0"),
        (["react", "--boot", "-5"], "out of range"),
        (["react", "--lags", "two"], "not an integer"),
        (["skill-luck", "--boot", "0"], "allowed: >= 2"),
        (["fanbases", "--boot", "1"], "allowed: >= 2"),
        (["homers", "--out", "o", "--s1-dir", "a", "--s2-dir", "b", "--boot", "500"], "999"),
        (["accuracy", "--boot", "1"], "allowed: >= 2 or 0"),
        (["repl-power", "--z", "z", "--ref", "r", "--season", "2024"], "expected YEAR=DIR"),
        (["repl-power", "--z", "z", "--ref", "r", "--season", "24=x"], "expected YEAR=DIR"),
        (["repl-power", "--z", "z", "--ref", "r", "--season", "2024=/nonexistent"], "not a dir"),
    ],
)
def test_bad_arguments_exit_cleanly(argv, msg, capsys):
    assert msg in _exit(argv, capsys)


def test_repl_power_duplicate_season(tmp_path, capsys):
    s = f"2024={tmp_path}"
    argv = ["repl-power", "--z", "z", "--ref", "r", "--season", s, "--season", s]
    assert "given once" in _exit(argv, capsys)


@pytest.mark.parametrize("name", ["../sentiment.csv", "/etc/hosts", "sub/../../x.csv"])
def test_sentiment_file_must_stay_in_data_dir(tmp_path, name, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "sentiment.csv").write_text("x\n")
    argv = ["--data-dir", str(data), "react", "--sentiment-file", name]
    assert "must be a relative path inside the data dir" in _exit(argv, capsys)


def test_sentiment_file_missing_and_ok(tmp_path):
    with pytest.raises(SystemExit, match="not a file"):
        reaction.check_sentiment_file(tmp_path, "sentiment_vader.csv")
    (tmp_path / "sentiment_vader.csv").write_text("x\n")
    reaction.check_sentiment_file(tmp_path, "sentiment_vader.csv")


def test_build_rejects_bad_settings(tmp_path):
    with pytest.raises(ValueError, match="min_mentions"):
        reaction.build(tmp_path, 2026, 7, 5, variant=reaction.Variant(min_mentions=0))
    with pytest.raises(ValueError, match="cutoff_hour"):
        reaction.build(tmp_path, 2026, 7, 24)
    with pytest.raises(ValueError, match="n_lags"):
        reaction.build(tmp_path, 2026, -1, 5)


def test_symlinked_sentiment_file_is_accepted(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "sentiment_vader.csv").write_text("x\n")
    data = tmp_path / "data"
    data.mkdir()
    (data / "sentiment_vader.csv").symlink_to(shared / "sentiment_vader.csv")
    reaction.check_sentiment_file(data, "sentiment_vader.csv")
    (data / "dangling.csv").symlink_to(shared / "missing.csv")
    with pytest.raises(SystemExit, match="not a file"):
        reaction.check_sentiment_file(data, "dangling.csv")


@pytest.mark.parametrize(
    "cmd", ["react", "skill-luck", "fanbases", "homers", "accuracy", "context", "trades"]
)
def test_prereg_flag_replaced_by_confirmatory(cmd, tmp_path, capsys):
    (tmp_path / "sentiment.csv").write_text("x\n")
    base = ["--data-dir", str(tmp_path), cmd, "--out", str(tmp_path / "o")]
    if cmd == "homers":
        base += ["--s1-dir", str(tmp_path), "--s2-dir", str(tmp_path)]
    assert "unrecognized arguments: --prereg" in _exit([*base, "--prereg", "x.md"], capsys)
    assert "pass --confirmatory" in _exit([*base, "--season", "2025"], capsys)
