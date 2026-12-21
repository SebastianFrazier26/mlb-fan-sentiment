import json

import pytest

from fansent import schedule


def _game(pk, date, utc, state="F", abstract="Final"):
    return {
        "gamePk": pk,
        "officialDate": date,
        "gameDate": utc,
        "doubleHeader": "N",
        "gameNumber": 1,
        "status": {"codedGameState": state, "abstractGameState": abstract},
        "teams": {"home": {"team": {"id": 112}}, "away": {"team": {"id": 138}}},
    }


def test_parse_keeps_final_games_sorted():
    data = {
        "dates": [
            {
                "games": [
                    _game(2, "2026-05-02", "2026-05-02T18:00:00Z"),
                    _game(3, "2026-05-02", "2026-05-02T17:00:00Z", state="D"),
                    _game(1, "2026-05-01", "2026-05-01T23:00:00Z"),
                ]
            }
        ]
    }
    rows = schedule.parse(data)
    assert [r["game_pk"] for r in rows] == [1, 2]
    assert rows[0]["home_id"] == 112


def test_partial_season_is_not_cached(tmp_path, monkeypatch):
    partial = {
        "dates": [
            {"games": [_game(1, "2026-05-01", "x"), _game(2, "2026-09-27", "y", "S", "Preview")]}
        ]
    }
    final = {"dates": [{"games": [_game(1, "2026-05-01", "x"), _game(2, "2026-09-27", "y")]}]}
    calls = []

    def fake_get(url, params, cache_path, pause=0.0):
        assert cache_path is None
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr(schedule, "cached_get_json", fake_get)
    cache = tmp_path / "raw" / "mlb" / "schedule_2026.json"
    responses = [partial, final]
    assert schedule.fetch(2026, tmp_path) == partial and not cache.exists()
    assert schedule.fetch(2026, tmp_path) == final and cache.exists()
    assert schedule.fetch(2026, tmp_path) == final and len(calls) == 2

    cache.write_text(json.dumps(partial))
    responses = [final]
    assert schedule.fetch(2026, tmp_path) == final
    assert json.loads(cache.read_text()) == final
    assert not schedule.complete({"dates": []})


def test_partial_season_does_not_write_schedule_csv(tmp_path, monkeypatch):
    partial = {"dates": [{"games": [_game(1, "2026-05-01", "x", "S", "Preview")]}]}
    monkeypatch.setattr(schedule, "cached_get_json", lambda *a, **k: partial)
    with pytest.raises(SystemExit, match="not every game is final"):
        schedule.run(2026, tmp_path)
    assert not (tmp_path / schedule.SCHEDULE_FILE).exists()
    final = {"dates": [{"games": [_game(1, "2026-05-01", "2026-05-01T23:00:00Z")]}]}
    monkeypatch.setattr(schedule, "cached_get_json", lambda *a, **k: final)
    assert schedule.run(2026, tmp_path) == 1
