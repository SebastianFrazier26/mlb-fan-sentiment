"""MLB regular-season schedule -> schedule.csv (first-pitch times for fan-day alignment).

One Stats API request per season, cached under raw/mlb/schedule_<season>.json only once every
game in it is over (abstractGameState Final, which includes postponed and cancelled games): a
season still in progress is fetched fresh each time, and a cache written mid-season (by an
earlier version) is ignored and refetched. schedule.csv is written only from a complete
season. Only games that were played (codedGameState F = final) are kept; a postponed game
shows up again on its makeup date with its own gamePk.
"""

from __future__ import annotations

import json
from pathlib import Path

from .util import MLB_RAW_DIR, cached_get_json, write_csv

API = "https://statsapi.mlb.com/api/v1/schedule"
SCHEDULE_FILE = "schedule.csv"
FIELDS = [
    "game_pk",
    "official_date",
    "game_utc",
    "home_id",
    "away_id",
    "double_header",
    "game_number",
]


def parse(data: dict) -> list[dict]:
    rows = []
    for day in data.get("dates", []):
        for g in day.get("games", []):
            if g.get("status", {}).get("codedGameState") != "F":
                continue
            rows.append(
                {
                    "game_pk": g["gamePk"],
                    "official_date": g["officialDate"],
                    "game_utc": g["gameDate"],
                    "home_id": g["teams"]["home"]["team"]["id"],
                    "away_id": g["teams"]["away"]["team"]["id"],
                    "double_header": g.get("doubleHeader", "N"),
                    "game_number": g.get("gameNumber", 1),
                }
            )
    rows.sort(key=lambda r: (r["game_utc"], r["game_pk"]))
    return rows


def complete(data: dict) -> bool:
    """True when the response has games and every one of them is over."""
    games = [g for day in data.get("dates", []) for g in day.get("games", [])]
    return bool(games) and all(
        g.get("status", {}).get("abstractGameState") == "Final" for g in games
    )


def fetch(season: int, data_dir: Path) -> dict:
    cache = data_dir / MLB_RAW_DIR / f"schedule_{season}.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if complete(data):
            return data
    data = cached_get_json(API, {"sportId": 1, "season": season, "gameType": "R"}, None)
    if complete(data):
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
    return data


def run(season: int, data_dir: Path) -> int:
    data = fetch(season, data_dir)
    if not complete(data):
        raise SystemExit(
            f"schedule {season}: not every game is final yet (or the response is empty); "
            f"{SCHEDULE_FILE} is written only from a complete season"
        )
    rows = parse(data)
    n = write_csv(data_dir / SCHEDULE_FILE, rows, FIELDS)
    print(f"Wrote {n} final games to {data_dir / SCHEDULE_FILE}")
    return n
