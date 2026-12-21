import csv

import pytest
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from fansent import sentiment
from fansent.util import RELEVANCE_FILE, TEXTS_FILE

TEXTS = [
    ("a1", "Cubs", "2025-04-01", "100", "Al One", "What a great game, love him"),
    ("a2", "Cubs", "2025-04-01", "101", "Bo Two", "the umpire is blind"),
    ("a3", "baseball", "2025-04-02", "100", "Al One", "terrible, awful outing"),
    ("a3", "baseball", "2025-04-02", "102", "Cy Three", ""),
]


def _write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _season(tmp_path, kept=(1, 0, 1, 1), rel_ids=None):
    _write(
        tmp_path / TEXTS_FILE,
        [
            "text_id",
            "source",
            "subreddit",
            "date",
            "created_utc",
            "player_id",
            "player_name",
            "text",
        ],
        [(t, "reddit_arctic", s, d, "0", p, n, x) for t, s, d, p, n, x in TEXTS],
    )
    ids = rel_ids or [(t[0], t[3]) for t in TEXTS]
    _write(
        tmp_path / RELEVANCE_FILE,
        ["text_id", "player_id", "p_relevant", "kept"],
        [(t, p, "0.9", k) for (t, p), k in zip(ids, kept, strict=True)],
    )
    return tmp_path


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("chunk_rows", [1, 3, 100])
def test_vader_copy_keeps_relevance_rows_and_scores_with_vader(tmp_path, chunk_rows):
    d = _season(tmp_path)
    lines = []
    n = sentiment.vader_copy(d, chunk_rows=chunk_rows, log=lines.append)
    rows = _read(d / sentiment.VADER_FILE)
    assert n == 3 and list(rows[0]) == sentiment.FIELDS
    assert [(r["text_id"], r["player_id"]) for r in rows] == [
        ("a1", "100"),
        ("a3", "100"),
        ("a3", "102"),
    ]
    a = SentimentIntensityAnalyzer()
    for r, src in zip(rows, [TEXTS[0], TEXTS[2], TEXTS[3]], strict=True):
        assert float(r["compound"]) == round(a.polarity_scores(src[5])["compound"], 4)
    assert float(rows[0]["compound"]) > 0 > float(rows[1]["compound"])
    assert not (d / f"{sentiment.VADER_FILE}.part").exists()
    # Blindness: progress lines report counts and speed, never a score.
    assert all("compound" not in m and "mean" not in m for m in lines)
    assert "4/4 rows read" in lines[-2]


def test_vader_copy_without_relevance_scores_every_row(tmp_path):
    d = _season(tmp_path)
    (d / RELEVANCE_FILE).unlink()
    assert sentiment.vader_copy(d, log=lambda m: None) == 4


def test_vader_copy_refuses_misaligned_relevance(tmp_path):
    ids = [("a1", "100"), ("a3", "100"), ("a2", "101"), ("a3", "102")]
    d = _season(tmp_path, rel_ids=ids)
    with pytest.raises(SystemExit, match="row-aligned"):
        sentiment.vader_copy(d, log=lambda m: None)
    assert not (d / sentiment.VADER_FILE).exists()


def test_vader_copy_refuses_longer_relevance(tmp_path):
    d = _season(tmp_path)
    with open(d / RELEVANCE_FILE, "a", encoding="utf-8") as f:
        f.write("a9,109,0.9,1\n")
    with pytest.raises(SystemExit, match="more rows"):
        sentiment.vader_copy(d, chunk_rows=2, log=lambda m: None)
