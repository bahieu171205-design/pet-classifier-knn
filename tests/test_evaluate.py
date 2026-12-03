from pathlib import Path

from config import ROOT_DIR
from knn.evaluate import (
    ERROR_PAIR_PRIORITY,
    PREDICTION_FIELDS,
    repo_relative,
    select_error_examples,
    write_predictions_csv,
)


def _row(true, pred, dist, name="x.jpg", correct=None):
    if correct is None:
        correct = int(true == pred)
    return {
        "path": f"data/{true}/{name}",
        "true": true,
        "pred": pred,
        "correct": correct,
        "nn_dist": dist,
        "neighbor_labels": f"{pred} {pred} {true}",
    }


def test_repo_relative_under_project_root():
    path = Path(ROOT_DIR) / "data" / "pug" / "pug_1.jpg"
    assert repo_relative(path) == "data/pug/pug_1.jpg"


def test_select_error_examples_skips_correct_and_covers_priority_pairs():
    rows = [
        _row("pug", "pug", 1.0, correct=1),
        _row("Egyptian_Mau", "pug", 4.0, name="mau_far.jpg"),
        _row("Egyptian_Mau", "pug", 1.5, name="mau_near.jpg"),
        _row("Sphynx", "samoyed", 2.0, name="sph.jpg"),
        _row("Sphynx", "Egyptian_Mau", 3.0, name="sph2.jpg"),
        _row("Bombay", "pug", 2.5, name="bom.jpg"),
        _row("samoyed", "Bombay", 1.1, name="sam.jpg"),
    ]
    chosen = select_error_examples(rows, limit=4)
    assert all(not item["correct"] for item in chosen)
    pairs = [(item["true"], item["pred"]) for item in chosen]
    assert pairs[0] == ("Egyptian_Mau", "pug")
    assert chosen[0]["path"].endswith("mau_near.jpg")
    assert ("Sphynx", "samoyed") in pairs
    assert ("Sphynx", "Egyptian_Mau") in pairs
    assert len(chosen) == 4
    leftover_priority = [pair for pair in ERROR_PAIR_PRIORITY if pair not in pairs]
    assert ("Egyptian_Mau", "samoyed") in leftover_priority


def test_select_error_examples_fills_after_one_per_pair():
    rows = [
        _row("Egyptian_Mau", "pug", 1.0, name="a.jpg"),
        _row("Egyptian_Mau", "pug", 1.2, name="b.jpg"),
        _row("Sphynx", "samoyed", 2.0, name="c.jpg"),
    ]
    chosen = select_error_examples(rows, limit=3)
    assert [item["path"] for item in chosen] == [
        "data/Egyptian_Mau/a.jpg",
        "data/Sphynx/c.jpg",
        "data/Egyptian_Mau/b.jpg",
    ]


def test_select_error_examples_round_robin_remaining_pairs():
    rows = [
        _row("Egyptian_Mau", "pug", 1.0, name="m1.jpg"),
        _row("Egyptian_Mau", "pug", 1.1, name="m2.jpg"),
        _row("Sphynx", "samoyed", 2.0, name="s1.jpg"),
        _row("Sphynx", "samoyed", 2.1, name="s2.jpg"),
    ]
    pairs = [(item["true"], item["pred"]) for item in select_error_examples(rows, limit=4)]
    assert pairs == [
        ("Egyptian_Mau", "pug"),
        ("Sphynx", "samoyed"),
        ("Egyptian_Mau", "pug"),
        ("Sphynx", "samoyed"),
    ]


def test_write_predictions_csv_header_and_rows(tmp_path):
    rows = [
        _row("pug", "samoyed", 3.25, name="p.jpg"),
        _row("Bombay", "Bombay", 0.5, name="b.jpg", correct=1),
    ]
    path = write_predictions_csv(rows, tmp_path / "test_predictions.csv")
    text = path.read_text(encoding="utf-8")
    lines = text.strip().splitlines()
    assert lines[0] == ",".join(PREDICTION_FIELDS)
    assert "data/pug/p.jpg,pug,samoyed,0,3.25," in lines[1]
    assert lines[2].startswith("data/Bombay/b.jpg,Bombay,Bombay,1,")
