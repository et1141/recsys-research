"""Feature quality report: revalidation, window tiling and agreement."""

import importlib.util
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from recsysup.extraction.merge import merge


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
quality = load("feature_quality", HERE.parents[1] / "scripts" / "feature_quality.py")
helpers = load("merge_helpers", HERE / "test_extraction_merge.py")
feature, make_run = helpers.feature, helpers.make_run


def report(path, capsys):
    assert quality.main([str(path)]) == 0
    return json.loads(capsys.readouterr().out)


def test_report_flags_invalid_answers_and_window_gaps(tmp_path, capsys):
    run = tmp_path / "run.sqlite"
    central = tmp_path / "central.sqlite"
    make_run(run, "toy-v1", [("1", "good text"), ("2", "bad text")], [feature("x")])
    with closing(sqlite3.connect(run)) as db:
        db.execute(
            "UPDATE answers SET value = ? WHERE window_id = 2",
            ('{"type":"noul","noul":1.5}',),
        )
        db.execute("UPDATE windows SET end = 3 WHERE id = 1")
        db.commit()
    merge(central, [run])
    result = report(central, capsys)
    [row] = result["answers"]
    assert row["answers"] == 2
    assert row["invalid"] == 1
    assert "probability" in row["first_error"]
    [counts] = result["windows"].values()
    assert counts == {"complete": 1, "incomplete": 1}


def test_agreement_uses_shared_reviews(tmp_path, capsys):
    run = tmp_path / "run.sqlite"
    central = tmp_path / "central.sqlite"
    reviews = [(str(i), f"review {i}") for i in range(5)]
    make_run(run, "toy-v1", reviews, [feature("simplicity", 1), feature("other", 1)])
    with closing(sqlite3.connect(run)) as db:
        db.execute(
            "UPDATE answers SET value = json_object('type','noul','noul', window_id / 10.0)"
        )
        db.commit()
    v2 = tmp_path / "v2.sqlite"
    make_run(v2, "toy-v1", reviews, [feature("simplicity", 2, text="New question")])
    with closing(sqlite3.connect(v2)) as db:
        db.execute(
            "UPDATE answers SET value = json_object('type','noul','noul', 1 - window_id / 10.0)"
        )
        db.commit()
    merge(central, [run, v2])
    pairs = {tuple(r["pair"]): r for r in report(central, capsys)["agreement"]}
    row = pairs[("simplicity:1", "simplicity:2")]
    assert row["reviews"] == 5
    assert row["spearman"] == -1.0
