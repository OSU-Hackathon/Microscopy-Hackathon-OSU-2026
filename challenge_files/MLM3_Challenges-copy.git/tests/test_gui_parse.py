"""Challenge 3.12, parse and simplify: the score of a parsed element list against the DOM truth (no browser)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlm3.gui_agent import score_parse  # noqa: E402

TRUTH = [dict(bbox=[10, 10, 90, 40], type="button", label="Acquire", name="Acquire"),
         dict(bbox=[100, 10, 130, 40], type="button", label="▲", name="Magnification up"),
         dict(bbox=[10, 60, 200, 90], type="text_field", label="WD (mm)", name="Working distance"),
         dict(bbox=[0, 0, 1600, 28], type="title_bar", label="SEM twin", name="SEM twin")]


def test_perfect_parse_scores_one():
    assert score_parse(TRUTH, TRUTH)["score"] == 1.0


def test_partial_parse_gets_partial_credit():
    pred = [dict(bbox=[12, 11, 91, 41], type="button", label="ACQUIRE"),
            dict(bbox=[12, 61, 198, 88], type="button", label="wd mm"),          # wrong type, label near
            dict(bbox=[500, 500, 560, 530], type="button", label="ghost")]       # nothing there
    m = score_parse(pred, TRUTH)
    assert abs(m["precision"] - 2 / 3) < 1e-9 and abs(m["recall"] - 0.5) < 1e-9
    assert m["type_acc"] == 0.5 and m["label_acc"] == 1.0
    assert 0 < m["score"] < m["f1"]


def test_empty_or_bad_output_scores_zero():
    assert score_parse(None, TRUTH)["score"] == 0.0
    assert score_parse([{"type": "button"}], TRUTH)["score"] == 0.0
