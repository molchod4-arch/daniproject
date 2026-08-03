import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from progress_analysis import build_progress_summary, generate_report


def make_letter(letter, line=1, index_in_line=0, height=4.0, width=3.0,
                 stroke_width=0.6, baseline_y=100.0, geometry=None):
    item = {
        "letter": letter,
        "line": line,
        "index_in_line": index_in_line,
        "height": height,
        "width": width,
        "stroke_width": stroke_width,
        "baseline_y": baseline_y,
    }
    if geometry:
        item["geometry"] = geometry
    return item


def test_build_progress_summary_perfect_consistency():
    letters = [make_letter("א", index_in_line=i) for i in range(5)]
    summary = build_progress_summary(letters)

    assert summary["letter_consistency"] == [
        {"letter": "א", "count": 5, "consistency_score": 1.0}
    ]
    assert summary["line_consistency"]["consistency_score"] == 1.0


def test_build_progress_summary_single_instance_is_skipped():
    letters = [make_letter("א")]
    summary = build_progress_summary(letters)

    assert summary["letter_consistency"] == []


def test_build_progress_summary_variable_heights_lower_score():
    letters = [
        make_letter("ב", index_in_line=0, height=4.0),
        make_letter("ב", index_in_line=1, height=6.0),
        make_letter("ב", index_in_line=2, height=2.0),
    ]
    summary = build_progress_summary(letters)
    score = summary["letter_consistency"][0]["consistency_score"]
    assert 0.0 <= score < 1.0


def test_generate_report_no_geometry_no_flags():
    letters = [make_letter("א"), make_letter("ב")]
    report = generate_report(letters)
    assert report["flags"] == []
    assert report["letter_details"] == letters


def test_generate_report_he_leg_touching_confirmed():
    letters = [make_letter("ה", geometry={"leg_gap": 0.02})]
    report = generate_report(letters)
    assert len(report["flags"]) == 1
    assert report["flags"][0]["type"] == "he_qof_leg_touching"


def test_generate_report_he_leg_touching_suspected_only():
    letters = [make_letter("ה", geometry={"leg_gap": 0.10})]
    report = generate_report(letters)
    assert len(report["flags"]) == 1
    assert report["flags"][0]["type"] == "he_qof_leg_close"


def test_generate_report_he_leg_gap_fine_no_flag():
    letters = [make_letter("ה", geometry={"leg_gap": 0.5})]
    report = generate_report(letters)
    assert report["flags"] == []


def test_generate_report_tsadi_head_separated_confirmed():
    letters = [make_letter("צ", geometry={"head_gap": 0.30})]
    report = generate_report(letters)
    assert report["flags"][0]["type"] == "tsadi_head_separated"


def test_generate_report_tsadi_head_near_separated_suspected():
    letters = [make_letter("צ", geometry={"head_gap": 0.18})]
    report = generate_report(letters)
    assert report["flags"][0]["type"] == "tsadi_head_near_separated"


def test_generate_report_confirmed_touching_neighbors():
    letters = [make_letter("ל", geometry={"left_neighbor_gap": 0.01})]
    report = generate_report(letters)
    assert report["flags"][0]["type"] == "confirmed_touching_letters"


def test_generate_report_custom_thresholds():
    letters = [make_letter("ה", geometry={"leg_gap": 0.2})]
    report = generate_report(letters, thresholds={
        **__import__("progress_analysis").DEFAULT_THRESHOLDS,
        "leg_gap_suspected": 0.25,
    })
    assert report["flags"][0]["type"] == "he_qof_leg_close"
