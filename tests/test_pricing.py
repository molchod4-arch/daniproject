import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pricing import calculate_valuation, calculate_valuation_from_quality
from progress_analysis import generate_report


def make_letter(letter, index_in_line=0, height=4.0, width=3.0,
                 stroke_width=0.6, line=1, baseline_y=100.0, geometry=None):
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


def test_priced_perfect_consistency():
    letters = [make_letter("א", index_in_line=i) for i in range(10)]
    report = generate_report(letters)

    result = calculate_valuation(
        letter_details=report["letter_details"],
        report_flags=report["flags"],
        base_rate=2.5,
    )

    assert result["status"] == "priced"
    assert result["overall_quality"] == 1.0
    assert result["tier"] == "מהודר"
    assert result["total_units"] == 10
    assert result["base_total"] == 25.0
    assert result["final_total"] == 30.0  # מכפיל דרגת "מהודר" = 1.2


def test_blocked_on_confirmed_critical_flag():
    letters = [make_letter("א", index_in_line=i) for i in range(5)]
    letters.append(make_letter("ה", index_in_line=5, geometry={"leg_gap": 0.01}))
    report = generate_report(letters)

    result = calculate_valuation(
        letter_details=report["letter_details"],
        report_flags=report["flags"],
        base_rate=2.5,
    )

    assert result["status"] == "blocked"
    assert len(result["critical_flags"]) == 1


def test_suspected_flag_does_not_block():
    letters = [make_letter("א", index_in_line=i) for i in range(5)]
    letters.append(make_letter("ה", index_in_line=5, geometry={"leg_gap": 0.10}))
    report = generate_report(letters)

    result = calculate_valuation(
        letter_details=report["letter_details"],
        report_flags=report["flags"],
        base_rate=2.5,
    )

    assert result["status"] == "priced"


def test_block_on_critical_can_be_disabled():
    letters = [make_letter("א", index_in_line=i) for i in range(5)]
    letters.append(make_letter("ה", index_in_line=5, geometry={"leg_gap": 0.01}))
    report = generate_report(letters)

    result = calculate_valuation(
        letter_details=report["letter_details"],
        report_flags=report["flags"],
        base_rate=2.5,
        block_on_critical=False,
    )

    assert result["status"] == "priced"


def test_insufficient_data_single_letter_instances():
    # בלי "line"/"baseline_y" ובלי חזרה על אף אות - אין לא עקביות אותיות
    # ולא עקביות שורה, אז אין מספיק נתונים לציון איכות כולל.
    letters = [
        {"letter": "א", "height": 4.0, "width": 3.0, "stroke_width": 0.6},
        {"letter": "ב", "height": 4.0, "width": 3.0, "stroke_width": 0.6},
        {"letter": "ג", "height": 4.0, "width": 3.0, "stroke_width": 0.6},
    ]
    report = generate_report(letters)

    result = calculate_valuation(
        letter_details=report["letter_details"],
        report_flags=report["flags"],
        base_rate=2.5,
    )

    assert result["status"] == "insufficient_data"


def test_custom_tiers_and_multipliers():
    letters = [make_letter("א", index_in_line=i) for i in range(4)]
    report = generate_report(letters)

    result = calculate_valuation(
        letter_details=report["letter_details"],
        report_flags=report["flags"],
        base_rate=10,
        tiers=[
            {"min_score": 0.90, "label": "מהודר", "multiplier": 1.2},
            {"min_score": 0.0, "label": "טעון שיפור", "multiplier": 0.8},
        ],
    )

    assert result["tier"] == "מהודר"
    assert result["multiplier"] == 1.2
    assert result["final_total"] == 48.0


def test_from_quality_priced():
    result = calculate_valuation_from_quality(overall_quality=0.95, total_units=20, base_rate=0.75)

    assert result["status"] == "priced"
    assert result["tier"] == "מהודר"
    assert result["total_units"] == 20
    assert result["rate_unit"] == "צורה"
    assert result["base_total"] == 15.0
    assert result["final_total"] == 18.0  # מכפיל דרגת "מהודר" = 1.2


def test_from_quality_blocked_reason_overrides_scoring():
    result = calculate_valuation_from_quality(
        overall_quality=0.95, total_units=20, base_rate=0.75,
        blocked_reason="נמצאו 3 מקומות עם חשד לאותיות נוגעות",
    )

    assert result["status"] == "blocked"
    assert result["reason"] == "נמצאו 3 מקומות עם חשד לאותיות נוגעות"
    assert result["overall_quality"] == 0.95


def test_from_quality_insufficient_data():
    result = calculate_valuation_from_quality(overall_quality=None, total_units=0, base_rate=0.75)

    assert result["status"] == "insufficient_data"
