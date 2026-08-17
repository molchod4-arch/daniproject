import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image_analysis import (
    ANNOTATION_ALPHA,
    ANNOTATION_COLOR_QUALITY,
    ANNOTATION_COLOR_TOUCHING,
    ANNOTATION_COLOR_UNCLEAR,
    _attempt_split_wide_boxes,
    _detect_letter_boxes,
    _find_deviation_outliers,
    _robust_height_reference,
    _split_oversized_vertical_group,
    _valley_split_wide_box,
    analyze_page,
    extract_candidates,
)


def _assert_color_marked_near(annotated, original, bbox, color, tol=6):
    # הסימונים מצוירים בשקיפות (ANNOTATION_ALPHA) על גבי התמונה המקורית -
    # אין יותר פיקסל בצבע ה"טהור" המדויק, אלא תערובת עם מה שהיה מתחתיו
    # (רקע לבן או קו דיו שחור, תלוי איפה בדיוק עובר קו המסגרת). בודקים
    # מול שני הבסיסים האפשריים בפינת ה-bbox עצמה, שם המסגרת הצבעונית
    # (לא רק ההילה השחורה) בטוח מצוירת.
    x, y, w, h = bbox
    corners = [(x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1)]
    for cx, cy in corners:
        base = original[cy, cx].astype(np.int32)
        expected = np.round(np.array(color, dtype=np.float64) * ANNOTATION_ALPHA + base * (1 - ANNOTATION_ALPHA))
        actual = annotated[cy, cx].astype(np.int32)
        if np.all(np.abs(actual - expected) <= tol):
            return
    raise AssertionError(f"no corner of bbox {bbox} matches expected blended color {color}")


def _encode_png(image_bgr):
    ok, buf = cv2.imencode(".png", image_bgr)
    assert ok
    return buf.tobytes()


def _blank_page(width=300, height=150):
    return np.full((height, width, 3), 255, dtype=np.uint8)


def _draw_letter(image, x, y, w, h, stroke=5):
    # מתאר (לא מלא) - מדמה עובי קו של כתב יד אמיתי, שתמיד יש לו ניגודיות
    # מקומית מול הרקע. מלבן מלא לגמרי (בלי שום ניגודיות פנימית) הוא
    # מקרה קצה מלאכותי שסף אדפטיבי (מתוכנן לטקסט אמיתי) לא מטפל בו נכון.
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 0), thickness=stroke)


def test_extract_candidates_orders_right_to_left_within_line():
    image = _blank_page()
    # שלוש "אותיות" באותה שורה, מרווח 30px ביניהן
    _draw_letter(image, x=150, y=20, w=20, h=40)  # ימנית ביותר
    _draw_letter(image, x=100, y=20, w=20, h=40)  # אמצעית
    _draw_letter(image, x=50, y=20, w=20, h=40)   # שמאלית ביותר

    candidates = extract_candidates(_encode_png(image))

    assert len(candidates) == 3
    assert all(c["line"] == 1 for c in candidates)
    assert [c["index_in_line"] for c in candidates] == [0, 1, 2]

    # שתי הראשונות (מימין) צריכות מרווח לשכן שמאלי, האחרונה (הכי שמאלית) לא
    assert candidates[0]["left_neighbor_gap"] is not None
    assert candidates[1]["left_neighbor_gap"] is not None
    assert candidates[2]["left_neighbor_gap"] is None


def test_extract_candidates_normalizes_by_median_height():
    image = _blank_page()
    _draw_letter(image, x=150, y=20, w=20, h=40)
    _draw_letter(image, x=100, y=20, w=20, h=40)

    candidates = extract_candidates(_encode_png(image))

    for c in candidates:
        assert abs(c["height"] - 4.0) < 0.05
        # קו מתאר (לא מלא) מוסיף חפיפה קבועה משני הצדדים, שמעט מטה את
        # יחס רוחב/גובה המדויק - הבדיקה כאן על נורמליזציית הגובה
        # לסקאלה אחידה, לא על שחזור פיקסל-מושלם של היחס בין רוחב לגובה
        assert abs(c["width"] - 2.0) < 0.5


def test_extract_candidates_groups_separate_lines():
    image = _blank_page(height=200)
    _draw_letter(image, x=150, y=20, w=20, h=40)    # שורה 1
    _draw_letter(image, x=150, y=140, w=20, h=40)   # שורה 2 (רחוקה אנכית)

    candidates = extract_candidates(_encode_png(image))

    lines = sorted({c["line"] for c in candidates})
    assert lines == [1, 2]


def test_extract_candidates_empty_image_returns_empty_list():
    image = _blank_page()
    candidates = extract_candidates(_encode_png(image))
    assert candidates == []


def test_extract_candidates_ignores_tiny_noise_specks():
    image = _blank_page()
    _draw_letter(image, x=150, y=20, w=20, h=40)
    cv2.rectangle(image, (10, 10), (11, 11), (0, 0, 0), thickness=-1)  # רעש - פיקסל בודד

    candidates = extract_candidates(_encode_png(image))

    assert len(candidates) == 1


def test_extract_candidates_merges_broken_letter_fragments():
    image = _blank_page()
    _draw_letter(image, x=200, y=20, w=20, h=40)   # אות "רגילה" - ייחוס לגובה חציוני
    # אות שנשברה לשני חלקים עם מרווח אנכי זעיר של 1px (למשל יו"ד שנחתכה)
    _draw_letter(image, x=50, y=25, w=15, h=15)
    _draw_letter(image, x=50, y=41, w=15, h=17)

    candidates = extract_candidates(_encode_png(image))

    # שני החלקים היו אמורים להתמזג בחזרה לאות אחת - סה"כ 2 מועמדים, לא 3
    assert len(candidates) == 2


def test_extract_candidates_leaves_moderately_wide_component_alone():
    # מלבן רחב מהרגיל (פי 2.25 מהרוחב החציוני) אבל אחיד לגמרי - בלי
    # "צוואר" ובלי שקע צפיפות - כמו אות שרחבה מטבעה (ם/ע/ת) ולא נגיעה
    # בין שתי אותיות. לא אמור להיפצל ולא להיות מסומן בחשד כלל.
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)  # רגילה
    _draw_letter(image, x=250, y=20, w=20, h=40)  # רגילה
    _draw_letter(image, x=180, y=20, w=20, h=40)  # רגילה
    _draw_letter(image, x=50, y=20, w=45, h=40)   # רחבה יחסית, אבל לא קיצונית

    candidates = extract_candidates(_encode_png(image))

    wide_one = max(candidates, key=lambda c: c["width"])
    assert wide_one["auto_split"] is False
    assert wide_one["force_split"] is False
    assert wide_one["suspected_merge"] is False
    assert len(candidates) == 4  # שום פיצול לא קרה


def test_extract_candidates_force_splits_extremely_wide_component_without_evidence():
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)  # רגילה
    _draw_letter(image, x=250, y=20, w=20, h=40)  # רגילה
    _draw_letter(image, x=180, y=20, w=20, h=40)  # רגילה
    # רחבה קיצונית (רוחב/גובה = 2.5) בלי "צוואר" ובלי שקע - גם ללא עדות
    # פנימית, קיצוני מספיק שעדיף לנחש חלוקה מאשר להשאיר גוש ענק אחד
    _draw_letter(image, x=50, y=20, w=100, h=40)

    candidates = extract_candidates(_encode_png(image))

    force_split = [c for c in candidates if c["force_split"]]
    assert len(force_split) == 2
    assert all(not c["suspected_merge"] for c in force_split)


def test_extract_candidates_force_splits_single_giant_blob_with_no_reference():
    # כל השורה התמזגה לרכיב אחד ענק, ואין שום אות "רגילה" אחרת בעמוד
    # להשוואה - median_w היה שווה לרוחב הענק של הרכיב עצמו, כך שהבדיקה
    # הישנה (יחסית ל-median_w בלבד) לא הייתה מזהה את זה כרחב מדי בכלל.
    image = _blank_page(width=300, height=100)
    _draw_letter(image, x=30, y=20, w=240, h=40)

    candidates = extract_candidates(_encode_png(image))

    assert len(candidates) > 1
    assert all(c["force_split"] for c in candidates)


def test_extract_candidates_force_split_uses_density_valley_not_equal_width():
    # גשר בין שתי אותיות שעבה מספיק כדי ש-watershed ייכשל (אין "צוואר"
    # דק מספיק ליצירת שני מרכזים נפרדים), אבל עדיין דק יחסית לגוף
    # האותיות - אמור להתגלות כשקע בפרופיל צפיפות הדיו ולפצל בדיוק
    # במרכז הגשר, לא בחלוקה שווה שרירותית לפי רוחב.
    image = _blank_page(width=400, height=100)
    block_h = 40
    top = 20
    bridge_h = 30
    _draw_letter(image, x=50, y=top, w=25, h=block_h)
    _draw_letter(image, x=90, y=top, w=25, h=block_h)
    bridge_top = top + (block_h - bridge_h) // 2
    _draw_letter(image, x=75, y=bridge_top, w=15, h=bridge_h)
    # אותיות רגילות לייחוס
    _draw_letter(image, x=200, y=top, w=25, h=block_h)
    _draw_letter(image, x=250, y=top, w=25, h=block_h)
    _draw_letter(image, x=300, y=top, w=25, h=block_h)

    candidates = extract_candidates(_encode_png(image))

    force_split = [c for c in candidates if c["force_split"]]
    assert len(force_split) == 2
    # פיצול מדויק במרכז הגשר -> שני החלקים כמעט שווי-רוחב, לא חלוקה
    # שרירותית לפי מספר-אותיות-משוער (שהייתה נותנת חלוקה לא מאוזנת)
    w1, w2 = force_split[0]["width"], force_split[1]["width"]
    assert abs(w1 - w2) < 0.1


def test_extract_candidates_auto_splits_touching_letters_with_thin_neck():
    image = _blank_page(width=400)
    # שתי "אותיות" נוגעות במגע נקודתי - גשר דק ביניהן (יש "צוואר" ברור).
    # רוחב משולב (30+10+30=70) חייב לעבור את סף רוחב/גובה (70/40=1.75)
    _draw_letter(image, x=50, y=20, w=30, h=40)
    _draw_letter(image, x=90, y=20, w=30, h=40)
    _draw_letter(image, x=80, y=38, w=10, h=4)  # הגשר הדק שמחבר ביניהן
    # אותיות רגילות לייחוס
    _draw_letter(image, x=200, y=20, w=30, h=40)
    _draw_letter(image, x=260, y=20, w=30, h=40)
    _draw_letter(image, x=320, y=20, w=30, h=40)

    candidates = extract_candidates(_encode_png(image))

    auto_split = [c for c in candidates if c["auto_split"]]
    assert len(auto_split) == 2
    assert all(not c["suspected_merge"] for c in auto_split)


def test_valley_split_uses_page_reference_not_own_inflated_height():
    # רגרסיה: רכיב שהתמזג *אנכית* (למשל דרך קמט/גשר בחומר עצמו, לא רק
    # אופקית בין אותיות סמוכות) יכול להיות הרבה יותר גבוה מאות אמיתית
    # בעמוד - נבדק בפועל על תמונה אמיתית: תיבה בגודל 950x621 (שגובהה
    # 621 היה בעצם גובה כל הדף, לא של אות) לא התפצלה בכלל כשהשתמשו
    # בגובה שלה-עצמה כייחוס למרווח בין אותיות, אבל התפצלה נכון ל-23
    # חלקים כשהשתמשו בגובה-אות החציוני האמיתי של העמוד. כאן, גרסה
    # מוקטנת: 4 "אותיות" צמודות ברוחב טבעי (40px), אבל התיבה עצמה
    # מרופדת לגובה 200px (מדמה מיזוג אנכי) - שימוש בגובה המרופד כייחוס
    # שובר את הפיצול לגמרי; שימוש בגובה-אות אמיתי (40) מתקן זאת.
    letter_h, letter_w, gap = 40, 20, 3
    n = 4
    content_w = n * letter_w + (n - 1) * gap
    mask = np.zeros((200, content_w), dtype=np.uint8)
    x = 0
    for _ in range(n):
        mask[50:50 + letter_h, x:x + letter_w] = 255
        x += letter_w + gap
    box = {"bbox": [0, 0, content_w, 200], "mask": mask}

    assert _valley_split_wide_box(box, 200) is None
    result = _valley_split_wide_box(box, letter_h)
    assert result is not None
    assert len(result) == n


def test_attempt_split_wide_boxes_passes_page_median_not_own_height():
    # אותו רגרסיה כמו למעלה, אבל ברמת _attempt_split_wide_boxes עצמה -
    # מוודא שהחיווט בפועל (לא רק ה-helper הפרטי) מעביר את גובה-הייחוס
    # הנכון (page_median_h) ולא את הגובה (המנופח) של הרכיב עצמו - גם
    # בשער ("האם בכלל לבדוק רכיב רחב-כזה") וגם בפיצול עצמו. עם ייחוס
    # שגוי (h=200) הרכיב לא היה נבדק *בכלל* (לא "רחב" ביחס ל-200) ונשאר
    # גוש אחד שלם בלי שום פיצול - כאן בודקים רק שזה לא קורה (לא איזו
    # שיטת-פיצול ספציפית "מנצחת" - זה כבר מכוסה ברמת ה-helper למעלה).
    letter_h, letter_w, gap = 40, 20, 3
    n = 4
    content_w = n * letter_w + (n - 1) * gap
    mask = np.zeros((200, content_w), dtype=np.uint8)
    x = 0
    for _ in range(n):
        mask[50:50 + letter_h, x:x + letter_w] = 255
        x += letter_w + gap
    box = {"bbox": [0, 0, content_w, 200], "mask": mask}

    result = _attempt_split_wide_boxes([box], page_median_h=letter_h)

    assert len(result) > 1


def test_analyze_page_marks_segmentation_reliable_on_clean_image():
    image = _blank_page(width=400)
    for x in [300, 250, 200, 150, 100, 50]:
        _draw_letter(image, x=x, y=20, w=20, h=40)

    report = analyze_page(_encode_png(image))

    assert report["segmentation_reliable"] is True


def test_analyze_page_marks_segmentation_unreliable_when_mostly_force_split():
    # רגרסיה: כשרוב הצורות בעמוד הגיעו מניחוש-פיצול (לא זוהו כרכיב שלם
    # מלכתחילה) - כמו שקורה בפועל בצילום קלף אמיתי בזווית - segmentation_reliable
    # אמור לרדת ל-False, גם אם כל צורה בודדת "הצליחה" להתפצל למשהו.
    image = _blank_page(width=500, height=100)
    # שלוש "מילים" צמודות מאוד (בלי שום רווח אמיתי) - הכל מתמזג לרכיב
    # רחב אחד ענק, שכולו מגיע רק דרך ניחוש-פיצול.
    x = 20
    for _ in range(15):
        _draw_letter(image, x=x, y=20, w=18, h=40, stroke=3)
        x += 19  # כמעט בלי רווח

    report = analyze_page(_encode_png(image))

    assert report["segmentation_reliable"] is False


def test_analyze_page_uniform_letters_high_quality():
    image = _blank_page(width=400)
    for i, x in enumerate([300, 250, 200, 150, 100, 50]):
        _draw_letter(image, x=x, y=20, w=20, h=40)

    report = analyze_page(_encode_png(image))

    assert report["shape_count"] == 6
    assert report["overall_quality"] > 0.8
    assert report["possible_touching"] == []
    assert report["unclear_regions"] == []


def test_analyze_page_does_not_flag_moderately_wide_component():
    # רחבה יחסית (פי 2.25) אבל בלי שום עדות פנימית לנגיעה - כמו אות
    # רחבה מטבעה. לא אמורה להיחשב "חשד לאותיות נוגעות".
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)
    _draw_letter(image, x=250, y=20, w=20, h=40)
    _draw_letter(image, x=180, y=20, w=20, h=40)
    _draw_letter(image, x=50, y=20, w=45, h=40)

    report = analyze_page(_encode_png(image))

    assert report["possible_touching"] == []
    assert report["lines"][0]["shape_count"] == 4  # לא פוצל


def test_analyze_page_flags_force_split_pieces_as_possible_touching():
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)
    _draw_letter(image, x=250, y=20, w=20, h=40)
    _draw_letter(image, x=180, y=20, w=20, h=40)
    # רחבה קיצונית (רוחב/גובה=2.5) בלי צוואר ובלי שקע - פיצול-בכוח
    _draw_letter(image, x=50, y=20, w=100, h=40)

    report = analyze_page(_encode_png(image))

    # הפלחים שנוצרו מהפיצול-בכוח מסומנים לבדיקה חזותית (ניחוש, לא ודאי)
    assert len(report["possible_touching"]) == 2
    assert all(t["reason"] == "force_split" for t in report["possible_touching"])
    assert len(report["lines"]) == 1
    assert report["lines"][0]["shape_count"] == 5  # 3 רגילות + 2 מהפיצול


def test_analyze_page_flags_ink_blot_inside_letter_hollow():
    # _draw_letter מצייר מתאר (לא מלא) - מדמה אות עם חלל פנימי (כמו
    # מ"ם סופית/סמ"ך). נקודה זעירה בתוך החלל, רחוקה מהמתאר עצמו,
    # אמורה להיחשד ככתם דיו בתוך האות - לא רעש רגיל.
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)
    _draw_letter(image, x=250, y=20, w=20, h=40)
    _draw_letter(image, x=200, y=20, w=20, h=40)
    _draw_letter(image, x=100, y=20, w=30, h=40)
    cv2.circle(image, (115, 40), 2, (0, 0, 0), thickness=-1)

    report = analyze_page(_encode_png(image))

    ink_blots = [t for t in report["possible_touching"] if t["reason"] == "ink_blot"]
    assert len(ink_blots) == 1
    # מסומן על תיבת האות המארחת (מעט רחבה מ-30x40 הנומינלי - עובי הקו
    # של המתאר עצמו נמדד גם הוא כחלק מהתיבה התוחמת)
    hx, hy, hw, hh = ink_blots[0]["bbox"]
    assert 95 <= hx <= 100 and 15 <= hy <= 20 and 30 <= hw <= 40 and 40 <= hh <= 50
    # הנקודה הזעירה לא נספרת כאות נפרדת בפני עצמה
    assert report["shape_count"] == 4


def test_analyze_page_does_not_flag_ink_blot_outside_any_letter():
    # רעש קטן שמרוחק מכל אות (למשל אבק/מרקם קלף בשוליים) לא אמור
    # להיחשד ככתם דיו - הוא לא נופל בתוך תיבת אף אות.
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)
    _draw_letter(image, x=250, y=20, w=20, h=40)
    _draw_letter(image, x=200, y=20, w=20, h=40)
    _draw_letter(image, x=100, y=20, w=20, h=40)
    cv2.circle(image, (170, 100), 2, (0, 0, 0), thickness=-1)  # רחוק מכל אות

    report = analyze_page(_encode_png(image))

    assert report["possible_touching"] == []
    assert report["shape_count"] == 4


def test_analyze_page_annotated_image_marks_ink_blot():
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)
    _draw_letter(image, x=250, y=20, w=20, h=40)
    _draw_letter(image, x=200, y=20, w=20, h=40)
    _draw_letter(image, x=100, y=20, w=30, h=40)
    cv2.circle(image, (115, 40), 2, (0, 0, 0), thickness=-1)

    report = analyze_page(_encode_png(image))

    annotated = cv2.imdecode(np.frombuffer(report["annotated_image_png"], np.uint8), cv2.IMREAD_COLOR)
    ink_blot = next(t for t in report["possible_touching"] if t["reason"] == "ink_blot")
    _assert_color_marked_near(annotated, image, ink_blot["bbox"], ANNOTATION_COLOR_TOUCHING)


def test_analyze_page_flags_blurry_line():
    image = _blank_page(width=200, height=250)
    # שורה חדה (4 אותיות - מעל סף MIN_SHAPES_PER_LINE_FOR_SHARPNESS)
    _draw_letter(image, x=140, y=20, w=20, h=40)
    _draw_letter(image, x=100, y=20, w=20, h=40)
    _draw_letter(image, x=60, y=20, w=20, h=40)
    _draw_letter(image, x=20, y=20, w=20, h=40)
    # שורה מטושטשת - אותם מלבנים, אבל עם טשטוש גאוסי חזק על האזור
    _draw_letter(image, x=140, y=140, w=20, h=40)
    _draw_letter(image, x=100, y=140, w=20, h=40)
    _draw_letter(image, x=60, y=140, w=20, h=40)
    _draw_letter(image, x=20, y=140, w=20, h=40)
    image[120:190, 15:170] = cv2.GaussianBlur(image[120:190, 15:170], (25, 25), 0)

    report = analyze_page(_encode_png(image))

    unclear_lines = {r["line"] for r in report["unclear_regions"]}
    assert 2 in unclear_lines
    assert 1 not in unclear_lines

    blurry = next(r for r in report["unclear_regions"] if r["line"] == 2)
    assert blurry["sharpness_ratio"] < 1.0

    assert {l["line"] for l in report["lines"]} == {1, 2}


def test_analyze_page_annotated_image_marks_unclear_region():
    image = _blank_page(width=200, height=250)
    _draw_letter(image, x=140, y=20, w=20, h=40)
    _draw_letter(image, x=100, y=20, w=20, h=40)
    _draw_letter(image, x=60, y=20, w=20, h=40)
    _draw_letter(image, x=20, y=20, w=20, h=40)
    _draw_letter(image, x=140, y=140, w=20, h=40)
    _draw_letter(image, x=100, y=140, w=20, h=40)
    _draw_letter(image, x=60, y=140, w=20, h=40)
    _draw_letter(image, x=20, y=140, w=20, h=40)
    image[120:190, 15:170] = cv2.GaussianBlur(image[120:190, 15:170], (25, 25), 0)

    report = analyze_page(_encode_png(image))

    annotated = cv2.imdecode(np.frombuffer(report["annotated_image_png"], np.uint8), cv2.IMREAD_COLOR)
    assert annotated is not None
    assert annotated.shape == image.shape
    _assert_color_marked_near(annotated, image, report["unclear_regions"][0]["bbox"], ANNOTATION_COLOR_UNCLEAR)


def test_analyze_page_annotated_image_marks_possible_touching():
    image = _blank_page(width=400)
    _draw_letter(image, x=300, y=20, w=20, h=40)
    _draw_letter(image, x=250, y=20, w=20, h=40)
    _draw_letter(image, x=180, y=20, w=20, h=40)
    _draw_letter(image, x=50, y=20, w=100, h=40)  # קיצוני - פיצול-בכוח

    report = analyze_page(_encode_png(image))

    annotated = cv2.imdecode(np.frombuffer(report["annotated_image_png"], np.uint8), cv2.IMREAD_COLOR)
    _assert_color_marked_near(annotated, image, report["possible_touching"][0]["bbox"], ANNOTATION_COLOR_TOUCHING)


def test_analyze_page_empty_image_returns_empty_report():
    image = _blank_page()
    report = analyze_page(_encode_png(image))

    assert report["shape_count"] == 0
    assert report["overall_quality"] is None
    assert report["possible_touching"] == []
    assert report["unclear_regions"] == []


def test_robust_height_reference_ignores_noise_cluster():
    # הרבה יותר "רעש" (גבהים קטנים) מ"אותיות" (גבהים גדולים) - חציון רגיל
    # היה יוצא קרוב לגובה הרעש; הפרדה מבוססת-Otsu אמורה להתעלם מהרעש
    noise = [3] * 40 + [4] * 30
    letters = [18, 19, 20, 21, 22]
    assert _robust_height_reference(noise + letters) == 20.0


def test_robust_height_reference_falls_back_to_plain_median_when_uniform():
    assert _robust_height_reference([10, 10, 10, 10]) == 10.0


def test_robust_height_reference_handles_empty_and_tiny_input():
    assert _robust_height_reference([]) == 0.0
    assert _robust_height_reference([5]) == 5.0


def test_extract_candidates_line_grouping_robust_to_dominant_noise():
    # הרבה יותר נקודות רעש בודדות מאשר אותיות אמיתיות - מדמה טקסטורת
    # רקע חזקה. חציון גובה תמים היה משתבש לכיוון גודל הרעש ומפרק כל
    # שורה אמיתית לשורות-רעש מדומות; ההפרדה המבוססת-Otsu אמורה להתעלם
    # מהרעש ולקבץ את שתי השורות האמיתיות נכון.
    image = _blank_page(width=400, height=300)
    _draw_letter(image, x=300, y=20, w=20, h=40)
    _draw_letter(image, x=250, y=20, w=20, h=40)
    _draw_letter(image, x=200, y=20, w=20, h=40)
    _draw_letter(image, x=300, y=200, w=20, h=40)
    _draw_letter(image, x=250, y=200, w=20, h=40)
    _draw_letter(image, x=200, y=200, w=20, h=40)

    rng = np.random.default_rng(0)
    for _ in range(150):
        x = int(rng.integers(0, image.shape[1] - 1))
        y = int(rng.integers(0, image.shape[0] - 1))
        image[y, x] = (0, 0, 0)

    candidates = extract_candidates(_encode_png(image))

    lines = sorted({c["line"] for c in candidates})
    assert lines == [1, 2]


def test_find_deviation_outliers_flags_only_extreme_values():
    # רוב הערכים בפיזור מתון (לא מספיק כדי לחשוד ברעש), אבל אחד קיצוני
    # לגמרי - MAD אמור לזהות רק אותו, לא את אלה שסתם קצת חורגים.
    values = [30, 35, 45, 50, 55, 60, 120]
    assert _find_deviation_outliers(values) == [6]


def test_find_deviation_outliers_handles_uniform_and_tiny_input():
    assert _find_deviation_outliers([]) == []
    assert _find_deviation_outliers([10]) == []
    assert _find_deviation_outliers([10, 10, 10, 10]) == []  # MAD=0 - אין מספיק שונות כדי לשפוט


def test_analyze_page_flags_height_outlier_in_quality_outliers():
    # כל האותיות ממורכזות באותו center_y (כדי שיישארו באותה שורה) אבל
    # עם פיזור גבהים רחב + אחת קיצונית - ציון עקביות הגובה אמור לצנוח
    # מתחת ל-QUALITY_BAD_THRESHOLD, וה-MAD אמור להצביע בדיוק על החריגה.
    image = _blank_page(width=400, height=220)
    center_y = 100
    heights = [30, 35, 45, 50, 55, 60, 120]
    xs = [300, 250, 200, 150, 100, 50, 0]
    for x, h in zip(xs, heights):
        y = center_y - h // 2
        _draw_letter(image, x=x, y=y, w=20, h=h)

    report = analyze_page(_encode_png(image))

    assert report["height_consistency"] < 0.75
    height_outliers = [q for q in report["quality_outliers"] if q["reason"] == "height"]
    assert len(height_outliers) == 1

    annotated = cv2.imdecode(np.frombuffer(report["annotated_image_png"], np.uint8), cv2.IMREAD_COLOR)
    _assert_color_marked_near(annotated, image, height_outliers[0]["bbox"], ANNOTATION_COLOR_QUALITY)


def test_analyze_page_no_quality_outliers_when_scores_are_good():
    image = _blank_page(width=400)
    for x in [300, 250, 200, 150, 100, 50]:
        _draw_letter(image, x=x, y=20, w=20, h=40)

    report = analyze_page(_encode_png(image))

    assert report["quality_outliers"] == []


def test_split_oversized_vertical_group_leaves_normal_height_alone():
    mask = np.full((25, 10), 255, dtype=np.uint8)
    box = {"bbox": [0, 0, 10, 25], "mask": mask}
    assert _split_oversized_vertical_group(box, median_h=20) == [box]


def test_split_oversized_vertical_group_splits_at_real_blank_gap():
    # שני בלוקי דיו מלאים עם רווח ריק לגמרי ביניהם - בדיוק כמו כשמיזוג
    # שברים משרשר בטעות דרך כמה סימנים קטנים בין שתי שורות טקסט נפרדות:
    # כל קפיצה בשרשרת קטנה בפני עצמה, אבל התוצאה גבוהה מדי לאות אחת.
    mask = np.zeros((60, 10), dtype=np.uint8)
    mask[0:25, :] = 255   # "אות" בשורה הראשונה
    mask[35:60, :] = 255  # "אות" בשורה השנייה - שורות 25-34 ריקות לגמרי
    box = {"bbox": [5, 3, 10, 60], "mask": mask}

    result = _split_oversized_vertical_group(box, median_h=20)

    assert len(result) == 2
    assert sorted(b["bbox"][3] for b in result) == [25, 25]


def test_split_oversized_vertical_group_leaves_gradual_shape_alone():
    # דיו קיים בכל שורה (אף פעם לא ריק לגמרי) - אין שקע אמיתי שמעיד על
    # גישור בין שורות, אז לא מפצלים בלי שום עדות (כמו שאר ההיגיון
    # בקובץ - עדיף רכיב גבוה מדי על פיצול שרירותי).
    mask = np.zeros((60, 10), dtype=np.uint8)
    for row in range(60):
        width = max(1, 10 - abs(row - 30) // 3)
        mask[row, :width] = 255
    box = {"bbox": [0, 0, 10, 60], "mask": mask}

    assert _split_oversized_vertical_group(box, median_h=20) == [box]


def test_detect_letter_boxes_ignores_flat_border_noise_near_letters():
    # רגרסיה: פס רעש שטוח-קיצוני (כמו שולי קלף/קו סריקה בשולי הדף) קרוב
    # לאותיות אמיתיות לא אמור להידבק אליהן דרך מיזוג-שברים ולמשוך את
    # התיבה שלהן למטה, גם אם המרחק ביניהם קטן מספיק למיזוג רגיל.
    image = _blank_page(width=300, height=150)
    _draw_letter(image, x=50, y=20, w=20, h=40)
    _draw_letter(image, x=100, y=20, w=20, h=40)
    _draw_letter(image, x=150, y=20, w=20, h=40)
    cv2.rectangle(image, (40, 64), (170, 67), (0, 0, 0), thickness=-1)

    boxes, median_h, median_w, _ink_marks = _detect_letter_boxes(image)

    assert len(boxes) == 3
    assert max(b["bbox"][3] for b in boxes) <= 50


def test_analyze_page_does_not_bridge_merge_across_two_lines():
    # רגרסיה: מיזוג שברים לא אמור לשרשר דרך רצף סימנים קטנים (כל קפיצה
    # ביניהם קטנה) עד שהוא מגשר בין שתי שורות טקסט נפרדות לרכיב ענק
    # אחד. שתי "שורות" עם פער אנכי אמיתי ביניהן - אף רכיב סופי לא אמור
    # להיות גבוה משמעותית מאות בודדת.
    image = _blank_page(width=300, height=200)
    for x in [50, 100, 150, 200]:
        _draw_letter(image, x=x, y=20, w=20, h=40)
    for x in [50, 100, 150, 200]:
        _draw_letter(image, x=x, y=110, w=20, h=40)

    report = analyze_page(_encode_png(image))

    assert report["shape_count"] == 8
