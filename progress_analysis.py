"""
ניתוח עקביות ואיכות כתיבה לאותיות סת"ם, מתוך מדידות גיאומטריות.

חשוב מאוד - גבולות האחריות של המודול:

1. המודול הזה *לא* מבצע זיהוי תמונה (OCR/CV) בעצמו. הוא מצפה לקבל
   letter_details - רשימת מדידות שכבר חולצו ממקור כלשהו (תמונה סרוקה,
   טאבלט דיגיטלי, מדידה ידנית וכו'). איך המדידות הגיעו הוא ענף נפרד.

2. המודול הזה *לא* פוסק הלכה. ה-flags שהוא מפיק הם אינדיקציה
   גיאומטרית בלבד, לפי ספים (thresholds) שניתנים להחלפה - לא קביעה
   סופית של כשרות. כל החלטה הלכתית לגבי כתב בפועל חייבת להיבדק
   ולהיות מאושרת על ידי סופר/רב מוסמך. אין להסתמך על הכלי הזה
   כתחליף לבדיקת מומחה.

מבנה נתונים צפוי לכל פריט ב-letter_details:
{
    "letter": "ה",              # התו העברי
    "line": 3,                  # מספר שורה (1-based)
    "index_in_line": 12,        # מיקום בתוך השורה
    "height": 4.2,              # גובה מדוד
    "width": 3.1,               # רוחב מדוד
    "stroke_width": 0.6,        # עובי הקו
    "baseline_y": 118.4,        # מיקום קו הבסיס (לעקביות שורה)
    "geometry": {               # מדידות ספציפיות לבדיקות הלכתיות (אופציונלי)
        "leg_gap": 0.15,         # מרווח בין רגל לגוף (רלוונטי ל-ה/ק)
        "head_gap": 0.22,        # מרווח בין ראש לגוף (רלוונטי ל-צ)
        "left_neighbor_gap": 0.4,# מרווח מהאות השכנה משמאל
    },
}

כל השדות אופציונליים - חישובים שחסר להם קלט פשוט מדלגים במקום לקרוס.
"""

from statistics import mean, pstdev


DEFAULT_THRESHOLDS = {
    # "he"/"qof" - נגיעה בין הרגל לגוף: מרווח קטן = חשוד/נוגע.
    "leg_gap_confirmed": 0.05,   # מתחת לזה: נגיעה מאושרת
    "leg_gap_suspected": 0.15,   # מתחת לזה (ומעל confirmed): חשד בלבד

    # "tsadi" - ניתוק בין הראש לגוף: מרווח גדול = חשוד/מנותק.
    "head_gap_suspected": 0.15,  # מעל זה: חשד לניתוק
    "head_gap_confirmed": 0.25,  # מעל זה: ניתוק מאושר

    # נגיעה כללית בין אותיות שכנות: מרווח קטן = חשוד/נוגע.
    "neighbor_gap_confirmed": 0.05,
    "neighbor_gap_suspected": 0.12,
}
# הספים לעיל הם ערכי ברירת מחדל שרירותיים לצורך פיתוח/בדיקות -
# אין להשתמש בהם על כתב אמיתי בלי שסופר/רב מוסמך אישר את הגדרים.


def _consistency_score(values):
    """
    ציון עקביות בין 0 ל-1 מתוך רשימת מדידות (למשל גבהים של כל המופעים
    של אות מסוימת). 1 = אין שונות, 0 = שונות גבוהה.

    מבוסס על מקדם השונות (CV = סטיית תקן / ממוצע), ממופה ליניארית
    לטווח 0-1 כך ש-CV=0 -> 1.0 ו-CV>=0.5 -> 0.0.
    """
    if not values or len(values) < 2:
        return None
    m = mean(values)
    if m == 0:
        return None
    cv = pstdev(values) / m
    score = 1.0 - (cv / 0.5)
    return max(0.0, min(1.0, score))


def build_progress_summary(letter_details):
    """
    מקבץ letter_details לפי סוג אות ולפי שורה, ומחשב ציוני עקביות.

    מחזיר:
    {
        "letter_consistency": [
            {"letter": "א", "count": 14, "consistency_score": 0.87},
            ...
        ],
        "line_consistency": {
            "consistency_score": 0.91,   # או None אם אין מספיק נתונים
            "per_line": [{"line": 1, "baseline_std": 0.02}, ...],
        },
    }

    אותיות עם פחות משני מופעים (או בלי מספיק מדידות) לא מקבלות ציון
    ולא מופיעות ב-letter_consistency, כדי לא להמציא עקביות משום מקום.
    """
    by_letter = {}
    for item in letter_details:
        by_letter.setdefault(item["letter"], []).append(item)

    letter_consistency = []
    for letter, items in by_letter.items():
        heights = [i["height"] for i in items if "height" in i]
        widths = [i["width"] for i in items if "width" in i]
        strokes = [i["stroke_width"] for i in items if "stroke_width" in i]

        sub_scores = [
            s for s in (
                _consistency_score(heights),
                _consistency_score(widths),
                _consistency_score(strokes),
            ) if s is not None
        ]
        if not sub_scores:
            continue

        letter_consistency.append({
            "letter": letter,
            "count": len(items),
            "consistency_score": mean(sub_scores),
        })

    by_line = {}
    for item in letter_details:
        if "line" in item and "baseline_y" in item:
            by_line.setdefault(item["line"], []).append(item["baseline_y"])

    per_line = [
        {"line": line, "baseline_std": pstdev(ys) if len(ys) > 1 else 0.0}
        for line, ys in sorted(by_line.items())
    ]

    if per_line:
        avg_std = mean(pl["baseline_std"] for pl in per_line)
        line_score = max(0.0, min(1.0, 1.0 - (avg_std / 0.5)))
    else:
        line_score = None

    return {
        "letter_consistency": letter_consistency,
        "line_consistency": {
            "consistency_score": line_score,
            "per_line": per_line,
        },
    }


def generate_report(letter_details, thresholds=None):
    """
    בונה דוח מלא מתוך letter_details: המדידות כפי שהתקבלו + flags
    גיאומטריים.

    flags אפשריים (type):
    - "he_qof_leg_touching"       - נגיעה מאושרת בין רגל לגוף (ה/ק)
    - "he_qof_leg_close"          - חשד בלבד (לא חוסם תמחור)
    - "tsadi_head_separated"      - ניתוק מאושר בין ראש לגוף (צ)
    - "tsadi_head_near_separated" - חשד בלבד (לא חוסם תמחור)
    - "confirmed_touching_letters"- נגיעה מאושרת בין אותיות שכנות
    - "letters_close"             - חשד בלבד (לא חוסם תמחור)

    שים לב: ההבחנה בין "מאושר" ל"חשד" נעשית כאן דרך *שם ה-type*,
    לא שדה confidence נפרד - כי pricing.calculate_valuation מסנן
    בעיות חוסמות לפי type בלבד. אל תוסיף type בשם "מאושר" בלי
    שהוא באמת עומד בסף המחמיר.

    thresholds: להחלפה לפי הצורך - ראה DEFAULT_THRESHOLDS. שים לב
    שאלה ספים גיאומטריים בלבד, לא פסיקה הלכתית.
    """
    thresholds = thresholds or DEFAULT_THRESHOLDS
    flags = []

    for item in letter_details:
        letter = item.get("letter")
        geometry = item.get("geometry") or {}
        location = {"line": item.get("line"), "index_in_line": item.get("index_in_line")}

        if letter in ("ה", "ק") and "leg_gap" in geometry:
            gap = geometry["leg_gap"]
            if gap <= thresholds["leg_gap_confirmed"]:
                flags.append({
                    "type": "he_qof_leg_touching",
                    "letter": letter,
                    "location": location,
                    "measured_gap": gap,
                })
            elif gap <= thresholds["leg_gap_suspected"]:
                flags.append({
                    "type": "he_qof_leg_close",
                    "letter": letter,
                    "location": location,
                    "measured_gap": gap,
                })

        if letter == "צ" and "head_gap" in geometry:
            gap = geometry["head_gap"]
            if gap >= thresholds["head_gap_confirmed"]:
                flags.append({
                    "type": "tsadi_head_separated",
                    "letter": letter,
                    "location": location,
                    "measured_gap": gap,
                })
            elif gap >= thresholds["head_gap_suspected"]:
                flags.append({
                    "type": "tsadi_head_near_separated",
                    "letter": letter,
                    "location": location,
                    "measured_gap": gap,
                })

        if "left_neighbor_gap" in geometry:
            gap = geometry["left_neighbor_gap"]
            if gap <= thresholds["neighbor_gap_confirmed"]:
                flags.append({
                    "type": "confirmed_touching_letters",
                    "letter": letter,
                    "location": location,
                    "measured_gap": gap,
                })
            elif gap <= thresholds["neighbor_gap_suspected"]:
                flags.append({
                    "type": "letters_close",
                    "letter": letter,
                    "location": location,
                    "measured_gap": gap,
                })

    return {
        "letter_details": letter_details,
        "flags": flags,
    }
