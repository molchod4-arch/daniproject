"""
מחשבון תמחור לכתב סת"ם, מבוסס על מדדי האיכות מ-progress_analysis.py.

חשוב מאוד: המודול הזה *לא* קובע תעריפים - כל המספרים (תעריף בסיס,
ספי איכות, אחוזי פרמיה/הנחה) מוזנים על ידי המשתמש. אין לי גישה
לתעריפי שוק אמיתיים של סופרי סת"ם, ולא נכון שאני אמציא אותם.

המחשבון רק מיישם *באופן שקוף* תעריפים שכבר סוכמו, על סמך מדדי
האיכות שהמערכת מודדת - כדי שהתהליך יהיה עקבי ומתועד, לא שרירותי.
"""

from progress_analysis import build_progress_summary


DEFAULT_TIERS = [
    {"min_score": 0.90, "label": "מהודר", "multiplier": 1.2},
    {"min_score": 0.75, "label": "תקני", "multiplier": 1.0},
    {"min_score": 0.55, "label": "סביר", "multiplier": 0.9},
    {"min_score": 0.0, "label": "טעון שיפור", "multiplier": 0.8},
]
# ארבע דרגות: מכפילים שנקבעו כדוגמה בלבד - פרמיה 20% לדרגת "מהודר",
# הנחה 20% לדרגת "טעון שיפור", ודרגת ביניים "סביר" בין "תקני" לבין
# "טעון שיפור" (0.55-0.75) עם מכפיל אמצע. ניתן לשנות ספים/מכפילים/
# תוויות דרך הטופס בכל תמחור בודד - אלה רק ברירת מחדל להתחיל ממנה.

# בעיות הלכתיות *מאושרות* בלבד (לא חשד) - ראה progress_analysis.generate_report
# להבחנה בין type מאושר ל-type של חשד בלבד.
CRITICAL_FLAG_TYPES = {"he_qof_leg_touching", "tsadi_head_separated", "confirmed_touching_letters"}


def pick_tier(overall_quality, tiers=None):
    """מחזיר את דרגת האיכות (dict מתוך tiers) שמתאימה לציון - לשימוש גם מחוץ לתמחור עצמו."""
    tiers = tiers or DEFAULT_TIERS
    return next((t for t in tiers if overall_quality >= t["min_score"]), tiers[-1])


def _price_from_tier(overall_quality, total_units, base_rate, tiers, rate_unit):
    tier = pick_tier(overall_quality, tiers)
    base_total = base_rate * total_units if total_units else None
    final_total = base_total * tier["multiplier"] if base_total is not None else None

    return {
        "status": "priced",
        "overall_quality": round(overall_quality, 3),
        "tier": tier["label"],
        "multiplier": tier["multiplier"],
        "total_units": total_units,
        "rate_unit": rate_unit,
        "base_rate": base_rate,
        "base_total": round(base_total, 2) if base_total is not None else None,
        "final_total": round(final_total, 2) if final_total is not None else None,
        "breakdown": (
            f"{total_units} {rate_unit} × {base_rate} = {base_total:.2f} "
            f"(בסיס) × {tier['multiplier']} ({tier['label']}) = {final_total:.2f}"
            if final_total is not None else "לא ניתן לחשב - חסר total_units"
        ),
    }


def calculate_valuation_from_quality(overall_quality, total_units, base_rate,
                                      tiers=None, blocked_reason=None, rate_unit="צורה"):
    """
    גרסה כללית של calculate_valuation לזרימת ניתוח-עמוד-שלם
    (image_analysis.analyze_page) - בלי letter_details/report_flags
    מפורטים, כי אין שם זיהוי אות בודדת. total_units סופר *צורות
    שזוהו בתמונה*, לא אותיות שאושרו ותויגו.

    blocked_reason: אם סופק (למשל בגלל ממצאי "אולי אותיות נוגעות"
    בעמוד), התמחור נחסם עם הסיבה הזו - במקום בדיקת report_flags
    שאין כאן.
    """
    tiers = tiers or DEFAULT_TIERS

    if blocked_reason:
        return {"status": "blocked", "reason": blocked_reason, "overall_quality": overall_quality}

    if overall_quality is None:
        return {"status": "insufficient_data", "reason": "אין מספיק נתונים לחישוב איכות"}

    return _price_from_tier(overall_quality, total_units, base_rate, tiers, rate_unit)


def calculate_valuation(letter_details, report_flags, base_rate, rate_unit="letter",
                         tiers=None, block_on_critical=True):
    """
    letter_details: מ-generate_report (report['letter_details'])
    report_flags: מ-generate_report (report['flags'])
    base_rate: תעריף הבסיס שלך, במטבע שלך (למשל 2.5 ש"ח לאות)
    rate_unit: "letter" (לפי מספר אותיות) - יחידת המדידה שעליה base_rate חל
    tiers: רשימת דרגות איכות מותאמות אישית (ברירת מחדל: DEFAULT_TIERS,
           עם multiplier=1.0 בכל הדרגות - יש להחליף לפי הסכם אמיתי)
    block_on_critical: אם True (ברירת מחדל), נוכחות בעיה הלכתית מאושרת
           (לא רק חשד) חוסמת תמחור מלא - הכתב טעון תיקון לפני מכירה.

    מחזיר פירוט שקוף: כמה אותיות, איזו דרגה, איזה מכפיל, ומה הסכום הסופי -
    לא רק מספר יבש.
    """
    tiers = tiers or DEFAULT_TIERS
    summary = build_progress_summary(letter_details)

    # ציון איכות כולל - ממוצע של עקביות אותיות ועקביות שורות
    letter_scores = [l["consistency_score"] for l in summary["letter_consistency"]]
    avg_letter_consistency = sum(letter_scores) / len(letter_scores) if letter_scores else None
    line_score = summary["line_consistency"].get("consistency_score")

    scores = [s for s in [avg_letter_consistency, line_score] if s is not None]
    overall_quality = sum(scores) / len(scores) if scores else None

    # בדיקת חסימה הלכתית - בעיות *מאושרות*, לא רק חשד
    critical_flags = [f for f in report_flags if f["type"] in CRITICAL_FLAG_TYPES]

    if block_on_critical and critical_flags:
        return {
            "status": "blocked",
            "reason": f"נמצאו {len(critical_flags)} בעיות הלכתיות מאושרות - יש לתקן לפני תמחור סופי",
            "critical_flags": critical_flags,
            "overall_quality": overall_quality,
        }

    if overall_quality is None:
        return {"status": "insufficient_data", "reason": "אין מספיק נתונים לחישוב איכות"}

    total_units = len(letter_details) if rate_unit == "letter" else None
    return _price_from_tier(overall_quality, total_units, base_rate, tiers, rate_unit)
