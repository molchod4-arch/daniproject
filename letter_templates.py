"""
ניחוש קלאסי (לא למידת מכונה) של אות עברית מתוך צורת רכיב, בעזרת
השוואת "ייצור אזורי" (zoning - צפיפות דיו ברשת תאים, טכניקה קלאסית
מזיהוי תווים) לתבניות שנוצרו מגופני STAM אמיתיים (stamashkenaz
ו-stamsefarad, בתיקיית fonts/).

חשוב מאוד: זה *ניחוש* בלבד, לא זיהוי מובטח. נבדק חצייה בין שני
הגופנים (בונים תבניות מגופן אחד, בודקים מול השני) - 21/27 (78%)
התאמות נכונות. על כתב יד אמיתי (עוד יותר שונות + רעש סריקה) הדיוק
צפוי להיות נמוך יותר. המטרה היחידה: ניחוש התחלתי סביר בעמוד האישור
כדי לצמצם הקלדה - לא לקבוע איזו אות זו בוודאות. המשתמש חייב עדיין
לאשר/לתקן.

ניסינו קודם Hu moments (בלתי-תלויים בסיבוב) - רק 5/27 (18%) בחציית
גופנים. אותיות עומדות תמיד זקופות (אין צורך בבלתי-תלות בסיבוב), אז
זה בזבז יכולת אבחנה במקום לעזור. ייצור אזורי, שדווקא כן רגיש
לפריסה המרחבית של הדיו, עבד הרבה יותר טוב.
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HEBREW_LETTERS = [
    "א", "ב", "ג", "ד", "ה", "ו", "ז", "ח", "ט", "י", "כ", "ך", "ל", "מ", "ם",
    "נ", "ן", "ס", "ע", "פ", "ף", "צ", "ץ", "ק", "ר", "ש", "ת",
]

FONTS_DIR = os.path.join(os.path.dirname(__file__), "fonts")
FONT_FILES = ["stamashkenazclm-webfont.ttf", "stamsefaradclm-webfont.ttf"]
RENDER_SIZE = 150

GRID = 8
CANVAS_SIZE = 32


def _render_letter_mask(font, letter):
    """מרנדר אות בודדת עם הגופן, מחזיר מסכה בינארית (0/255) חתוכה לתיבת התיחום של הדיו."""
    img = Image.new("L", (RENDER_SIZE * 2, RENDER_SIZE * 2), 255)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), letter, font=font)
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = RENDER_SIZE - w // 2 - bbox[0]
    y = RENDER_SIZE - h // 2 - bbox[1]
    draw.text((x, y), letter, font=font, fill=0)
    arr = np.array(img)
    _, binary = cv2.threshold(arr, 128, 255, cv2.THRESH_BINARY_INV)
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    return binary[y0:y1, x0:x1]


def _normalize_mask(mask, size=CANVAS_SIZE):
    """משנה קנה מידה (שומר על יחס רוחב/גובה) לקנבס ריבועי אחיד, ממורכז."""
    h, w = mask.shape
    scale = (size - 2) / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=np.uint8)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def _feature_vector(mask):
    """
    ייצור אזורי: מחלקים את הצורה (אחרי נרמול קנה-מידה) לרשת GRIDxGRID
    ומחשבים צפיפות דיו בכל תא - שומר על הפריסה המרחבית של הדיו בתוך
    האות, בניגוד ל-Hu moments שמתעלמים ממנה. מוסיפים גם יחס רוחב/גובה
    וצפיפות כוללת כתכונות משלימות (למשל מבדיל ו הצרה מ-ם הריבועית).
    """
    norm = _normalize_mask(mask)
    cell = CANVAS_SIZE // GRID
    density = [
        float(np.mean(norm[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] > 0))
        for r in range(GRID) for c in range(GRID)
    ]
    h, w = mask.shape
    aspect = w / h if h else 0.0
    overall_density = float(np.mean(mask > 0))
    return np.array(density + [aspect, overall_density])


def _build_templates():
    templates = []
    for font_file in FONT_FILES:
        font_path = os.path.join(FONTS_DIR, font_file)
        if not os.path.exists(font_path):
            continue
        font = ImageFont.truetype(font_path, RENDER_SIZE)
        for letter in HEBREW_LETTERS:
            mask = _render_letter_mask(font, letter)
            if mask is None:
                continue
            templates.append((letter, _feature_vector(mask)))
    return templates


_TEMPLATES = None


def _get_templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = _build_templates()
    return _TEMPLATES


def suggest_letter_with_templates(candidate_mask, templates):
    """כמו suggest_letter, אבל מקבל רשימת תבניות מפורשת (שימושי לבדיקות)."""
    if candidate_mask is None or candidate_mask.size == 0 or not templates:
        return None, None
    query = _feature_vector(candidate_mask)
    best_letter, best_dist = None, float("inf")
    for letter, template_features in templates:
        dist = float(np.linalg.norm(query - template_features))
        if dist < best_dist:
            best_letter, best_dist = letter, dist
    return best_letter, best_dist


def suggest_letter(candidate_mask):
    """
    מנחש איזו אות עברית מתאימה לצורה של candidate_mask (מסכה בינארית
    uint8, 0/255 - למשל b["mask"] מ-image_analysis), לפי מרחק הייצור
    האזורי לתבניות שנוצרו מגופני STAM. מחזיר (letter, distance);
    distance נמוך יותר = דמיון גבוה יותר. (None, None) אם אין תבניות
    זמינות (למשל קבצי הגופן חסרים) או שהמסכה ריקה.
    """
    return suggest_letter_with_templates(candidate_mask, _get_templates())
