import sys
from pathlib import Path

import numpy as np
from PIL import ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import letter_templates as lt


def test_suggest_letter_handles_empty_input():
    assert lt.suggest_letter(None) == (None, None)
    assert lt.suggest_letter(np.zeros((0, 0), dtype=np.uint8)) == (None, None)


def test_suggest_letter_self_match_is_reliable():
    # תבניות מגופן אחד, שאילתה מאותו גופן - אמור לזהות את עצמו תמיד
    font = ImageFont.truetype(str(Path(lt.FONTS_DIR) / lt.FONT_FILES[0]), lt.RENDER_SIZE)
    templates = []
    for letter in lt.HEBREW_LETTERS:
        mask = lt._render_letter_mask(font, letter)
        if mask is not None:
            templates.append((letter, lt._feature_vector(mask)))

    correct = 0
    for letter, _ in templates:
        mask = lt._render_letter_mask(font, letter)
        guess, dist = lt.suggest_letter_with_templates(mask, templates)
        correct += guess == letter

    assert correct == len(templates)


def test_suggest_letter_cross_font_is_reasonably_accurate():
    # רגרסיה: תבניות מגופן אחד, שאילתות מהגופן השני (סגנון שונה) -
    # לא מושלם (זה ניחוש, לא זיהוי מובטח) אבל אמור להישאר סביר.
    # אם זה יורד משמעותית מתחת לזה, שינוי בקוד פגע בדיוק.
    ashkenaz = ImageFont.truetype(str(Path(lt.FONTS_DIR) / "stamashkenazclm-webfont.ttf"), lt.RENDER_SIZE)
    sefarad = ImageFont.truetype(str(Path(lt.FONTS_DIR) / "stamsefaradclm-webfont.ttf"), lt.RENDER_SIZE)

    templates = []
    for letter in lt.HEBREW_LETTERS:
        mask = lt._render_letter_mask(ashkenaz, letter)
        if mask is not None:
            templates.append((letter, lt._feature_vector(mask)))

    correct = 0
    total = 0
    for letter in lt.HEBREW_LETTERS:
        mask = lt._render_letter_mask(sefarad, letter)
        if mask is None:
            continue
        total += 1
        guess, dist = lt.suggest_letter_with_templates(mask, templates)
        correct += guess == letter

    assert total == len(lt.HEBREW_LETTERS)
    assert correct / total >= 0.7


def test_get_templates_loads_both_fonts():
    templates = lt._get_templates()
    assert len(templates) == 2 * len(lt.HEBREW_LETTERS)
