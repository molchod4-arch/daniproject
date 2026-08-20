"""
חילוץ חצי-אוטומטי של מועמדים לאותיות מתוך תמונה, בעזרת עיבוד תמונה
קלאסי (OpenCV) - *בלי* מודל למידת-מכונה.

מה זה עושה:
1. ממיר את התמונה לשחור-לבן: בינריזציה *אדפטיבית* (סף מקומי, לא סף
   גלובלי אחיד כמו Otsu) - נחוץ לתמונות אמיתיות עם רקע לא אחיד
   (טקסטורת חומר/נייר, תאורה לא שווה, צל); סף גלובלי נכשל על כאלה
   (במקרה שנבדק - Otsu מיזג רכיב ענק אחד שכלל גם רקע). כדי לנקות רעש
   עדין שהסף האדפטיבי רגיש לו (למשל טקסטורת הרקע עצמה), מופעלת אחריו
   "פתיחה" מורפולוגית (שחיקה+התפחות, גרעין 3x3).
2. מוצא רכיבים קשירים (connected components) - כל אחד מועמד ראשוני לאות
3. ממזג רכיבים סמוכים וקטנים שנראים כמו שברים של אותה אות שנשברה
   (קו דק מדי / דחיסת תמונה שניתקה חלק ממנה) - עוזר במיוחד לאותיות
   קטנות כמו יו"ד, שבהן חלק מהאות עלול להיחתך לרכיב נפרד ולהיפסל
   כ"רעש" אם לא ממזגים אותו בחזרה.
4. מסנן רעש אמיתי לפי גודל *יחסי* לגובה האות החציוני בעמוד (לא סף
   פיקסלים קבוע) - כדי שזה יעבוד גם ברזולוציות שונות. "חציוני" כאן
   הוא לא חציון גולמי (ראה _robust_height_reference) - אם רעש עדין
   נפוץ בהרבה יותר מהאותיות עצמן, החציון הגולמי משתבש לכיוון גודל
   הרעש; Otsu על *התפלגות הגבהים* (לא על פיקסלים) מפריד אוטומטית בין
   אשכול הרעש לאשכול האותיות לפני חישוב החציון.
5. מקבץ לשורות לפי מיקום אנכי, וממיין כל שורה מימין לשמאל (כיוון
   קריאה עברי)
6. מודד גובה/רוחב/עובי-קו-משוער/מרווח לשכן משמאל לכל מועמד, ומנרמל
   את כל המדידות ביחס לגובה האות החציוני.
7. מנסה לפצל רכיבים רחבים-מהרגיל (כנראה כמה אותיות נוגעות) בשלוש
   רמות, מהמדויקת לגסה ביותר:
   א. watershed על טרנספורם-מרחק - מחפש "צוואר" דק ומובהק בין שתי
      אותיות ומפצל שם (מסומן "auto_split") - הכי אמין, כשיש כזה.
   ב. אם אין צוואר מספיק דק ל-watershed - בודקים שקעים (מינימום
      מקומי) בפרופיל צפיפות הדיו לפי עמודה: מקום שבו יש פחות דיו
      אנכית (למשל גשר בין אותיות שקצר יותר מגוף האות, גם אם לא דק
      מספיק ל-watershed) מסמן חיתוך שם, במרכז השקע (מסומן
      "force_split") - עדיין ניחוש, אבל מבוסס על פיקסלים אמיתיים
      ולא רק חלוקה שרירותית.
   ג. אם גם שקע לא נמצא ואין שום עדות פנימית אחרת - *לא מפצלים ולא
      מסמנים בחשד*. אותיות עבריות שונות זו מזו מאוד ברוחב הטבעי
      (ם/ע/ת רחבות בהרבה מ-ו/י/ר), אז רוחב חריג לבדו - בלי צוואר
      ובלי שקע - כנראה סתם אות רחבה, לא נגיעה. רק אם היחס רוחב/גובה
      קיצוני במיוחד (UNEXPLAINED_ASPECT_RATIO) עדיין מנחשים בחלוקה
      גסה למספר פלחים שווים (מסומן "force_split") - כי גוש ענק בלי
      שום פיצול גרוע יותר מניחוש גס.
   "רחב מהרגיל" (לבדיקה, לא עדיין להאשים) נמדד יחסית ל*גובה הרכיב
   עצמו* - לא לרוחב חציוני בעמוד. הסיבה הכפולה: (א) אותיות עבריות
   שונות מאוד ברוחב הטבעי, אז השוואה לאותיות אחרות בעמוד יוצרת
   false positives על אותיות רחבות-אך-כשרות; (ב) אם שורה שלמה (או כל
   העמוד) התמזגו לרכיב ענק אחד, אין שום רכיב "רגיל" אחר להשוואה. אבל
   כל אות עברית, גם הרחבה שבהן, נשארת קרובה למרובע (רוחב ≈ גובה) -
   שני מרובעים צמודים כבר לא, אז היחס רוחב/גובה העצמי הוא סימן אמין
   בלי תלות בתוכן שאר העמוד. רק אם גם הפיצול-בכוח נכשל (מקרה קצה
   נדיר), המועמד נשאר שלם ומסומן "suspected_merge".

המודול חושף שתי פונקציות ברמה העליונה:
- `extract_candidates` - מועמדים בודדים לתיוג ידני (זרימת /extract).
- `analyze_page` - ניתוח כללי של העמוד השלם, בלי לתייג אף אות
  בנפרד: עקביות גובה/עובי-קו/יישור-שורות מחושבת על כל הצורות יחד,
  ובנוסף מצביע על צורות רחבות-מהרגיל (חשד לאותיות נוגעות) ועל
  שורות שצולמו בחדות נמוכה משמעותית משאר העמוד (Laplacian variance
  יחסי - לא סף מוחלט) ולכן לא אמינות לניתוח (זרימת /scan).

מה זה *לא* עושה - חשוב לזכור:
- *לא* מזהה איזו אות עברית זו. זה עדיין דורש אישור/הקלדה של המשתמש -
  אין כאן מודל OCR מאומן על כתב אשורי (סת"ם), ובלי דאטה מתויג
  אי אפשר לבנות כזה באמינות.
- *לא מבטיח* לפצל נכון אותיות נוגעות - הניסיון האוטומטי (watershed)
  עובד רק כשיש "צוואר" דק וברור בין שתי אותיות; אותיות שנוגעות על
  פני שטח רחב (לא בנקודה אחת) לא יפוצלו, ונשארות מסומנות
  כ"suspected_merge" לפיצול ידני.
- *לא* מודד leg_gap/head_gap (המרווח הפנימי בתוך אות ה/ק/צ) - שדות
  אלה נשארים ריקים לעריכה/הזנה ידנית של המשתמש כשרלוונטי.
- עובי הקו הוא *הערכה גסה* (ממוצע טרנספורם-מרחק על השטח), לא מדידה
  מדויקת.
"""

import cv2
import numpy as np

REFERENCE_HEIGHT = 4.0  # יחידת ייחוס תואמת ל-DEFAULT_THRESHOLDS ב-progress_analysis

MIN_RAW_AREA = 3  # רק לסינון "אבק" חד-פיקסלי לפני שיודעים מה גודל האות הטיפוסי
LINE_GROUPING_FACTOR = 0.6  # חלק מהגובה החציוני שמותר לסטות בין מרכזי שורה

FRAGMENT_MERGE_GAP_RATIO = 0.12  # מרווח אופקי קטן מזה * גובה חציוני => שבר של אותה אות
FRAGMENT_MERGE_VERTICAL_RATIO = 0.7  # כנ"ל אנכית - מרחק בין המרכזים
FRAGMENT_MAX_HEIGHT_RATIO = 0.85  # שני רכיבים "שלמים" (גובה קרוב לחציון) לא מתמזגים זה עם
                                   # זה - רק אם לפחות אחד נמוך משמעותית (כנראה שבר, לא אות שלמה)
NOISE_HEIGHT_RATIO = 0.15  # אחרי מיזוג שברים, רכיב נמוך מזה * גובה חציוני = רעש

INK_MARK_CONTAINMENT_MARGIN = 0.15  # שוליים יחסיים לגודל האות המארחת - רכיב "רעש" קטן
                                     # שנופל בתוך התיבה המכווצת הזו (לא רק נוגע בשוליים)
                                     # נחשד ככתם דיו בחלל האות, לא רעש חיצוני

RAW_FLAT_NOISE_ASPECT_RATIO = 2.5  # רכיב גולמי שרוחב/גובה שלו מעל זה - נמוך ורחב, לא כמו שבר-אות
RAW_FLAT_NOISE_HEIGHT_RATIO = 0.5  # וגם נמוך מזה * הגובה החציוני הגולמי - פס רעש/גבול, לא תג/נקודה

WIDE_COMPONENT_RATIO = 1.5  # רוחב/גובה מעל זה => שווה *לבדוק* אם זה נגיעה (לא עדיין להאשים) -
                             # רוב האותיות בעברית, גם הרחבות שבהן (ם/ע/ת), לא עוברות את זה
UNEXPLAINED_ASPECT_RATIO = 2.2  # רוחב/גובה מעל זה, גם בלי שום עדות פנימית (לא watershed
                                 # ולא שקע) - כנראה בכל זאת כמה אותיות, שווה סיכון בפיצול-בכוח
MIN_HEIGHT_FOR_WIDE_CHECK = 0.65  # רכיב נמוך מזה * גובה חציוני בעמוד כנראה שבר-אות שלא
                                   # התמזג לגמרי - בדיקת רוחב/גובה לא אמינה עליו, מדלגים

MIN_SPLIT_PIECE_HEIGHT_RATIO = 0.5  # פלח מפיצול watershed נמוך מזה * גובה הרכיב המקורי
                                     # הוא כנראה שבר-רעש של ה-watershed (למשל קצה דק שנשבר
                                     # לתת-אזור זעיר), לא אות אמיתית - דוחים את הפיצול כולו


TEXTURE_FLOOD_MIN_HEIGHT = 8  # רכיב נמוך מזה (בפיקסלים) אחרי הבינריזציה/פתיחה הראשונה
                              # כמעט תמיד גרגר טקסטורה, לא אפילו שבר-אות
TEXTURE_FLOOD_FRACTION = 0.5  # אם יותר מהחלק הזה מהרכיבים הגולמיים קטנים
                              # מ-TEXTURE_FLOOD_MIN_HEIGHT - התמונה "מוצפת" בטקסטורה
                              # (למשל צילום קלף אמיתי עם מרקם עור, לא סריקה נקייה) -
                              # מריצים בינריזציה שנייה עם חלון גדול יותר וטשטוש קל
TEXTURE_PASS_BLOCK_SIZE = 25  # חלון בינריזציה למעבר-הטקסטורה - גדול מברירת המחדל כדי
                              # שגרגר עדין לא ייחשב "קצה" בפני עצמו, אבל לא גדול מדי -
                              # חלון ענק (נבדק: 51) "בולע" גם רווחים אמיתיים בין אותיות
                              # סמוכות ומאחד מילים/שורות שלמות לרכיב אחד - נבדק חזותית
                              # מול תמונת קלף אמיתית שהניעה את הפיצ'ר הזה.
TEXTURE_PASS_BILATERAL_D = 9        # קוטר שכנות לפילטר הבילטרלי (ראה למטה)
TEXTURE_PASS_BILATERAL_SIGMA = 75   # sigmaColor=sigmaSpace - עוצמת ההחלקה


def _adaptive_binary(gray, block_size, denoise=False):
    if denoise:
        # פילטר בילטרלי (לא טשטוש גאוסי רגיל) - משמר קצוות חדים (קווי דיו)
        # תוך דיכוי תנודות עדינות (מרקם קלף) - נבדק חזותית מול טשטוש גאוסי
        # רגיל, ששיטח גם את קצוות האותיות עצמן ותרם למיזוגים שגויים בין
        # אותיות סמוכות.
        gray = cv2.bilateralFilter(gray, TEXTURE_PASS_BILATERAL_D, TEXTURE_PASS_BILATERAL_SIGMA, TEXTURE_PASS_BILATERAL_SIGMA)
    if block_size % 2 == 0:
        block_size += 1
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 15,
    )
    # סף אדפטיבי רגיש יותר לרעש עדין (אבק, טקסטורת נייר/חומר) מסף Otsu
    # הגלובלי - "פתיחה" מורפולוגית (שחיקה+התפחות) מנקה נקודות רעש בודדות
    # בלי לפגוע משמעותית בצורת האותיות עצמן. גרעין 2x2 לא הספיק לנקות
    # רעש טקסטורה אמיתי (נבדק על תמונה עם רקע מחוספס); גרעין 4x4 כבר
    # שובר אותיות דקות. 3x3 הוא שיווי המשקל שנבדק חזותית ועבד.
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def _binarize(image_bgr):
    """
    בינריזציה אדפטיבית (סף מקומי, לא סף גלובלי אחיד לכל התמונה) -
    Otsu (סף גלובלי) נכשל קשות על תמונות אמיתיות עם רקע לא אחיד
    (טקסטורה, תאורה לא שווה, צל) - במקרה קיצוני אחד שנבדק, Otsu סימן
    47% מהתמונה כ"דיו" (התמזגות של כל העמוד לרכיב ענק אחד), ואילו סף
    אדפטיבי סימן ~8% - קרוב למצופה מטקסט אמיתי. גודל החלון מותאם לגובה
    התמונה כך שזה עובד גם ברזולוציות שונות.

    מעבר שני, רק כשצריך: בצילום אמיתי של קלף (טקסטורת עור, תאורה לא
    אחידה, זווית מצלמה) חלון הבינריזציה הרגיל - שמחושב יחסית לגובה
    התמונה בפיקסלים - יכול להיות קטן מדי ביחס לגודל האותיות בפועל,
    וכל גרגר עור נחשב "קצה" בפני עצמו. התוצאה: מאות רכיבי-רעש זעירים
    (נבדק על צילום אמיתי - 2721 רכיבים גולמיים, 79% מהם נמוכים מ-8
    פיקסלים, לעומת מאות בודדות של אותיות אמיתיות שהיו צריכות להיות שם).
    מזהים את המצב הזה (רוב הרכיבים הגולמיים זעירים) ומריצים בינריזציה
    שנייה עם חלון גדול יותר + החלקה בילטרלית - זה מדכא את הטקסטורה
    העדינה ומשאיר את קווי הדיו (עבים יותר) שלמים. לא מריצים את זה
    כברירת מחדל על כל תמונה כי גם החלון המוגדל הזה, על תמונה נקייה
    (כמו סריקה טובה או תמונות הבדיקה הסינתטיות), עלול לגרום למיזוגים
    שגויים בין אותיות קרובות - עדיף לשמור על ההתנהגות הרגילה כשאין
    סימן שהיא נכשלת.

    *** מגבלה ידועה, לא נפתרה במלואה ***: גם המעבר השני עדיין נוטה
    למזג אותיות סמוכות בתוך אותה מילה (לא רק לדכא טקסטורה) בצילומים
    אמיתיים עם רווחים צרים בין אותיות - שיפור משמעותי ביחס למצב
    הקודם (הצפת-רעש), אבל עדיין לא מפריד כל אות בנפרד באמינות גבוהה
    על תמונות כאלה. לשיפור נוסף נדרשת עבודה ייעודית על שלב הפרדת
    האותיות עצמו (watershed/_attempt_split_wide_boxes), לא רק על
    הבינריזציה.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    block_size = int(np.clip(round(gray.shape[0] / 100), 15, 51))
    binary = _adaptive_binary(gray, block_size)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    raw_heights = stats[1:, 3]
    if len(raw_heights) > 0:
        small_fraction = float(np.mean(raw_heights < TEXTURE_FLOOD_MIN_HEIGHT))
        if small_fraction > TEXTURE_FLOOD_FRACTION:
            binary = _adaptive_binary(gray, TEXTURE_PASS_BLOCK_SIZE, denoise=True)

    return binary


def _raw_components(binary):
    """כל הרכיבים הקשירים, בלי סינון לפי סוג/גודל אות - רק אבק חד-פיקסלי מוסר."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for i in range(1, num_labels):  # מדלגים על 0 - הרקע
        x, y, w, h, area = stats[i]
        if area < MIN_RAW_AREA:
            continue
        local_mask = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        boxes.append({"bbox": [int(x), int(y), int(w), int(h)], "mask": local_mask})
    return boxes


def _gap_1d(s1, e1, s2, e2):
    """מרווח בין שני קטעים חד-ממדיים; 0 או שלילי אם הם חופפים."""
    return max(s2 - e1, s1 - e2, 0)


def _should_merge_fragments(b1, b2, median_h):
    x1, y1, w1, h1 = b1["bbox"]
    x2, y2, w2, h2 = b2["bbox"]

    # מיזוג נועד לחבר בחזרה *שברים* של אות אחת שנשברה (שניהם נמוכים
    # משמעותית מאות מלאה) - לא לחבר שתי אותיות שלמות שכבר נראות מלאות
    # וקרובות זו לזו. בלי הבדיקה הזו, שרשרת של אותיות סמוכות (כל אחת
    # קרובה לשכנתה במעט) מתמזגת כולה יחד ל"גוש" ענק (union-find עובר
    # דרך כל השרשרת) - נצפה בפועל בתמונה אמיתית (רכיבים עד פי 6
    # מהגובה החציוני, שכולם נוצרו מהמיזוג ולא היו קיימים ברכיבים הגולמיים).
    if h1 >= median_h * FRAGMENT_MAX_HEIGHT_RATIO and h2 >= median_h * FRAGMENT_MAX_HEIGHT_RATIO:
        return False

    x_gap = _gap_1d(x1, x1 + w1, x2, x2 + w2)
    y_gap = _gap_1d(y1, y1 + h1, y2, y2 + h2)
    return (
        x_gap < FRAGMENT_MERGE_GAP_RATIO * median_h
        and y_gap < FRAGMENT_MERGE_VERTICAL_RATIO * median_h
    )


def _merge_box_pair(b1, b2):
    x1, y1, w1, h1 = b1["bbox"]
    x2, y2, w2, h2 = b2["bbox"]
    x = min(x1, x2)
    y = min(y1, y2)
    new_w = max(x1 + w1, x2 + w2) - x
    new_h = max(y1 + h1, y2 + h2) - y

    mask = np.zeros((new_h, new_w), dtype=np.uint8)
    ox1, oy1 = x1 - x, y1 - y
    mask[oy1:oy1 + h1, ox1:ox1 + w1] |= b1["mask"]
    ox2, oy2 = x2 - x, y2 - y
    mask[oy2:oy2 + h2, ox2:ox2 + w2] |= b2["mask"]

    return {"bbox": [x, y, new_w, new_h], "mask": mask}


def _merge_close_fragments(boxes, median_h):
    """
    ממזג רכיבים קרובים (Union-Find על זוגות מועמדים בלבד - לא כל
    הזוגות האפשריים). ממוינים לפי x כדי לנצל את זה שמיזוג קורה רק בין
    רכיבים סמוכים מרחבית: ברגע שהרווח האופקי מהרכיב הנוכחי חורג מהסף,
    כל שאר הרכיבים (ממוינים אחריו) רחוקים מדי גם הם, ואפשר לעצור.
    בלי זה, עמוד אמיתי עם אלפי רכיבי-אבק/אותיות (רזולוציה גבוהה) הופך
    את הגרסה התמימה (בדיקת כל זוג, מחדש אחרי כל מיזוג) לאיטית מדי.
    """
    n = len(boxes)
    if n <= 1:
        return boxes

    order = sorted(range(n), key=lambda i: boxes[i]["bbox"][0])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    max_gap = FRAGMENT_MERGE_GAP_RATIO * median_h
    for idx_a in range(n):
        a = order[idx_a]
        ax, _, aw, _ = boxes[a]["bbox"]
        for idx_b in range(idx_a + 1, n):
            b = order[idx_b]
            bx = boxes[b]["bbox"][0]
            if bx - ax - aw > max_gap:
                break  # ממוין לפי x - כל השאר רחוקים מדי, אין טעם להמשיך
            if _should_merge_fragments(boxes[a], boxes[b], median_h):
                union(a, b)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged = []
    for group in groups.values():
        result_box = boxes[group[0]]
        for k in group[1:]:
            result_box = _merge_box_pair(result_box, boxes[k])
        merged.append(result_box)

    return merged


def _split_touching_shapes(mask):
    """
    מנסה לפצל מסכה של רכיב רחב-מהרגיל (כנראה כמה אותיות נוגעות)
    לתת-צורות נפרדות, בעזרת watershed על טרנספורם-מרחק: פסגות המרחק
    (מרכזי אותיות משוערים) משמשות כסימונים (markers), וה-watershed
    "צומח" מהם עד לגבול הדק (ה"צוואר") בין אותיות סמוכות שנוגעות.

    זו טכניקה קלאסית (בלי למידת מכונה) שעובדת טוב על צורות "עגלגלות"
    שנוגעות בנקודה דקה - אבל לא מובטחת לעבוד על כל צורת אות בכתב יד;
    אם לא נמצאו לפחות 2 מרכזים נפרדים, מוחזרת התיבה המקורית בלי פיצול.

    מחזיר רשימת bounding boxes יחסיים למסכה שהתקבלה (x, y, w, h).
    """
    h, w = mask.shape
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return [(0, 0, w, h)]

    _, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    num_markers, markers = cv2.connectedComponents(sure_fg)

    if num_markers <= 2:  # 0=רקע לפני התאמה, כלומר מרכז בודד אחד או פחות - אין מה לפצל
        return [(0, 0, w, h)]

    markers = markers + 1  # רקע וודאי = 1, כל שאר הסימונים >= 2
    unknown = cv2.subtract(mask, sure_fg)
    markers[unknown == 255] = 0

    color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.watershed(color, markers)

    sub_boxes = []
    for label in range(2, num_markers + 1):
        ys, xs = np.where(markers == label)
        if xs.size == 0:
            continue
        sub_boxes.append((int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))

    return sub_boxes if len(sub_boxes) >= 2 else [(0, 0, w, h)]


VALLEY_DEPTH_RATIO = 0.8  # עמודה עם צפיפות דיו מתחת לזה * השיא בעמודות = "שקע" אפשרי
VALLEY_WINDOW = 3  # חצי-חלון (בפיקסלים) לבדיקת מינימום מקומי סביב השקע


def _find_profile_valleys(col_profile, min_gap_px):
    """
    מוצא שקעים (מינימום מקומי) בפרופיל צפיפות הדיו לפי עמודה - סימן
    למקום שבו שתי אותיות נוגעות בנקודה דקה יחסית, גם בלי "צוואר"
    גיאומטרי נקי מספיק בשביל watershed. min_gap_px מונע פיצול לשבבים
    זעירים סמוכים מדי זה לזה (ממזג שקעים קרובים, שומר את העמוק ביותר).
    """
    n = len(col_profile)
    if n < 3:
        return []

    max_val = col_profile.max()
    if max_val == 0:
        return []
    threshold = max_val * VALLEY_DEPTH_RATIO

    raw_valleys = []
    for i in range(1, n - 1):
        if col_profile[i] >= threshold:
            continue
        lo, hi = max(0, i - VALLEY_WINDOW), min(n, i + VALLEY_WINDOW + 1)
        if col_profile[i] == col_profile[lo:hi].min():
            raw_valleys.append(i)

    clusters = []
    for v in raw_valleys:
        if clusters and v - clusters[-1][-1] <= min_gap_px:
            clusters[-1].append(v)
        else:
            clusters.append([v])

    result = []
    for cluster in clusters:
        # כשהשקע הוא "מישור" שטוח (כמה עמודות עם אותה צפיפות מינימלית -
        # למשל גשר עבה יחסית בין אותיות), בוחרים את *האמצע* של המישור
        # כנקודת החיתוך - לא את המופע הראשון (שהיה מטה את הפיצול לצד
        # אחד ונותן לאות אחת חלק מהגשר ולשנייה כלום).
        min_val = min(col_profile[i] for i in cluster)
        tied = [i for i in cluster if col_profile[i] == min_val]
        result.append(tied[len(tied) // 2])
    return result


def _tight_crop_slice(x, y, sx, mask_slice):
    """
    חותך פלח-עמודות (משאר פונקציות הפיצול) לתיבת-התיחום ה*אמיתית* של
    הדיו בתוכו, במקום להשאיר את גובה ה-y/h של הרכיב המקורי כמו שהוא.
    בלי זה, אם החלק שהתמזג היה מזוהם למעלה/למטה (למשל רצועת רעש בשולי
    הדף שהצטרפה דרך שרשור-מיזוג), כל פלח שנחתך ממנו יורש את אותו ריפוד
    ריק - נראה "עקום"/לא-צמוד לאות עצמה, גם אם הפיצול האופקי עצמו נכון.
    מחזיר None אם הפלח ריק לגמרי (בלי דיו).
    """
    ys, xs = np.where(mask_slice > 0)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return {
        "bbox": [x + sx + x0, y + y0, x1 - x0, y1 - y0],
        "mask": mask_slice[y0:y1, x0:x1],
    }


def _valley_split_wide_box(b, reference_w):
    """
    מנסה למצוא שקעים אמיתיים בצפיפות הדיו (עמודות עם פחות דיו - כנראה
    נקודת מגע בין אותיות, גם בלי "צוואר" נקי מספיק בשביל watershed)
    ולפצל שם. מחזיר None אם לא נמצא שקע משמעותי - כלומר אין שום עדות
    פנימית שזו יותר מאות אחת (ייתכן שזו סתם אות רחבה מטבעה כמו ם/ע/ת).
    """
    x, y, w, h = b["bbox"]
    mask = b["mask"]

    col_profile = np.count_nonzero(mask, axis=0)
    min_gap_px = max(2, int(reference_w * 0.4))
    valleys = [v for v in _find_profile_valleys(col_profile, min_gap_px) if min_gap_px <= v <= w - min_gap_px]
    if not valleys:
        return None

    cut_points = [0] + sorted(valleys) + [w]
    result = []
    for i in range(len(cut_points) - 1):
        sx, ex = cut_points[i], cut_points[i + 1]
        sw = ex - sx
        if sw <= 0:
            continue
        cropped = _tight_crop_slice(x, y, sx, mask[:, sx:ex])
        if cropped is None:
            continue
        cropped["force_split"] = True
        result.append(cropped)

    return result if len(result) >= 2 else None


def _equal_width_split_wide_box(b, reference_w):
    """
    חלוקה גסה למספר פלחים שווים לפי reference_w - בלי שום עדות פנימית
    (לא watershed, לא שקע צפיפות). נקרא רק כשהרוחב קיצוני מספיק
    (UNEXPLAINED_WIDTH_RATIO) שהניחוש "זו כמה אותיות" עדיף מלהשאיר
    גוש ענק, למרות שאין שום רמז איפה בדיוק הגבול.

    מסומן force_split (כמו _valley_split_wide_box - לצורך תאימות עם
    extract_candidates, שם זה רק אינדיקציה למשתמש "תבדוק את זה" בזרימת
    תיוג ידני) *וגם* blind_guess=True - הדגל הזה מבדיל בין "יש עדות
    פיזית אמיתית לפיצול" (שקע בצפיפות הדיו) לבין "אין שום עדות, רק
    ניחוש עיוור לפי רוחב" - ראה השימוש ב-analyze_page, ששם ההבדל הזה
    כן משנה: ניחוש עיוור *לא* אמור להיספר כחשד לבעיה הלכתית (אין לו
    שום בסיס בפיקסלים בפועל), רק כתרומה למספר הצורות/לסטטיסטיקת איכות.
    """
    x, y, w, h = b["bbox"]
    mask = b["mask"]
    n = max(2, round(w / reference_w))
    slice_w = w / n

    result = []
    for i in range(n):
        sx = int(round(i * slice_w))
        ex = int(round((i + 1) * slice_w)) if i < n - 1 else w
        sw = ex - sx
        if sw <= 0:
            continue
        cropped = _tight_crop_slice(x, y, sx, mask[:, sx:ex])
        if cropped is None:
            continue
        cropped["force_split"] = True
        cropped["blind_guess"] = True
        result.append(cropped)

    return result if len(result) >= 2 else [b]


def _attempt_split_wide_boxes(boxes, page_median_h):
    """
    בודק כל רכיב שהיחס רוחב/גובה שלו חריג (מעל WIDE_COMPONENT_RATIO)
    לפי סדר עדיפות יורד באמינות:
    1. watershed - "צוואר" דק וברור בין שתי אותיות (auto_split).
    2. שקע בצפיפות הדיו - עדות פנימית חלשה יותר אבל עדיין אמיתית,
       מבוססת פיקסלים (force_split).
    3. אם אין שום עדות פנימית (לא צוואר, לא שקע) - זו כנראה סתם אות
       רחבה מטבעה (כמו ם/ע/ת), *לא* נגיעה. לא מפצלים ולא מסמנים בחשד -
       אלא אם היחס רוחב/גובה קיצוני במיוחד (UNEXPLAINED_ASPECT_RATIO),
       ואז עדיין מנחשים בחלוקה שווה גסה כי גוש ענק בלי שום פיצול גרוע
       יותר.

    "חריג" נמדד יחסית ל*גובה הרכיב עצמו*, לא לרוחב חציוני בעמוד. הסיבה
    הכפולה: (א) אותיות עבריות שונות מאוד ברוחב הטבעי, אז השוואה לרוחב
    אותיות אחרות בעמוד יוצרת false positives על אותיות רחבות-אך-כשרות
    כמו ם/ע/ת; (ב) אם כל העמוד (או שורה שלמה) התמזג לרכיב ענק אחד, אין
    שום רכיב "רגיל" אחר בעמוד להשוואה. אותיות עבריות (גם הרחבות שבהן)
    נשארות קרובות למרובע (רוחב ≈ גובה) - שני מרובעים צמודים כבר לא, אז
    יחס רוחב/גובה עצמי הוא סימן אמין יותר, בלי תלות בתוכן שאר העמוד.

    אבל: הבדיקה הזו תקפה רק כשגובה הרכיב עצמו קרוב לגובה אות מלאה
    בעמוד (page_median_h). רכיב נמוך משמעותית (שבר של אות שלא התמזג
    לגמרי - למשל חצי אות שנחתכה בגלל רעש בסף) יכול "במקרה" להיראות
    רחב-יחסית-לגובה-שלו-עצמו, למרות שאין שום נגיעה בין אותיות - הגובה
    שלו עצמו פשוט לא מייצג אות שלמה, אז ההשוואה חסרת משמעות. במקרה
    כזה מדלגים על כל הבדיקה ומשאירים את הרכיב כמות שהוא.
    """
    result = []
    for b in boxes:
        x, y, w, h = b["bbox"]

        # גובה-ייחוס לאות *בודדת* - גם לשער ("האם בכלל לבדוק") וגם
        # לפיצול עצמו. h העצמי אמין ברוב המקרים (מיזוג אופקי רגיל בין
        # 2-3 אותיות כמעט לא משנה את הגובה, כך ש-h≈page_median_h ממילא -
        # אין כאן שינוי התנהגות בפועל), אבל במקרי-קיצון (מיזוג *אנכי*
        # דרך קמט/כתם בחומר, לא רק בין אותיות סמוכות) h עצמו יכול להיות
        # פי כמה מגובה אות אמיתית - ואז שימוש בו כ"יחידת מידה" הורס את
        # הבדיקה כולה: על עמוד אמיתי שנבדק, רכיב ברוחב/גובה 950x621
        # (621 היה בעצם גובה כל הדף, לא אות) *לא נבדק בכלל* כמועמד-רחב
        # (950 לא היה "רחב" ביחס ל-621), ואפילו כשכן נבדק - השתמש
        # ב-h=621 כייחוס הפך פיצול-שקעים שהצליח ל-23 חלקים (עם
        # page_median_h=32) לכישלון מוחלט (0 חלקים). page_median_h הוא
        # האומדן האמין ביותר שיש לנו לגודל אות בודדת אמיתית בעמוד הזה -
        # עדיף עליו כמעט תמיד, גם בשער וגם בפיצול עצמו. זה *לא* סותר את
        # ההיגיון ב-docstring למעלה (לא משווים רוחב-אות-זו לרוחב אותיות
        # אחרות - זו עדיין השוואה עצמית, רק עם ייחוס-גובה אמין יותר).
        letter_h_ref = page_median_h if page_median_h > 0 else h

        looks_like_full_letter = page_median_h <= 0 or h >= page_median_h * MIN_HEIGHT_FOR_WIDE_CHECK
        if h <= 0 or not looks_like_full_letter or w <= letter_h_ref * WIDE_COMPONENT_RATIO:
            result.append(b)
            continue

        sub_boxes = _split_touching_shapes(b["mask"])
        # watershed לפעמים "מוצא" יותר מ-2 מרכזים בטעות (רעש בתוך המסכה,
        # קצה דק שנשבר) ומחזיר פלחים זעירים שלא מגיעים בקרבת מקום לגובה
        # אות אמיתית - זו לא עדות לפיצול תקין, אלא כשל של watershed עצמו.
        # דוחים את הפיצול כולו ועוברים לשיטה הבאה (שקע צפיפות) במקום
        # לקבל שברי-רעש כאילו הם אותיות.
        sub_boxes = [sb for sb in sub_boxes if sb[3] >= letter_h_ref * MIN_SPLIT_PIECE_HEIGHT_RATIO]
        if len(sub_boxes) >= 2:
            for sx, sy, sw, sh in sub_boxes:
                result.append({
                    "bbox": [x + sx, y + sy, sw, sh],
                    "mask": b["mask"][sy:sy + sh, sx:sx + sw],
                    "auto_split": True,
                })
            continue

        valley_result = _valley_split_wide_box(b, letter_h_ref)
        if valley_result is not None:
            result.extend(valley_result)
            continue

        if w > letter_h_ref * UNEXPLAINED_ASPECT_RATIO:
            forced = _equal_width_split_wide_box(b, letter_h_ref)
            if len(forced) == 1:  # גם החלוקה הגסה נכשלה (קצה קצוות נדיר)
                forced[0]["suspected_merge"] = True
            result.extend(forced)
        else:
            # אין עדות פנימית וגם לא קיצוני מספיק - כנראה אות רחבה
            # מטבעה, לא נגיעה. משאירים שלם ובלי סימון חשד.
            result.append(b)

    return result


def _estimate_stroke_width(component_mask):
    # ריפוד באפס הכרחי: אם הרכיב ממלא את כל תיבת התיחום שלו (למשל מלבן
    # מלא), אין שום פיקסל רקע בתוך החיתוך הצמוד - ובלי גבול אפס,
    # distanceTransform מחזיר FLT_MAX לכל פיקסל במקום מרחק אמיתי.
    padded = np.pad(component_mask, pad_width=1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    nonzero = dist[dist > 0]
    if nonzero.size == 0:
        return 0.0
    return float(np.mean(nonzero)) * 2


def _group_into_lines(boxes, median_h):
    boxes_by_y = sorted(boxes, key=lambda b: b["bbox"][1])
    lines = []
    for b in boxes_by_y:
        _, y, _, h = b["bbox"]
        center_y = y + h / 2
        for line in lines:
            if abs(center_y - line["center_y"]) < median_h * LINE_GROUPING_FACTOR:
                line["boxes"].append(b)
                n = len(line["boxes"])
                line["center_y"] = (line["center_y"] * (n - 1) + center_y) / n
                break
        else:
            lines.append({"center_y": center_y, "boxes": [b]})
    lines.sort(key=lambda line: line["center_y"])
    return lines


def _robust_height_reference(heights):
    """
    אומדן חציון גובה עמיד לרעש: אם רעש עדין (למשל טקסטורת רקע פיזי,
    אבק סריקה) נפוץ בהרבה יותר ממספר האותיות האמיתיות בעמוד, החציון
    הרגיל משתבש - הוא משקף את אשכול הרעש (קטן ומרובה), לא את האותיות
    (גדולות ומעטות יותר). Otsu על *התפלגות הגבהים עצמה* (לא על פיקסלים
    בתמונה) מפריד אוטומטית בין שני האשכולות, ומחשבים חציון רק מתוך
    האשכול הגדול.
    """
    heights = np.asarray(heights, dtype=np.float64)
    if len(heights) < 4 or heights.max() == heights.min():
        return float(np.median(heights)) if len(heights) else 0.0

    scaled = ((heights - heights.min()) / (heights.max() - heights.min()) * 255).astype(np.uint8)
    split_scaled, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    above = heights[scaled > split_scaled]
    if len(above) >= 3:
        return float(np.median(above))
    return float(np.median(heights))


MERGED_GROUP_MAX_HEIGHT_RATIO = 1.6  # קבוצת-מיזוג עם גובה מעל זה * הגובה החציוני האמין כנראה
                                       # לא אות בודדת (גם אות מוגדלת מסורתית לא מגיעה כ"כ רחוק) -
                                       # כנראה שרשרת של סימנים קטנים (למשל תגים) שגישרה בטעות בין
                                       # שתי שורות טקסט נפרדות, כי כל קפיצה בשרשרת הייתה קטנה בפני
                                       # עצמה גם אם המרחק הכולל שהצטבר גדול מדי לאות אחת.
VALLEY_BLANK_RATIO = 0.05  # שורה עם צפיפות דיו מתחת לזה * השיא נחשבת "כמעט ריקה לגמרי" - שקע
                            # רדוד (כמו הצוואר הטבעי בתוך אות בודדת) לא מספיק, רק פער אמיתי בין שורות


def _split_oversized_vertical_group(box, median_h, depth=0):
    """
    בודק אם רכיב (בדרך כלל תוצאת מיזוג שברים) גבוה מדי בהשוואה לגובה
    אות אמין בעמוד - אם כן, מחפש את השקע האנכי (רצף שורות-פיקסלים
    כמעט-ריקות) הכי משמעותי בתוך המסכה שלו ומפצל שם לשני רכיבים
    נפרדים, רקורסיבית עד שאף חלק לא חורג יותר (או שאין שקע מתאים
    ומוותרים - עדיף רכיב גבוה מדי על פיצול שרירותי בלי שום עדות).
    """
    x, y, w, h = box["bbox"]
    if median_h <= 0 or h <= median_h * MERGED_GROUP_MAX_HEIGHT_RATIO or depth > 4:
        return [box]

    mask = box["mask"]
    row_profile = np.count_nonzero(mask, axis=1)
    max_val = row_profile.max()
    if max_val == 0:
        return [box]

    min_gap_px = max(2, int(median_h * 0.3))
    valleys = [v for v in _find_profile_valleys(row_profile, min_gap_px) if row_profile[v] <= max_val * VALLEY_BLANK_RATIO]
    if not valleys:
        return [box]

    cut = min(valleys, key=lambda v: abs(v - h / 2))
    results = []
    for sub_mask, oy in ((mask[:cut, :], 0), (mask[cut:, :], cut)):
        ys, xs = np.where(sub_mask > 0)
        if len(xs) == 0:
            continue
        sx0, sx1 = int(xs.min()), int(xs.max()) + 1
        sy0, sy1 = int(ys.min()), int(ys.max()) + 1
        sub_box = {
            "bbox": [x + sx0, y + oy + sy0, sx1 - sx0, sy1 - sy0],
            "mask": sub_mask[sy0:sy1, sx0:sx1],
        }
        results.extend(_split_oversized_vertical_group(sub_box, median_h, depth + 1))
    return results if results else [box]


def _decode_image(image_bytes):
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("לא ניתן לקרוא את קובץ התמונה - ודא שזה קובץ תמונה תקין")
    return image_bgr


INK_MARK_MAX_HOST_HEIGHT_RATIO = 3.0  # תיבה "מארחת" גבוהה מזה * גובה חציוני היא כנראה
                                       # מיזוג-יתר (כמה אותיות/מילה שלמה שנדבקו) ולא אות
                                       # בודדת - לא הגיוני לדווח עליה כ"חלל של אות אחת"


def _find_ink_marks_inside_letters(small_boxes, letter_boxes):
    """
    בין הרכיבים הקטנים שסוננו כ"רעש" (נמוכים מדי בהשוואה לגובה החציוני
    - ראה NOISE_HEIGHT_RATIO), מזהה את אלה שנופלים גיאומטרית *בתוך*
    התיבה התוחמת של אות אחרת (לדוגמה בתוך החלל הפנימי של מ"ם סופית
    או סמ"ך). בניגוד לרעש רגיל (אבק, מרקם קלף) שמפוזר על פני הדף בלי
    שום קשר למיקום האותיות, נקודה שנופלת בדיוק בתוך תיבת אות אחרת
    חשודה ככתם דיו שחודר לחלל האות - ממצא שיכול להיות משמעותי הלכתית
    (למשל "מוקף גויל"), לא ליקוי צילום טכני. המרחק משולי התיבה
    (INK_MARK_CONTAINMENT_MARGIN) מוודא שהנקודה באמת בפנים, לא רק
    נוגעת בקצה החיצוני של האות עצמה. תיבות "מארחות" ענקיות ביחס לגובה
    החציוני (INK_MARK_MAX_HOST_HEIGHT_RATIO) מדולגות - כנראה תוצר של
    מיזוג-יתר (כמה אותיות שנדבקו), לא אות בודדת אמיתית. מחזיר לכל היותר
    ממצא אחד לכל תיבה מארחת (גם אם כמה רכיבי-רעש נופלים באותה תיבה) -
    כדי לא להציג את אותו קטע-תמונה שוב ושוב בגלריה.

    זו עדיין רק אינדיקציה גיאומטרית לבדיקה חזותית - לא קביעה הלכתית.
    """
    if not letter_boxes:
        return []
    max_host_h = _robust_height_reference([b["bbox"][3] for b in letter_boxes]) * INK_MARK_MAX_HOST_HEIGHT_RATIO

    marks_by_host = {}
    for s in small_boxes:
        sx, sy, sw, sh = s["bbox"]
        scx, scy = sx + sw / 2.0, sy + sh / 2.0
        for host in letter_boxes:
            hx, hy, hw, hh = host["bbox"]
            if max_host_h and hh > max_host_h:
                continue
            margin_x = hw * INK_MARK_CONTAINMENT_MARGIN
            margin_y = hh * INK_MARK_CONTAINMENT_MARGIN
            if (hx + margin_x <= scx <= hx + hw - margin_x
                    and hy + margin_y <= scy <= hy + hh - margin_y):
                host_key = tuple(host["bbox"])
                if host_key not in marks_by_host:
                    marks_by_host[host_key] = {"bbox": list(s["bbox"]), "host_bbox": list(host["bbox"])}
                break
    return list(marks_by_host.values())


def _detect_letter_boxes(image_bgr):
    """
    צינור הזיהוי המשותף: בינריזציה -> רכיבים קשירים -> מיזוג שברים ->
    סינון רעש יחסי -> ניסיון פיצול רכיבים רחבים (אותיות נוגעות) עם
    watershed. מחזיר (boxes, median_h, median_w, ink_marks) או
    ([], 0, 0, []) אם לא נמצא כלום. ink_marks - ראה
    _find_ink_marks_inside_letters.
    """
    binary = _binarize(image_bgr)
    boxes = _raw_components(binary)
    if not boxes:
        return [], 0.0, 0.0, []

    # כתם דיו זעיר בתוך חלל אות (למשל בתוך מ"ם סופית/סמ"ך) חייב להיבדק
    # *כאן*, על הרכיבים הקשירים הגולמיים - לפני כל מיזוג. _merge_close_fragments
    # שלמטה בודק מרווח בין תיבות תוחמות (bbox), ותיבה זעירה שנמצאת בתוך
    # תחום התיבה של רכיב גדול ממנה תמיד "תיראה" כמרווח 0 ותתמזג פנימה -
    # כלומר תיעלם כרכיב נפרד עוד לפני שמגיעים לסינון-הרעש הרגיל. לכן
    # מזהים ומוציאים אותה החוצה מ-boxes כבר עכשיו, לפני שהיא נבלעת.
    rough_median_h_for_ink = _robust_height_reference([b["bbox"][3] for b in boxes])
    ink_mark_candidates = [b for b in boxes if b["bbox"][3] < rough_median_h_for_ink * NOISE_HEIGHT_RATIO]
    host_candidates = [b for b in boxes if b["bbox"][3] >= rough_median_h_for_ink * NOISE_HEIGHT_RATIO]
    ink_marks = _find_ink_marks_inside_letters(ink_mark_candidates, host_candidates)
    ink_mark_bboxes = {tuple(m["bbox"]) for m in ink_marks}
    boxes = [b for b in boxes if tuple(b["bbox"]) not in ink_mark_bboxes]
    if not boxes:
        return [], 0.0, 0.0, []

    # רצועות שטוחות-קיצוניות (רוחב גדול פי כמה מהגובה, וגם נמוכות מאוד
    # בעצמן) כנראה לא שברי-אות (תג, נקודה) אלא פס רעש/גבול פיזי (למשל
    # שולי הקלף, קו סריקה) - מוסרות *לפני* המיזוג, כי אם משאירים אותן
    # הן עלולות להידבק דרך שרשור-מיזוג לרכיב אמיתי ולמשוך אותו אל תוך
    # רקע ריק (כל קפיצה בשרשרת קטנה בפני עצמה, אבל התוצאה מזוהמת).
    rough_median_h = _robust_height_reference([b["bbox"][3] for b in boxes])
    boxes = [
        b for b in boxes
        if not (b["bbox"][2] > b["bbox"][3] * RAW_FLAT_NOISE_ASPECT_RATIO
                and b["bbox"][3] <= rough_median_h * RAW_FLAT_NOISE_HEIGHT_RATIO)
    ]
    if not boxes:
        return [], 0.0, 0.0, []

    rough_median_h = _robust_height_reference([b["bbox"][3] for b in boxes])
    boxes = _merge_close_fragments(boxes, rough_median_h)

    # לפני הסינון/הפיצול הבא: לפעמים המיזוג (מבוסס פערים קטנים, ראה
    # _merge_close_fragments) משרשר בטעות דרך כמה סימנים קטנים (תגים,
    # נקודות) עד שהוא גשר בין שתי שורות טקסט נפרדות - כל קפיצה בשרשרת
    # הייתה קטנה בפני עצמה, אבל המרחק הכולל גדול מדי לאות אחת. עכשיו
    # שיש הערכת גובה אמינה יותר (אחרי המיזוג הראשוני) אפשר לזהות ולתקן
    # קבוצות-מיזוג כאלה על סמך שקע אנכי אמיתי במסכה שלהן.
    median_h = _robust_height_reference([b["bbox"][3] for b in boxes])
    boxes = [sb for b in boxes for sb in _split_oversized_vertical_group(b, median_h)]

    median_h = _robust_height_reference([b["bbox"][3] for b in boxes])
    boxes = [b for b in boxes if b["bbox"][3] >= median_h * NOISE_HEIGHT_RATIO]
    if not boxes:
        return [], 0.0, 0.0, []

    boxes = _attempt_split_wide_boxes(boxes, median_h)

    # פיצול (בדיוק כמו מיזוג) יכול להשאיר שריד שאין בו בכלל תוכן-אות
    # אמיתי - למשל אם רכיב שפוצל היה מזוהם ברעש בקצה אחד (ראה
    # _tight_crop_slice), אותו פלח-רעש עצמו יכול להיחתך כרכיב נפרד
    # וקטן. אותו סינון-רעש יחסי שכבר רץ לפני הפיצול צריך לרוץ שוב אחריו.
    median_h = _robust_height_reference([b["bbox"][3] for b in boxes])
    boxes = [b for b in boxes if b["bbox"][3] >= median_h * NOISE_HEIGHT_RATIO]
    if not boxes:
        return [], 0.0, 0.0, []

    median_h = float(np.median([b["bbox"][3] for b in boxes]))
    median_w = float(np.median([b["bbox"][2] for b in boxes]))
    return boxes, median_h, median_w, ink_marks


def _consistency_score_generic(values):
    """
    ציון 0-1 לפי מקדם שונות *עמיד* (מבוסס median absolute deviation
    - MAD - במקום סטיית תקן רגילה). ב-analyze_page הערכים מגיעים
    מזיהוי גיאומטרי אוטומטי על עמוד שלם, שעלול (למרות כל המאמץ) להשאיר
    פה ושם רכיב חריג בודד (שארית מיזוג לא מושלמת) - סטיית תקן רגילה
    "נשברת" לגמרי מרכיב קיצוני אחד או שניים, בעוד MAD (מבוסס חציון,
    לא ממוצע) כמעט ולא מושפע מהם. 0.6745 הוא גורם ההמרה הסטנדרטי בין
    MAD ל-std עבור התפלגות נורמלית, כדי שהסקאלה תישאר דומה לזו הישנה.
    """
    if not values or len(values) < 2:
        return None
    arr = np.asarray(values, dtype=np.float64)
    m = float(np.median(arr))
    if m == 0:
        return None
    mad = float(np.median(np.abs(arr - m)))
    robust_std = mad / 0.6745
    cv_score = robust_std / m
    return max(0.0, min(1.0, 1.0 - (cv_score / 0.5)))


def _laplacian_sharpness(gray_region):
    if gray_region.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray_region, cv2.CV_64F).var())


def extract_candidates(image_bytes):
    """
    מחזיר רשימת מועמדים לאותיות, ממוינים לפי שורה ואז מימין לשמאל:
    [{"line": int, "index_in_line": int, "height": float, "width": float,
      "stroke_width": float, "baseline_y": float,
      "left_neighbor_gap": float | None, "suspected_merge": bool,
      "auto_split": bool, "force_split": bool, "crop_png": bytes,
      "mask": np.ndarray}, ...]
    כל המדידות המספריות מנורמלות ל-REFERENCE_HEIGHT. auto_split/
    force_split מסמנים מועמד שנוצר מפיצול של רכיב רחב (ראה למעלה).
    "mask" היא המסכה הבינארית הגולמית (0/255, לא JSON-serializable) -
    לשימוש פנימי (שרת בלבד), למשל letter_templates.suggest_letter.
    """
    image_bgr = _decode_image(image_bytes)
    boxes, median_h, median_w, _ink_marks = _detect_letter_boxes(image_bgr)
    if not boxes:
        return []

    scale = REFERENCE_HEIGHT / median_h if median_h else 1.0
    lines = _group_into_lines(boxes, median_h)

    candidates = []
    for line_idx, line in enumerate(lines, start=1):
        # עברית - ימין לשמאל: x גדול יותר נקרא קודם
        line_boxes = sorted(line["boxes"], key=lambda b: -b["bbox"][0])

        for pos, b in enumerate(line_boxes):
            x, y, w, h = b["bbox"]
            stroke = _estimate_stroke_width(b["mask"])

            gap = None
            if pos + 1 < len(line_boxes):
                next_x, _, next_w, _ = line_boxes[pos + 1]["bbox"]
                gap_px = x - (next_x + next_w)
                gap = round(max(gap_px, 0) * scale, 3)

            crop = image_bgr[y:y + h, x:x + w]
            ok, buf = cv2.imencode(".png", crop)
            crop_png = buf.tobytes() if ok else b""

            candidates.append({
                "line": line_idx,
                "index_in_line": pos,
                "height": round(h * scale, 3),
                "width": round(w * scale, 3),
                "stroke_width": round(stroke * scale, 3),
                "baseline_y": round((y + h) * scale, 3),
                "left_neighbor_gap": gap,
                "suspected_merge": b.get("suspected_merge", False),
                "auto_split": b.get("auto_split", False),
                "force_split": b.get("force_split", False),
                "crop_png": crop_png,
                "mask": b["mask"],
            })

    return candidates


UNCLEAR_SHARPNESS_RATIO = 0.4  # שורה עם חדות מתחת לזה * חדות חציונית בעמוד => לא ברור מספיק
MIN_SHAPES_PER_LINE_FOR_SHARPNESS = 4  # "שורה" עם פחות צורות מזה כנראה שארית רעש/פסים בחומר
                                        # עצמו, לא שורת טקסט אמיתית - מדלגים על בדיקת חדות עליה

ANNOTATION_COLOR_UNCLEAR = (0, 0, 220)     # אדום (BGR) - אזור לא ברור
ANNOTATION_COLOR_TOUCHING = (0, 140, 255)  # כתום (BGR) - חשד לאותיות נוגעות
# צבע *אחד* משותף לכל סיבות ה-quality_outliers (גובה/עובי-קו/שורה) -
# בעבר כל סיבה קיבלה צבע נפרד, אבל זה יצר יותר מדי קודים לזכור. שלושה
# צבעים בסך הכל (אדום/כתום/כחול) תואם את החלוקה הפשוטה כשרות/איכות/
# אמינות שכבר קיימת בעמוד - הפירוט המדויק (איזו סיבה בדיוק) מופיע רק
# בכיתוב מתחת לתמונה (הגלריה), לא כקוד-צבע נוסף.
ANNOTATION_COLOR_QUALITY = (200, 90, 0)  # כחול - כל חריגי האיכות
ANNOTATION_THICKNESS = 3
MAX_QUALITY_OUTLIERS_SHOWN = 6  # יותר מדי סימוני-איכות על אותה תמונה הופך לרעש - מציגים רק את
                                 # החריגים הכי משמעותיים (לפי מרחק ב-MAD מהחציון), לא את כולם

OUTLIER_MAD_THRESHOLD = 3.0  # סטיות MAD מעל זה מהחציון = חריג משמעותי, כנראה סוחב ציון למטה
SEVERE_OUTLIER_MAD_THRESHOLD = OUTLIER_MAD_THRESHOLD * 2  # פי 2 מהסף הבסיסי - "severe" לצורך הדגשה חזותית
                                                           # (מספר אדום) בממשק, לא רק "עבר את סף ההכללה"
QUALITY_BAD_THRESHOLD = 0.75  # תואם את GOOD_THRESHOLD ב-app.py - מתחת לזה מראים חריגים ספציפיים

SEGMENTATION_UNRELIABLE_FRACTION = 0.4  # מעל האחוז הזה של צורות-מפיצול-בכוח (לא
                                         # רכיבים "נקיים") - נבדק בפועל: 0% על תמונה
                                         # סינתטית נקייה מול 94% על צילום קלף אמיתי
                                         # בזווית אלכסונית עם ריווח צפוף - האמינות
                                         # הכללית של הממצאים הגיאומטריים בעמוד הזה
                                         # (לא רק החדות) מוטלת בספק


def _find_deviation_outliers(values):
    """
    מוצא אינדקסים של ערכים שחורגים מהחציון ביותר מ-OUTLIER_MAD_THRESHOLD
    יחידות MAD (median absolute deviation - מדד עמיד, לא סטיית תקן) -
    אלה כנראה הרכיבים הספציפיים שסוחבים ציון עקביות נמוך.
    """
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2:
        return []
    median_val = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median_val)))
    if mad == 0:
        return []
    return [i for i, v in enumerate(arr) if abs(v - median_val) / mad > OUTLIER_MAD_THRESHOLD]


ANNOTATION_HALO_COLOR = (0, 0, 0)  # שחור - מסגרת-הילה מאחורי כל קו/מלבן צבעוני
ANNOTATION_HALO_EXTRA = 2  # פיקסלים נוספים לעובי ההילה, כדי שהצבע הפנימי עדיין ייראה ברור
ANNOTATION_ALPHA = 0.6  # שקיפות הסימונים (1.0=אטום לגמרי) - כדי שהכתב עצמו יישאר קריא מתחת לסימון


def _draw_rect_halo(image, x, y, w, h, color):
    # הילה שחורה עבה יותר קודם, ואז הצבע האמיתי דק יותר מעליה - כך שהקו
    # נשאר ברור וניתן להבחין בו גם על רקע בהיר (קלף/עץ) וגם על רקע כהה
    # (דיו) בלי תלות בכמה הצבע הצבעוני עצמו מתנגד לרקע באותו מקום.
    cv2.rectangle(image, (x, y), (x + w, y + h), ANNOTATION_HALO_COLOR, ANNOTATION_THICKNESS + ANNOTATION_HALO_EXTRA)
    cv2.rectangle(image, (x, y), (x + w, y + h), color, ANNOTATION_THICKNESS)


def _draw_line_halo(image, pt1, pt2, color, thickness):
    cv2.line(image, pt1, pt2, ANNOTATION_HALO_COLOR, thickness + ANNOTATION_HALO_EXTRA)
    cv2.line(image, pt1, pt2, color, thickness)


NUMBER_FONT = cv2.FONT_HERSHEY_SIMPLEX
NUMBER_COLOR = (255, 255, 255)  # לבן - קריא על כל צבע רקע (אדום/כתום/כחול) בלי תלות בגוון
NUMBER_LINE_REF_SIZE = 30  # לחריג "שורה" (קו, לא מלבן) אין גובה-רכיב טבעי לייחס אליו - קבוע סביר


def _draw_number(image, x, y, number, ref_size):
    """
    מספר קטן וברור ליד כל סימון (ולא אות עברית בגופן STAM - התברר
    שברזולוציות קטנות זה יוצא כתם בלתי קריא). המספר תואם למספר שליד
    אותו ממצא בגלריה שמתחת לתמונה, כדי לחבר במדויק בין המיקום על
    התמונה לבין ההסבר בטקסט - בלי להסתמך רק על צבע.
    """
    text = str(number)
    scale = max(0.35, min(0.7, ref_size / 45))
    thickness = max(1, round(scale * 2))
    img_h, img_w = image.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, NUMBER_FONT, scale, thickness)
    tx = max(0, min(x, img_w - tw - 2))
    ty = max(th + 2, min(y - 4, img_h - 2))
    cv2.putText(image, text, (tx, ty), NUMBER_FONT, scale, ANNOTATION_HALO_COLOR, thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, (tx, ty), NUMBER_FONT, scale, NUMBER_COLOR, thickness, cv2.LINE_AA)


def _draw_annotated_image(image_bgr, unclear_regions, possible_touching, quality_outliers):
    """
    מצייר מלבנים על *עותק* של התמונה המקורית במיקום המדויק של כל
    ממצא - כדי שהמשתמש יראה בדיוק איפה הבעיה בתוך הדף עצמו, לא רק
    קטע חתוך מבודד. שלושה צבעים בסך הכל, תואמים את החלוקה כשרות/
    איכות/אמינות: אדום = אזור לא ברור, כתום = חשד לאותיות נוגעות
    (כשרות), כחול = כל חריגי האיכות (גובה/עובי-קו/שורה - הפירוט
    המדויק בכיתוב שבגלריה, לא בצבע נוסף). מוצגים רק עד
    MAX_QUALITY_OUTLIERS_SHOWN חריגי-איכות (הכי משמעותיים) כדי שלא
    יהיו יותר מדי סימונים על אותה תמונה. חריג "שורה" מסומן בקו תחתון
    קצר (לא לרוחב כל השורה) בתחילתה בלבד, כי הוא מתייחס לשורה שלמה
    ולא לרכיב בודד - מלבן/קו לכל רוחב השורה היה מכסה כל אות בה
    ומטשטש את שאר הסימונים. לכל קו/מלבן יש הילה שחורה מסביב
    (_draw_rect_halo/_draw_line_halo) כדי שהצבע יבלוט גם על רקע קלף
    בהיר וגם על רקע דיו כהה, בלי תלות בתאורת הצילום. כל הסימונים
    מצוירים על *עותק נפרד* (overlay) ואז ממוזגים בשקיפות
    (ANNOTATION_ALPHA) על התמונה המקורית - כך שהכתב עצמו נשאר קריא
    גם מתחת לסימון, במקום שהסימון יסתיר אותו לגמרי. ליד כל סימון
    מספר קטן (1, 2, 3...) - אותו מספר בדיוק שמופיע ליד הקטע החתוך
    המתאים בגלריה שמתחת לתמונה (כל קטגוריה ממוספרת בנפרד, לפי סדר
    הרשימה) - כדי לחבר במדויק בין המיקום על התמונה להסבר הטקסטואלי
    הספציפי, בלי לצייר טקסט הסבר ארוך על התמונה עצמה.
    """
    annotated = image_bgr.copy()
    overlay = annotated.copy()
    for q in quality_outliers:
        x, y, w, h = q["bbox"]
        color = ANNOTATION_COLOR_QUALITY
        if q["reason"] == "line":
            # קו תחתון קצר בתחילת השורה בלבד - לא לרוחב כל השורה, כדי
            # שלא ייראה כמו פס ענק שחוצה את כל הטקסט בלי הסבר ברור.
            underline_y = y + h - 1
            mark_w = min(w, h * 4)
            _draw_line_halo(overlay, (x, underline_y), (x + mark_w, underline_y), color, ANNOTATION_THICKNESS + 2)
        else:
            _draw_rect_halo(overlay, x, y, w, h, color)
    for r in unclear_regions:
        x, y, w, h = r["bbox"]
        _draw_rect_halo(overlay, x, y, w, h, ANNOTATION_COLOR_UNCLEAR)
    for t in possible_touching:
        x, y, w, h = t["bbox"]
        _draw_rect_halo(overlay, x, y, w, h, ANNOTATION_COLOR_TOUCHING)

    cv2.addWeighted(overlay, ANNOTATION_ALPHA, annotated, 1 - ANNOTATION_ALPHA, 0, annotated)

    # המספרים עצמם נשארים אטומים לגמרי (לא בשקיפות) - צריך שיהיו קריאים
    # בבירור, בניגוד למלבנים/לקווים שהשקיפות שלהם נועדה במפורש לתת
    # לכתב "להציץ" מתחתיהם.
    for i, q in enumerate(quality_outliers, start=1):
        x, y, w, h = q["bbox"]
        if q["reason"] == "line":
            _draw_number(annotated, x, y + h - 1, i, NUMBER_LINE_REF_SIZE)
        else:
            _draw_number(annotated, x, y, i, h)
    for i, r in enumerate(unclear_regions, start=1):
        x, y, w, h = r["bbox"]
        _draw_number(annotated, x, y, i, h)
    for i, t in enumerate(possible_touching, start=1):
        x, y, w, h = t["bbox"]
        _draw_number(annotated, x, y, i, h)

    ok, buf = cv2.imencode(".png", annotated)
    return buf.tobytes() if ok else b""


def analyze_page(image_bytes):
    """
    ניתוח כללי של עמוד שלם - *בלי* לזהות/לתייג אף אות בנפרד. במקום
    ציון עקביות פר-סוג-אות (כמו progress_analysis), זה מחשב עקביות
    גובה/עובי-קו/יישור-שורות על *כל* הצורות שזוהו יחד, ומצביע על שני
    סוגי מקומות לבדיקה חזותית:
    - "possible_touching": צורות רחבות מהרגיל - כנראה שתי אותיות
      נוגעות שמוזגו לרכיב אחד.
    - "unclear_regions": שורות שצולמו/נסרקו בחדות נמוכה משמעותית
      משאר העמוד (Laplacian variance יחסי, לא סף מוחלט) - אזור
      שכדאי לצלם מחדש לפני הסתמכות על הניתוח.

    מחזיר:
    {
        "shape_count": int,
        "stroke_consistency": float | None,
        "height_consistency": float | None,
        "line_consistency": float | None,
        "overall_quality": float | None,
        "possible_touching": [{"bbox": (x,y,w,h), "crop_png": bytes, "reason": "force_split"|"unsplit"|"ink_blot"}, ...],
        "unclear_regions": [{"line": int, "bbox": (x,y,w,h), "crop_png": bytes, "sharpness_ratio": float}, ...],
        "quality_outliers": [{"bbox": (x,y,w,h), "crop_png": bytes, "reason": "height"|"stroke"|"line"}, ...],
        "lines": [{"line": int, "shape_count": int}, ...],
        "annotated_image_png": bytes,
    }
    "reason" ב-possible_touching: "force_split" - פוצל בניחוש גס (בלי
    צוואר ברור, ראה _attempt_split_wide_boxes); "unsplit" - נשאר רחב
    בלי שום פיצול (מקרה קצה נדיר); "ink_blot" - נמצא רכיב קטן (רעש
    לכאורה) בתוך חלל האות עצמה - חשד לכתם דיו שחודר לתוך האות (ראה
    _find_ink_marks_inside_letters), לא צורה רחבה. "sharpness_ratio" ב-unclear_regions:
    חדות השורה חלקי החדות החציונית בעמוד (1.0=ממוצע, קרוב ל-0=מטושטש
    מאוד יחסית לשאר העמוד). "quality_outliers": רכיבים/שורה ספציפיים
    שסוחבים את ציון האיכות (לא הכשרות!) למטה - "height"/"stroke" זה
    רכיב בודד חריג, "line" זו השורה הכי לא מיושרת בעמוד; מחושב רק
    כשהציון המתאים בפועל נמוך (ראה QUALITY_BAD_THRESHOLD).
    "annotated_image_png": התמונה המקורית המלאה עם מלבנים מסומנים
    במיקום המדויק של כל ממצא (אדום=לא ברור, כתום=חשד לאותיות נוגעות,
    כחול=חריג שסוחב ציון איכות) - כדי לראות בהקשר איפה הבעיה בדף עצמו.
    "segmentation_reliable": bool - False כשאחוז גבוה מדי מהצורות בעמוד
    הגיעו מניחוש-פיצול (לא זוהו כרכיב שלם מלכתחילה) - ראה
    SEGMENTATION_UNRELIABLE_FRACTION. זו אינדיקציה *נפרדת* מ-
    unclear_regions (שבודק חדות צילום): גם צילום חד לגמרי יכול להפיק
    הפרדה לא אמינה בין אותיות (למשל זווית צילום אלכסונית או ריווח צפוף
    מאוד בין אותיות) - False כאן אומר שגם קביעות הכשרות וגם ציוני
    האיכות בדוח הזה פחות אמינים מהרגיל, לא רק "יש מקום ספציפי לבדוק".
    """
    empty_report = {
        "shape_count": 0, "stroke_consistency": None, "height_consistency": None,
        "line_consistency": None, "overall_quality": None,
        "possible_touching": [], "unclear_regions": [], "quality_outliers": [], "lines": [],
        "annotated_image_png": b"", "segmentation_reliable": True,
    }

    image_bgr = _decode_image(image_bytes)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    boxes, median_h, median_w, ink_marks = _detect_letter_boxes(image_bgr)
    if not boxes:
        return empty_report

    heights = [b["bbox"][3] for b in boxes]
    widths = [b["bbox"][2] for b in boxes]
    strokes = [_estimate_stroke_width(b["mask"]) for b in boxes]

    # אינדיקציה עצמאית לאמינות ה*הפרדה* בין אותיות (לא לחדות הצילום -
    # זה כבר נמדד בנפרד ב-unclear_regions): אחוז הצורות הסופיות שהגיעו
    # מפיצול-בכוח (auto_split/force_split) מתוך כלל הצורות בעמוד. בעמוד
    # "נקי" (סריקה טובה, רווחים ברורים בין אותיות) כמעט כל אות מזוהה
    # כרכיב שלם מלכתחילה - אחוז נמוך. בצילום קשה (זווית אלכסונית, רווחים
    # צפופים) רוב האותיות מגיעות מניחוש-פיצול - נבדק בפועל: 0% בתמונת
    # בדיקה נקייה מול 94% בצילום קלף אמיתי בזווית. אחוז גבוה מסמן
    # שהממצאים הגיאומטריים (כשרות/איכות) פחות אמינים מהרגיל, גם אם
    # הצילום עצמו חד (unclear_regions לא בהכרח יתפוס את זה).
    split_derived = sum(1 for b in boxes if b.get("auto_split") or b.get("force_split"))
    split_derived_fraction = split_derived / len(boxes) if boxes else 0.0
    segmentation_reliable = split_derived_fraction <= SEGMENTATION_UNRELIABLE_FRACTION

    height_consistency = _consistency_score_generic(heights)
    stroke_consistency = _consistency_score_generic(strokes)

    lines = _group_into_lines(boxes, median_h)

    baseline_stds = []
    line_regions = []
    for line_idx, line in enumerate(lines, start=1):
        line_boxes = line["boxes"]
        baselines = [b["bbox"][1] + b["bbox"][3] for b in line_boxes]
        baseline_std = float(np.std(baselines)) if len(baselines) > 1 else None
        if baseline_std is not None:
            baseline_stds.append(baseline_std)

        xs = [b["bbox"][0] for b in line_boxes]
        rights = [b["bbox"][0] + b["bbox"][2] for b in line_boxes]
        tops = [b["bbox"][1] for b in line_boxes]
        bottoms = [b["bbox"][1] + b["bbox"][3] for b in line_boxes]
        x0, y0 = min(xs), min(tops)
        x1, y1 = max(rights), max(bottoms)
        sharpness = _laplacian_sharpness(gray[y0:y1, x0:x1])
        line_regions.append({
            "line": line_idx, "sharpness": sharpness, "bbox": (x0, y0, x1 - x0, y1 - y0),
            "shape_count": len(line_boxes), "baseline_std": baseline_std,
        })

    if baseline_stds:
        avg_std = float(np.mean(baseline_stds))
        line_consistency = max(0.0, min(1.0, 1.0 - (avg_std / (median_h * 0.5))))
    else:
        line_consistency = None

    def _crop_png(x, y, w, h, pad=0, mark_color=None):
        # ריפוד סביב הרכיב (עד גבולות התמונה) מוסיף הקשר - שורה/שכנים -
        # במקום גוש שחור חתוך-קפדני שנראה כמו כתם מופשט חסר משמעות כשהוא
        # מוגדל בגלריה. mark_color, אם ניתן, מסמן מלבן דק סביב הרכיב
        # המקורי בתוך הריפוד, כדי שיהיה ברור בדיוק על מה מצביעים.
        img_h, img_w = image_bgr.shape[:2]
        px0, py0 = max(0, x - pad), max(0, y - pad)
        px1, py1 = min(img_w, x + w + pad), min(img_h, y + h + pad)
        crop = image_bgr[py0:py1, px0:px1].copy()
        if mark_color is not None:
            cv2.rectangle(crop, (x - px0, y - py0), (x - px0 + w, y - py0 + h), mark_color, 1)
        ok, buf = cv2.imencode(".png", crop)
        return buf.tobytes() if ok else b""

    # ריפוד ליצירת הקשר בקטעים החתוכים בגלריה - יחסי לגובה אות טיפוסי
    # בעמוד, עם מינימום סביר כדי שגם רכיבים זעירים יקבלו מספיק סביבה.
    CROP_CONTEXT_PAD = max(15, round(median_h * 0.6))

    # force_split הוא ניחוש גס (בלי "צוואר" ברור) - שווה סימון לבדיקה
    # חזותית גם אחרי שפוצל, בניגוד ל-auto_split (watershed) שמבוסס על
    # גבול אמיתי שנמצא ולכן אמין יותר. blind_guess (תת-מקרה של
    # force_split - ראה _equal_width_split_wide_box) הוא חלש עוד יותר:
    # לא נמצא אפילו שקע בצפיפות הדיו, רק ניחוש עיוור לפי רוחב כי הרכיב
    # קיצוני מדי מלהשאיר שלם. בלי שום עדות פיזית בפועל, לא הגיוני
    # לספור את זה כ"חשד לבעיה הלכתית" - זה עלול ליצור התרעות שווא
    # שמבוססות על ניחוש טהור, לא על ממצא בפיקסלים. עדיין נספר בכמות
    # הצורות/סטטיסטיקת האיכות (boxes) - רק לא ברשימת הכשרות.
    # "severe" (מספר אדום בממשק, לא רק כתום רגיל) - הבחנה בין "יש עדות
    # ממשית לבעיה" לבין "פוצל בניחוש, יכול להיות אות רחבה תמימה":
    # force_split (שקע בצפיפות דיו) הוא במפורש ניחוש - לא אדום. unsplit
    # (לא הצליח להיפצל בכלל, לא watershed ולא שקע ולא אפילו ניחוש גס) -
    # הצורה החריגה ביותר, בלי שום פתרון - אדום. ink_blot מבוסס עדות
    # פיקסלית ספציפית (נקודה מבודדת בתוך חלל אות) - אדום.
    possible_touching = []
    for b in boxes:
        if b.get("force_split", False) and not b.get("blind_guess", False):
            possible_touching.append({
                "bbox": tuple(b["bbox"]),
                "crop_png": _crop_png(*b["bbox"], pad=CROP_CONTEXT_PAD, mark_color=ANNOTATION_COLOR_TOUCHING),
                "reason": "force_split",
                "severe": False,
            })
        elif b.get("suspected_merge", False):
            possible_touching.append({
                "bbox": tuple(b["bbox"]),
                "crop_png": _crop_png(*b["bbox"], pad=CROP_CONTEXT_PAD, mark_color=ANNOTATION_COLOR_TOUCHING),
                "reason": "unsplit",
                "severe": True,
            })

    # כתם דיו חשוד בתוך חלל אות (ראה _find_ink_marks_inside_letters) -
    # מסומן על תיבת האות המארחת עצמה (לא רק על הנקודה הזעירה) כדי שיהיה
    # ברור בגלריה איזו אות לבדוק, ומצטרף לאותה רשימת "כשרות" כמו חשד
    # לאותיות נוגעות - שני הדברים חשד גיאומטרי לבדיקה חזותית, לא קביעה
    # הלכתית.
    for mark in ink_marks:
        possible_touching.append({
            "bbox": tuple(mark["host_bbox"]),
            "crop_png": _crop_png(*mark["host_bbox"], pad=CROP_CONTEXT_PAD, mark_color=ANNOTATION_COLOR_TOUCHING),
            "reason": "ink_blot",
            "severe": True,
        })

    # "שורות" עם מעט מדי צורות כנראה שאריות רעש/פסי חומר, לא טקסט
    # אמיתי - משתתפות לא בחישוב החדות החציונית ולא בבדיקת "לא ברור"
    real_line_regions = [r for r in line_regions if r["shape_count"] >= MIN_SHAPES_PER_LINE_FOR_SHARPNESS]
    sharpness_values = [r["sharpness"] for r in real_line_regions if r["sharpness"] > 0]
    median_sharpness = float(np.median(sharpness_values)) if sharpness_values else 0.0
    unclear_regions = []
    if median_sharpness > 0:
        for r in real_line_regions:
            if r["sharpness"] < median_sharpness * UNCLEAR_SHARPNESS_RATIO:
                unclear_regions.append({
                    "line": r["line"],
                    "bbox": r["bbox"],
                    "crop_png": _crop_png(*r["bbox"]),
                    "sharpness_ratio": round(r["sharpness"] / median_sharpness, 2),
                })

    lines_summary = [{"line": line_regions_item["line"], "shape_count": len(lines[i]["boxes"])}
                      for i, line_regions_item in enumerate(line_regions)]

    scores = [s for s in (stroke_consistency, height_consistency, line_consistency) if s is not None]
    overall_quality = float(np.mean(scores)) if scores else None

    # אותם רכיבים/שורות שדוחפים את ציון האיכות למטה - מסומנים חזותית
    # (כחול) כדי להראות *איפה* כדאי להשתפר, לא רק מספר כללי. מסומן רק
    # כשהציון הרלוונטי בפועל נמוך (QUALITY_BAD_THRESHOLD) - אין טעם
    # להצביע על "חריגים" כשהעקביות הכללית טובה ממילא. כל חריג מקבל
    # "חומרה" (מרחק ב-MAD מהחציון) כדי שאפשר יהיה להציג רק את
    # MAX_QUALITY_OUTLIERS_SHOWN המשמעותיים ביותר - יותר מדי סימונים
    # על אותה תמונה הופך לרעש במקום לעזור.
    def _severity_map(values, indices):
        arr = np.asarray(values, dtype=np.float64)
        median_val = float(np.median(arr))
        mad = float(np.median(np.abs(arr - median_val))) or 1.0
        return {i: abs(arr[i] - median_val) / mad for i in indices}

    quality_outliers = []
    if height_consistency is not None and height_consistency < QUALITY_BAD_THRESHOLD:
        idxs = _find_deviation_outliers(heights)
        severity = _severity_map(heights, idxs)
        for i in idxs:
            b = boxes[i]
            quality_outliers.append({
                "bbox": tuple(b["bbox"]),
                "crop_png": _crop_png(*b["bbox"], pad=CROP_CONTEXT_PAD, mark_color=ANNOTATION_COLOR_QUALITY),
                "reason": "height",
                "_severity": severity[i],
            })
    if stroke_consistency is not None and stroke_consistency < QUALITY_BAD_THRESHOLD:
        idxs = _find_deviation_outliers(strokes)
        severity = _severity_map(strokes, idxs)
        for i in idxs:
            b = boxes[i]
            quality_outliers.append({
                "bbox": tuple(b["bbox"]),
                "crop_png": _crop_png(*b["bbox"], pad=CROP_CONTEXT_PAD, mark_color=ANNOTATION_COLOR_QUALITY),
                "reason": "stroke",
                "_severity": severity[i],
            })
    if line_consistency is not None and line_consistency < QUALITY_BAD_THRESHOLD and baseline_stds:
        worst_line = max(
            (r for r in line_regions if r["baseline_std"] is not None),
            key=lambda r: r["baseline_std"],
            default=None,
        )
        if worst_line is not None:
            quality_outliers.append({
                "bbox": worst_line["bbox"], "crop_png": _crop_png(*worst_line["bbox"]), "reason": "line",
                "_severity": float("inf"),  # שורה בעייתית נדירה (לכל היותר אחת) - תמיד שווה להראות
            })

    quality_outliers.sort(key=lambda q: q["_severity"], reverse=True)
    quality_outliers = quality_outliers[:MAX_QUALITY_OUTLIERS_SHOWN]
    # "severe" - חריגה קיצונית (SEVERE_OUTLIER_MAD_THRESHOLD יחידות MAD מהחציון,
    # פי 2 מסף ההכללה הבסיסי OUTLIER_MAD_THRESHOLD) - כדי לתת למשתמש רמז חזותי
    # (מספר אדום) על אילו ממצאים באמת בולטים, לא רק "עברו את הסף המינימלי".
    for q in quality_outliers:
        q["severe"] = q["_severity"] >= SEVERE_OUTLIER_MAD_THRESHOLD
        del q["_severity"]

    annotated_png = _draw_annotated_image(image_bgr, unclear_regions, possible_touching, quality_outliers)

    return {
        "shape_count": len(boxes),
        "stroke_consistency": round(stroke_consistency, 3) if stroke_consistency is not None else None,
        "height_consistency": round(height_consistency, 3) if height_consistency is not None else None,
        "line_consistency": round(line_consistency, 3) if line_consistency is not None else None,
        "overall_quality": round(overall_quality, 3) if overall_quality is not None else None,
        "possible_touching": possible_touching,
        "unclear_regions": unclear_regions,
        "quality_outliers": quality_outliers,
        "lines": lines_summary,
        "annotated_image_png": annotated_png,
        "segmentation_reliable": segmentation_reliable,
    }
