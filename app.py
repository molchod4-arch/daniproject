"""
אפליקציית ווב (Flask) למחשבון תמחור כתב סת"ם.

שלב MVP: הזנת מדידות אותיות ידנית בטבלה, הרצת progress_analysis +
pricing, והצגת תוצאה שקופה. תמונה אפשר לצרף רק כהתייחסות חזותית -
*אין* כאן ניתוח תמונה אוטומטי (אין עדיין מודול OCR/CV).
"""

import base64
import json
import os
import smtplib
from datetime import timedelta
from email.mime.text import MIMEText
from functools import wraps

from flask import Flask, redirect, render_template, request, session, url_for
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

import auth_store
import history_store
import payplus_client
from image_analysis import MAX_QUALITY_OUTLIERS_SHOWN, analyze_page, extract_candidates
from letter_templates import suggest_letter
from progress_analysis import build_progress_summary, generate_report
from pricing import (
    CRITICAL_FLAG_TYPES,
    DEFAULT_TIERS,
    calculate_valuation,
    calculate_valuation_from_quality,
    pick_tier,
)

app = Flask(__name__)
# חובה לדרוס דרך משתנה סביבה SECRET_KEY בכל פריסה אמיתית - זה חותם את
# ה-session ואת טוקני שחזור הסיסמה; ערך קבוע בקוד לא בטוח לייצור.
app.secret_key = os.environ.get("SECRET_KEY", "dev-insecure-change-me-in-production")
# בלי זה ה-session נגמר כשסוגרים את הדפדפן, ואז צריך להתחבר מחדש כל
# פעם - מטריד למשתמש יומיומי. עם session.permanent=True (בהרשמה/login)
# ה-session נשאר תקף 30 יום.
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)
history_store.init_db()
auth_store.init_db()

PASSWORD_RESET_MAX_AGE_SECONDS = 30 * 60


def _reset_serializer():
    return URLSafeTimedSerializer(app.secret_key, salt="password-reset")


def _send_reset_email(to_email, reset_url):
    smtp_host = os.environ.get("SMTP_HOST")
    if not smtp_host:
        # בלי הגדרת SMTP (למשל בפיתוח מקומי) - מדפיסים את הקישור ללוג
        # במקום לשלוח מייל, כדי שהזרימה עדיין ניתנת לבדיקה מקצה לקצה.
        print(f"[שחזור סיסמה - אין SMTP מוגדר] קישור עבור {to_email}: {reset_url}")
        return

    msg = MIMEText(f'לחצו על הקישור כדי לאפס את הסיסמה שלכם:\n\n{reset_url}\n\nהקישור בתוקף ל-30 דקות.')
    msg["Subject"] = 'איפוס סיסמה - מחשבון תמחור כתב סת"ם'
    mail_from = os.environ.get("MAIL_FROM", os.environ.get("SMTP_USER", ""))
    msg["From"] = mail_from
    msg["To"] = to_email

    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER")
    smtp_password = os.environ.get("SMTP_PASSWORD")
    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.starttls()
        if smtp_user and smtp_password:
            server.login(smtp_user, smtp_password)
        server.send_message(msg)


def _current_user():
    user_id = session.get("user_id")
    return auth_store.get_user_by_id(user_id) if user_id is not None else None


def _login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if _current_user() is None:
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def _inject_current_user():
    # זמין אוטומטית בכל התבניות בתור current_user - בלי לשנות כל
    # render_template בנפרד רק כדי להציג את המייל/קישור התנתקות ב-header.
    return {"current_user": _current_user()}


# חבילות קרדיטים למכירה - כל קרדיט = ניתוח אחד (/scan או /analyze).
# המחירים סוכמו בעסק - לא ניחוש טכני.
CREDIT_PACKAGES = [
    {"id": "pack_10", "label": "10 סריקות", "credits": 10, "price_ils": 150},
    {"id": "pack_50", "label": "50 סריקות", "credits": 50, "price_ils": 600},
    {"id": "pack_200", "label": "200 סריקות", "credits": 200, "price_ils": 2000},
]

NO_CREDITS_MESSAGE = 'אין לך קרדיטים זמינים לביצוע ניתוח - יש לרכוש קרדיטים בעמוד "קרדיטים" כדי להמשיך.'


def _credit_package(package_id):
    return next((p for p in CREDIT_PACKAGES if p["id"] == package_id), None)


GEOMETRY_FIELDS = ("leg_gap", "head_gap", "left_neighbor_gap")
INT_FIELDS = ("line", "index_in_line")
FLOAT_FIELDS = ("height", "width", "stroke_width", "baseline_y")

GOOD_THRESHOLD = 0.75  # תואם את סף דרגת "תקני" - מעליו נחשב "טוב" בתקציר הפשוט


def _plain_finding(label, score):
    """הופך ציון 0-1 לסטטוס פשוט (טוב/טעון שיפור/לא ידוע) לתקציר בשפה פשוטה."""
    if score is None:
        return {"label": label, "status": "unknown", "score": None}
    status = "good" if score >= GOOD_THRESHOLD else "bad"
    return {"label": label, "status": status, "score": round(score, 2)}


def _parse_letters(form):
    letters_raw = form.getlist("letter")
    details = []
    for i, letter in enumerate(letters_raw):
        letter = letter.strip()
        if not letter:
            continue

        item = {"letter": letter}
        for field in INT_FIELDS:
            values = form.getlist(field)
            raw = values[i] if i < len(values) else ""
            if raw.strip():
                item[field] = int(float(raw))
        for field in FLOAT_FIELDS:
            values = form.getlist(field)
            raw = values[i] if i < len(values) else ""
            if raw.strip():
                item[field] = float(raw)

        geometry = {}
        for field in GEOMETRY_FIELDS:
            values = form.getlist(field)
            raw = values[i] if i < len(values) else ""
            if raw.strip():
                geometry[field] = float(raw)
        if geometry:
            item["geometry"] = geometry

        details.append(item)
    return details


def _parse_tiers(form):
    tiers = []
    for idx, tier in enumerate(DEFAULT_TIERS):
        raw = form.get(f"multiplier_{idx}", "").strip()
        multiplier = float(raw) if raw else tier["multiplier"]
        tiers.append({**tier, "multiplier": multiplier})
    return tiers


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    email = request.form.get("email", "").strip()
    password = request.form.get("password", "")
    password_confirm = request.form.get("password_confirm", "")

    error = None
    if not email or "@" not in email:
        error = "יש להזין כתובת מייל תקינה."
    elif len(password) < 8:
        error = "הסיסמה חייבת להכיל לפחות 8 תווים."
    elif password != password_confirm:
        error = "הסיסמאות אינן תואמות."

    if error:
        return render_template("register.html", error=error, email=email)

    try:
        user_id = auth_store.create_user(email, password)
    except auth_store.EmailAlreadyRegistered as exc:
        return render_template("register.html", error=str(exc), email=email)

    session["user_id"] = user_id
    session.permanent = True
    return redirect(url_for("index"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html", next=request.args.get("next", ""))

    email = request.form.get("email", "").strip()
    password = request.form.get("password", "")
    next_url = request.form.get("next", "")

    user = auth_store.get_user_by_email(email) if email else None
    if not user or not auth_store.verify_password(user, password):
        return render_template(
            "login.html", error="אימייל או סיסמה שגויים.", email=email, next=next_url,
        )

    session["user_id"] = user["id"]
    session.permanent = True
    # מגן בסיסי מפני open-redirect - מקבלים רק נתיב פנימי יחסי.
    if next_url and next_url.startswith("/") and not next_url.startswith("//"):
        return redirect(next_url)
    return redirect(url_for("index"))


@app.route("/logout", methods=["POST"])
def logout():
    session.pop("user_id", None)
    return redirect(url_for("login"))


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "GET":
        return render_template("forgot_password.html")

    email = request.form.get("email", "").strip()
    user = auth_store.get_user_by_email(email) if email else None
    if user:
        token = _reset_serializer().dumps(user["id"])
        reset_url = url_for("reset_password", token=token, _external=True)
        _send_reset_email(user["email"], reset_url)

    # אותה הודעה בין אם המייל קיים ובין אם לא - כדי לא לחשוף אילו
    # כתובות רשומות במערכת.
    return render_template(
        "forgot_password.html",
        info="אם הכתובת רשומה במערכת, נשלח אליה קישור לאיפוס סיסמה.",
    )


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    try:
        user_id = _reset_serializer().loads(token, max_age=PASSWORD_RESET_MAX_AGE_SECONDS)
    except SignatureExpired:
        return render_template("reset_password.html", token_error="הקישור פג תוקף - יש לבקש קישור חדש.")
    except BadSignature:
        return render_template("reset_password.html", token_error="קישור לא תקין.")

    if request.method == "GET":
        return render_template("reset_password.html", token=token)

    password = request.form.get("password", "")
    password_confirm = request.form.get("password_confirm", "")
    if len(password) < 8:
        return render_template("reset_password.html", token=token, error="הסיסמה חייבת להכיל לפחות 8 תווים.")
    if password != password_confirm:
        return render_template("reset_password.html", token=token, error="הסיסמאות אינן תואמות.")

    auth_store.set_password(user_id, password)
    return redirect(url_for("login", reset="1"))


@app.route("/", methods=["GET"])
@_login_required
def index():
    return render_template("index.html", default_tiers=DEFAULT_TIERS)


@app.route("/terms", methods=["GET"])
def terms():
    return render_template("terms.html")


@app.route("/privacy", methods=["GET"])
def privacy():
    return render_template("privacy.html")


@app.route("/extract", methods=["POST"])
@_login_required
def extract():
    image_file = request.files.get("letters_image")
    if not image_file or not image_file.filename:
        return render_template(
            "index.html", default_tiers=DEFAULT_TIERS,
            extract_error="לא הועלתה תמונה.",
        )

    try:
        candidates = extract_candidates(image_file.read())
    except ValueError as exc:
        return render_template(
            "index.html", default_tiers=DEFAULT_TIERS, extract_error=str(exc),
        )

    if not candidates:
        return render_template(
            "index.html", default_tiers=DEFAULT_TIERS,
            extract_error="לא זוהו צורות שנראות כמו אותיות בתמונה. נסה תמונה בחדות/ניגודיות טובה יותר, או הזן ידנית.",
        )

    for candidate in candidates:
        candidate["crop_data_uri"] = (
            "data:image/png;base64," + base64.b64encode(candidate["crop_png"]).decode("ascii")
        )
        guess, distance = suggest_letter(candidate.pop("mask"))
        candidate["suggested_letter"] = guess
        candidate["suggestion_distance"] = distance

    return render_template("review.html", candidates=candidates, default_tiers=DEFAULT_TIERS)


@app.route("/scan", methods=["POST"])
@_login_required
def scan():
    user = _current_user()
    if auth_store.get_credits(user["id"]) <= 0:
        return render_template(
            "index.html", default_tiers=DEFAULT_TIERS, scan_error=NO_CREDITS_MESSAGE,
        )

    image_file = request.files.get("scan_image")
    if not image_file or not image_file.filename:
        return render_template(
            "index.html", default_tiers=DEFAULT_TIERS,
            scan_error="לא הועלתה תמונה.",
        )

    try:
        report = analyze_page(image_file.read())
    except ValueError as exc:
        return render_template(
            "index.html", default_tiers=DEFAULT_TIERS, scan_error=str(exc),
        )

    if report["shape_count"] == 0:
        return render_template(
            "index.html", default_tiers=DEFAULT_TIERS,
            scan_error="לא זוהו צורות שנראות כמו אותיות בתמונה. נסה תמונה בחדות/ניגודיות טובה יותר.",
        )

    # מנתחים בהצלחה מכאן והלאה - כאן מורידים קרדיט (לא על ניסיון כושל/ריק).
    auth_store.deduct_credit_if_available(user["id"])

    for item in report["possible_touching"]:
        item["crop_data_uri"] = "data:image/png;base64," + base64.b64encode(item["crop_png"]).decode("ascii")
    for item in report["unclear_regions"]:
        item["crop_data_uri"] = "data:image/png;base64," + base64.b64encode(item["crop_png"]).decode("ascii")
    for item in report["quality_outliers"]:
        item["crop_data_uri"] = "data:image/png;base64," + base64.b64encode(item["crop_png"]).decode("ascii")

    annotated_image_uri = None
    if report["annotated_image_png"]:
        annotated_image_uri = (
            "data:image/png;base64," + base64.b64encode(report["annotated_image_png"]).decode("ascii")
        )

    result = None
    try:
        base_rate = float(request.form.get("base_rate", ""))
    except ValueError:
        base_rate = None

    if base_rate is not None:
        tiers = _parse_tiers(request.form)
        block_on_critical = request.form.get("block_on_critical") == "on"
        blocked_reason = None
        if block_on_critical and report["unclear_regions"]:
            blocked_reason = (
                f"נמצאו {len(report['unclear_regions'])} אזורים שצולמו לא ברור מספיק לניתוח אמין - "
                "צלם מחדש באיכות טובה יותר לפני תמחור סופי"
            )
        elif block_on_critical and report["possible_touching"]:
            blocked_reason = (
                f"נמצאו {len(report['possible_touching'])} מקומות עם חשד לבעיה הלכתית "
                "(אותיות נוגעות ו/או כתם דיו בתוך אות) - בדוק את התמונות המסומנות לפני תמחור סופי"
            )
        result = calculate_valuation_from_quality(
            overall_quality=report["overall_quality"],
            total_units=report["shape_count"],
            base_rate=base_rate,
            tiers=tiers,
            blocked_reason=blocked_reason,
        )

    # שלושה דברים נפרדים - לא לערבב:
    # 1. כשרות (קריטי) - חשד לאותיות נוגעות ו/או כתם דיו בתוך אות. לא "ציון" - כן/לא.
    # 2. איכות (לא קריטי) - עקביות גובה/עובי-קו/יישור-שורות, ממוצע לציון.
    # 3. אמינות הניתוח - האם התמונה הייתה ברורה מספיק כדי לסמוך על
    #    1+2 בכלל. זו לא תכונה של הכתב עצמו, אלא של הצילום.
    kashrut_ok = not report["possible_touching"]

    quality_verdict = pick_tier(report["overall_quality"])["label"] if report["overall_quality"] is not None else None
    quality_findings = [
        _plain_finding("עקביות גובה האותיות", report["height_consistency"]),
        _plain_finding("עקביות עובי הקו", report["stroke_consistency"]),
        _plain_finding("יישור השורות", report["line_consistency"]),
    ]
    quality_ok = quality_verdict is not None and quality_verdict != "טעון שיפור" and all(
        f["status"] != "bad" for f in quality_findings
    )

    analysis_reliable = not report["unclear_regions"]

    scan_label = request.form.get("scan_label", "").strip()
    history_store.save_scan(_current_user()["id"], scan_label, report, kashrut_ok, quality_verdict)

    return render_template(
        "scan_result.html", report=report, result=result,
        kashrut_ok=kashrut_ok,
        quality_verdict=quality_verdict, quality_findings=quality_findings, quality_ok=quality_ok,
        analysis_reliable=analysis_reliable, annotated_image_uri=annotated_image_uri,
        MAX_QUALITY_OUTLIERS_SHOWN=MAX_QUALITY_OUTLIERS_SHOWN,
        scan_label=scan_label,
    )


@app.route("/analyze", methods=["POST"])
@_login_required
def analyze():
    user = _current_user()
    if auth_store.get_credits(user["id"]) <= 0:
        return render_template(
            "result.html", error=NO_CREDITS_MESSAGE, report=None, summary=None, result=None,
            critical_types=CRITICAL_FLAG_TYPES, image_data_uri=None,
        )

    error = None
    report = None
    summary = None
    result = None

    try:
        letter_details = _parse_letters(request.form)
    except ValueError:
        letter_details = []
        error = "אחד השדות המספריים לא תקין."

    if not error and not letter_details:
        error = "לא הוזנו אותיות לניתוח."

    if not error:
        report = generate_report(letter_details)
        summary = build_progress_summary(letter_details)
        # ניתוח הופק בהצלחה מכאן - כאן מורידים קרדיט (לא על קלט לא תקין/ריק).
        auth_store.deduct_credit_if_available(user["id"])

        try:
            base_rate = float(request.form.get("base_rate", ""))
        except ValueError:
            error = "יש להזין תעריף בסיס מספרי."
            base_rate = None

        if base_rate is not None:
            tiers = _parse_tiers(request.form)
            block_on_critical = request.form.get("block_on_critical") == "on"
            result = calculate_valuation(
                letter_details=report["letter_details"],
                report_flags=report["flags"],
                base_rate=base_rate,
                tiers=tiers,
                block_on_critical=block_on_critical,
            )

    image_data_uri = None
    image_file = request.files.get("reference_image")
    if image_file and image_file.filename:
        encoded = base64.b64encode(image_file.read()).decode("ascii")
        image_data_uri = f"data:{image_file.mimetype};base64,{encoded}"

    return render_template(
        "result.html",
        error=error,
        report=report,
        summary=summary,
        result=result,
        critical_types=CRITICAL_FLAG_TYPES,
        image_data_uri=image_data_uri,
    )


CHART_WIDTH = 640
CHART_HEIGHT = 160


def _quality_chart_points(rows):
    """
    בונה מחרוזת נקודות ל-<polyline> של גרף מגמת איכות לאורך זמן - בלי
    ספריית JS חיצונית (עקבי עם שאר הפרויקט: הכל מחושב מקומית בפייתון).
    ה-x מרווח שווה לפי סדר כרונולוגי (לא לפי זמן אמיתי - כדי שסריקות
    רצופות בכמה שניות לא יידחסו כולן לפינה אחת), וה-y ממופה מציון 0-1
    לגובה הגרף (הפוך, כי ב-SVG y=0 הוא למעלה).
    """
    ordered = list(reversed(rows))  # מהישן לחדש - סדר כרונולוגי לגרף
    scored = [r for r in ordered if r["overall_quality"] is not None]
    if len(scored) < 2:
        return ""
    n = len(scored)
    points = []
    for i, r in enumerate(scored):
        x = round(i / (n - 1) * CHART_WIDTH, 1)
        y = round(CHART_HEIGHT - r["overall_quality"] * CHART_HEIGHT, 1)
        points.append(f"{x},{y}")
    return " ".join(points)


@app.route("/history", methods=["GET"])
@_login_required
def history():
    rows = history_store.get_history(_current_user()["id"])
    chart_points = _quality_chart_points(rows)
    return render_template(
        "history.html", rows=rows, chart_points=chart_points,
        chart_width=CHART_WIDTH, chart_height=CHART_HEIGHT,
    )


@app.route("/credits", methods=["GET"])
@_login_required
def credits_page():
    return render_template(
        "credits.html", credits=_current_user()["credits"], packages=CREDIT_PACKAGES,
        payplus_configured=payplus_client.is_configured(),
    )


@app.route("/credits/purchase", methods=["POST"])
@_login_required
def credits_purchase():
    user = _current_user()
    package = _credit_package(request.form.get("package_id", ""))
    if not package:
        return render_template(
            "credits.html", credits=user["credits"], packages=CREDIT_PACKAGES,
            error="חבילה לא תקינה.", payplus_configured=payplus_client.is_configured(),
        )

    if not payplus_client.is_configured():
        return render_template(
            "credits.html", credits=user["credits"], packages=CREDIT_PACKAGES,
            error="סליקת תשלומים לא מוגדרת עדיין באפליקציה (חסרים משתני סביבה PAYPLUS_*).",
            payplus_configured=False,
        )

    more_info = json.dumps({"user_id": user["id"], "package_id": package["id"]})
    try:
        link = payplus_client.generate_payment_link(
            amount_ils=package["price_ils"],
            description=f'{package["label"]} - מחשבון תמחור כתב סת"ם',
            customer_email=user["email"],
            success_url=url_for("credits_success", _external=True),
            callback_url=url_for("credits_callback", _external=True),
            more_info=more_info,
        )
    except payplus_client.PayPlusError as exc:
        return render_template(
            "credits.html", credits=user["credits"], packages=CREDIT_PACKAGES,
            error=f"שגיאה ביצירת קישור תשלום: {exc}", payplus_configured=True,
        )

    return redirect(link)


@app.route("/credits/success", methods=["GET"])
@_login_required
def credits_success():
    return render_template(
        "credits.html", credits=_current_user()["credits"], packages=CREDIT_PACKAGES,
        info="התשלום התקבל - הקרדיטים יתווספו לחשבון תוך רגעים, לאחר אישור הספק.",
        payplus_configured=payplus_client.is_configured(),
    )


@app.route("/credits/callback", methods=["POST"])
def credits_callback():
    # מגיע ישירות מ-PayPlus (שרת-לשרת), לא מהדפדפן של המשתמש - בלי
    # session/login. האימות היחיד הוא חתימת ה-HMAC על גוף הבקשה עצמו -
    # אסור לזכות קרדיטים בלי אימות חתימה תקין (ראה payplus_client).
    raw_body = request.get_data()
    signature = request.headers.get("hash") or request.form.get("hash")
    user_agent = request.headers.get("User-Agent")
    try:
        payload = payplus_client.verify_and_parse_webhook(raw_body, signature, user_agent)
    except payplus_client.PayPlusSignatureError:
        return "invalid signature", 400
    except payplus_client.PayPlusError as exc:
        return str(exc), 400

    more_info_raw = payload.get("more_info", "")
    try:
        info = json.loads(more_info_raw) if more_info_raw else {}
    except (ValueError, TypeError):
        info = {}

    package = _credit_package(info.get("package_id", ""))
    user_id = info.get("user_id")
    if user_id and package:
        auth_store.add_credits(user_id, package["credits"])

    return "ok", 200


if __name__ == "__main__":
    app.run(debug=True)
