"""
מודול מבודד לתקשורת עם PayPlus (סליקת אשראי ישראלית) - כל הפרטים
הספציפיים ל-PayPlus (כתובות endpoint, שמות שדות, שיטת אימות חתימה)
מרוכזים כאן בלבד, כדי שאם צריך לתקן משהו אחרי בדיקה מול הדשבורד האמיתי
של PayPlus, זה שינוי מקומי בקובץ אחד - לא בכל האפליקציה.

*** חשוב - קרא לפני שימוש עם כסף אמיתי ***
הפרטים למטה אומתו מול התיעוד הרשמי הנגיש של PayPlus
(https://docs.payplus.co.il/reference/post_paymentpages-generatelink
ו-https://docs.payplus.co.il/reference/validate-requests-received-from-payplus)
- לא מול דשבורד חשבון אמיתי. עדיין **חובה**:
1. להתחבר לדשבורד PayPlus שלך (Merchant Center) אחרי פתיחת החשבון,
   ולוודא שאין הבדל ספציפי לחשבון שלך.
2. לבדוק עסקה מלאה במצב sandbox (PAYPLUS_SANDBOX=true) לפני שמחברים
   מפתחות אמיתיים.
3. לתקן את הקבועים/שדות למטה בהתאם - כל הקוד שתלוי בזה מרוכז כאן.
"""

import base64
import hashlib
import hmac
import json
import os

import requests

PRODUCTION_BASE_URL = "https://restapi.payplus.co.il/api/v1.0"
SANDBOX_BASE_URL = "https://restapidev.payplus.co.il/api/v1.0"

# TODO: לוודא שזה אכן הנתיב הנכון ל"יצירת קישור תשלום" מול הדשבורד.
GENERATE_LINK_PATH = "/PaymentPages/generateLink"


class PayPlusError(RuntimeError):
    """תקלה בתקשורת מול PayPlus (בקשה נכשלה, או תגובה לא תקינה)."""


class PayPlusSignatureError(ValueError):
    """חתימת webhook לא תקינה - יש להתעלם מהבקשה (יכולה להיות מזויפת)."""


def _config():
    api_key = os.environ.get("PAYPLUS_API_KEY")
    secret_key = os.environ.get("PAYPLUS_SECRET_KEY")
    payment_page_uid = os.environ.get("PAYPLUS_PAYMENT_PAGE_UID")
    sandbox = os.environ.get("PAYPLUS_SANDBOX", "true").strip().lower() != "false"
    return api_key, secret_key, payment_page_uid, sandbox


def is_configured():
    api_key, secret_key, payment_page_uid, _ = _config()
    return bool(api_key and secret_key and payment_page_uid)


def generate_payment_link(amount_ils, description, customer_email, success_url, callback_url, more_info=None):
    """
    יוצר קישור לדף תשלום מאובטח של PayPlus (הלקוח מוזן שם פרטי כרטיס -
    לא כאן ולא אצלנו בכלל). מחזיר את ה-URL להפניית הלקוח אליו.

    more_info: מחרוזת חופשית (למשל user_id+package_id בפורמט JSON) -
    חוזרת בשלמותה ב-webhook, כדי לדעת למי ובעד מה לזכות קרדיטים.
    """
    api_key, secret_key, payment_page_uid, sandbox = _config()
    if not is_configured():
        raise PayPlusError(
            "PayPlus לא מוגדר - יש להגדיר PAYPLUS_API_KEY, PAYPLUS_SECRET_KEY, "
            "PAYPLUS_PAYMENT_PAGE_UID (משתני סביבה)."
        )

    base_url = SANDBOX_BASE_URL if sandbox else PRODUCTION_BASE_URL

    # api-key/secret-key נשלחים ב-headers (לא בגוף הבקשה) - כך מתועד ב-
    # https://docs.payplus.co.il/reference/post_paymentpages-generatelink
    headers = {"api-key": api_key, "secret-key": secret_key}
    payload = {
        "payment_page_uid": payment_page_uid,
        "charge_method": 1,  # חיוב רגיל (לא טוקן/הוראת קבע)
        "amount": round(float(amount_ils), 2),
        "currency_code": "ILS",
        "sendEmailApproval": True,
        "sendEmailFailure": False,
        "customer": {"email": customer_email},
        "items": [{"name": description, "quantity": 1, "price": round(float(amount_ils), 2)}],
        "refURL_success": success_url,
        "refURL_callback": callback_url,
        "more_info": more_info or "",
    }

    try:
        response = requests.post(f"{base_url}{GENERATE_LINK_PATH}", json=payload, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise PayPlusError(f"בקשה ל-PayPlus נכשלה: {exc}") from exc

    link = data.get("data", {}).get("payment_page_link")
    if not link:
        raise PayPlusError(f"תגובת PayPlus לא הכילה קישור תשלום: {data}")
    return link


def verify_and_parse_webhook(raw_body, signature_header, user_agent_header=None):
    """
    מאמת את חתימת ה-webhook (HMAC-SHA256 עם secret_key על גוף הבקשה
    הגולמי, מקודד ב-Base64 - כך מתועד ב-
    https://docs.payplus.co.il/reference/validate-requests-received-from-payplus)
    ומחזיר את הנתונים המפוענחים אם תקין. זורק PayPlusSignatureError אם
    החתימה לא תואמת - **אסור** לזכות קרדיטים על בקשה עם חתימה לא
    תקינה, כדי שלא יהיה אפשר לזייף "תשלום הצליח".
    """
    _, secret_key, _, _ = _config()
    if not secret_key:
        raise PayPlusError("PAYPLUS_SECRET_KEY לא מוגדר - לא ניתן לאמת webhook.")

    if user_agent_header != "PayPlus":
        raise PayPlusSignatureError(f"user-agent לא תואם PayPlus (התקבל: {user_agent_header!r}).")

    if not signature_header:
        raise PayPlusSignatureError("בקשת webhook הגיעה בלי חתימה.")

    expected = base64.b64encode(
        hmac.new(secret_key.encode("utf-8"), raw_body, hashlib.sha256).digest()
    ).decode("ascii")
    if not hmac.compare_digest(expected, signature_header):
        raise PayPlusSignatureError("חתימת webhook לא תואמת - הבקשה נדחתה.")

    try:
        return json.loads(raw_body)
    except (ValueError, TypeError) as exc:
        raise PayPlusError(f"גוף webhook לא היה JSON תקין: {exc}") from exc
