"""
ניהול משתמשים (הרשמה/התחברות/שחזור סיסמה) - מסד נתונים מקומי, אותו
קובץ SQLite כמו history_store.py (ראה history_store.DB_PATH), כדי
שכל נתוני האפליקציה יישבו במקום אחד. סיסמאות נשמרות רק כ-hash
(werkzeug.security) - אף פעם לא בטקסט גלוי.
"""

import sqlite3
from datetime import datetime, timezone

from werkzeug.security import check_password_hash, generate_password_hash

import history_store

# כמה סריקות חינם מקבל משתמש חדש בהרשמה - סוכם בעסק, לא ניחוש טכני.
FREE_TRIAL_CREDITS = 3


class EmailAlreadyRegistered(ValueError):
    pass


def _connect():
    # קורא את history_store.DB_PATH בזמן הקריאה (לא מייבא את הערך בזמן
    # import) - כדי שדריסה שלו (env var SCAN_HISTORY_DB_PATH, או
    # monkeypatch בבדיקות) תיראה גם כאן, ולא רק ב-history_store עצמו.
    conn = sqlite3.connect(history_store.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                credits INTEGER NOT NULL DEFAULT 0
            )
        """)
        existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
        if "credits" not in existing_columns:
            conn.execute("ALTER TABLE users ADD COLUMN credits INTEGER NOT NULL DEFAULT 0")


def create_user(email, password):
    """יוצר משתמש חדש עם FREE_TRIAL_CREDITS קרדיטים. זורק EmailAlreadyRegistered אם המייל כבר קיים."""
    email = email.strip().lower()
    with _connect() as conn:
        try:
            conn.execute(
                "INSERT INTO users (email, password_hash, created_at, credits) VALUES (?, ?, ?, ?)",
                (
                    email, generate_password_hash(password),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    FREE_TRIAL_CREDITS,
                ),
            )
        except sqlite3.IntegrityError:
            raise EmailAlreadyRegistered(f"כתובת המייל {email} כבר רשומה במערכת") from None
        return conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()["id"]


def get_user_by_email(email):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def verify_password(user_row, password):
    return check_password_hash(user_row["password_hash"], password)


def set_password(user_id, new_password):
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (generate_password_hash(new_password), user_id),
        )


def get_credits(user_id):
    with _connect() as conn:
        row = conn.execute("SELECT credits FROM users WHERE id = ?", (user_id,)).fetchone()
        return row["credits"] if row else 0


def add_credits(user_id, amount):
    """מוסיף קרדיטים (אחרי רכישה מאושרת) - לא בודק סטטוס תשלום, זה תפקיד הקורא."""
    with _connect() as conn:
        conn.execute("UPDATE users SET credits = credits + ? WHERE id = ?", (amount, user_id))


def deduct_credit_if_available(user_id):
    """
    מנסה להוריד קרדיט אחד, באופן אטומי (משפט SQL יחיד: UPDATE...WHERE
    credits > 0) - כדי שלא יהיה מרוץ בין "בדוק יתרה" ל"הורד קרדיט" אם
    אותו משתמש שולח שני סריקות כמעט בו-זמנית. מחזיר True אם הורד בפועל.
    """
    with _connect() as conn:
        cursor = conn.execute(
            "UPDATE users SET credits = credits - 1 WHERE id = ? AND credits > 0", (user_id,),
        )
        return cursor.rowcount > 0
