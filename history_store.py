"""
מעקב איכות לאורך זמן: כל סריקה (/scan) נשמרת כרשומה במסד נתונים
מקומי (SQLite, קובץ יחיד בתיקיית הפרויקט) - כדי שההיסטוריה תישאר גם
אחרי סגירת האפליקציה. לא נשמרת התמונה עצמה (רק המדדים המספריים
ותווית רשות שהמשתמש הזין) - כדי לא לנפח את הקובץ ולא לשמור תוכן
כתב-יד בלי צורך.
"""

import os
import sqlite3
from datetime import datetime, timezone

# ניתן לדריסה דרך משתנה סביבה בפריסה (למשל דיסק קבוע ב-Render) - כדי
# שההיסטוריה לא תימחק בכל דיפלוי מחדש. גם auth_store.py משתמש באותו
# נתיב, כדי ששני המודולים יכתבו לאותו קובץ SQLite.
DB_PATH = os.environ.get(
    "SCAN_HISTORY_DB_PATH", os.path.join(os.path.dirname(__file__), "scan_history.db")
)


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                user_id INTEGER,
                label TEXT,
                shape_count INTEGER,
                height_consistency REAL,
                stroke_consistency REAL,
                line_consistency REAL,
                overall_quality REAL,
                kashrut_ok INTEGER,
                quality_verdict TEXT
            )
        """)
        # שדרוג עדין למסד קיים שנוצר לפני הוספת user_id (הטבלה בפועל
        # הייתה ריקה בזמן ההוספה, אבל זה נשאר בטוח גם אם מישהו כבר
        # צבר נתונים בלי user_id).
        existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(scan_history)")}
        if "user_id" not in existing_columns:
            conn.execute("ALTER TABLE scan_history ADD COLUMN user_id INTEGER")


def save_scan(user_id, label, report, kashrut_ok, quality_verdict):
    """שומר רשומה אחת - נקרא מ-/scan אחרי שהניתוח הצליח (shape_count > 0)."""
    with _connect() as conn:
        conn.execute(
            """INSERT INTO scan_history
               (created_at, user_id, label, shape_count, height_consistency, stroke_consistency,
                line_consistency, overall_quality, kashrut_ok, quality_verdict)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                user_id,
                label or None,
                report["shape_count"],
                report["height_consistency"],
                report["stroke_consistency"],
                report["line_consistency"],
                report["overall_quality"],
                1 if kashrut_ok else 0,
                quality_verdict,
            ),
        )


def get_history(user_id, limit=200):
    """המדידות האחרונות *של המשתמש הזה בלבד*, מהחדש לישן - להצגה בטבלה.
    להיפוך לגרף כרונולוגי ראה app.py."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM scan_history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]
