import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import history_store


def _fresh_store(tmp_path, monkeypatch):
    # מבודד כל בדיקה למסד נתונים זמני משלה - לא נוגעים בקובץ ההיסטוריה
    # האמיתי של הפרויקט (history_store.DB_PATH המקורי).
    db_path = tmp_path / "test_history.db"
    monkeypatch.setattr(history_store, "DB_PATH", str(db_path))
    history_store.init_db()
    return history_store


def _fake_report(overall_quality=0.8, shape_count=42):
    return {
        "shape_count": shape_count,
        "height_consistency": 0.9,
        "stroke_consistency": 0.85,
        "line_consistency": 0.75,
        "overall_quality": overall_quality,
    }


def test_save_and_get_history_round_trip(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    store.save_scan(1, "מגילת אסתר", _fake_report(0.8), kashrut_ok=True, quality_verdict="תקני")

    rows = store.get_history(1)

    assert len(rows) == 1
    row = rows[0]
    assert row["label"] == "מגילת אסתר"
    assert row["shape_count"] == 42
    assert row["overall_quality"] == 0.8
    assert row["kashrut_ok"] == 1
    assert row["quality_verdict"] == "תקני"
    assert row["created_at"]  # יש חותמת זמן כלשהי


def test_empty_label_stored_as_none(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    store.save_scan(1, "", _fake_report(), kashrut_ok=False, quality_verdict=None)

    rows = store.get_history(1)

    assert rows[0]["label"] is None
    assert rows[0]["kashrut_ok"] == 0


def test_get_history_orders_newest_first(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    store.save_scan(1, "ראשון", _fake_report(0.5), kashrut_ok=True, quality_verdict="טעון שיפור")
    store.save_scan(1, "שני", _fake_report(0.9), kashrut_ok=True, quality_verdict="תקני")

    rows = store.get_history(1)

    assert [r["label"] for r in rows] == ["שני", "ראשון"]


def test_get_history_respects_limit(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    for i in range(5):
        store.save_scan(1, f"סריקה {i}", _fake_report(), kashrut_ok=True, quality_verdict="תקני")

    rows = store.get_history(1, limit=2)

    assert len(rows) == 2


def test_get_history_only_returns_own_user_rows(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    store.save_scan(1, "של משתמש א", _fake_report(0.8), kashrut_ok=True, quality_verdict="תקני")
    store.save_scan(2, "של משתמש ב", _fake_report(0.6), kashrut_ok=True, quality_verdict="תקני")
    store.save_scan(1, "עוד של משתמש א", _fake_report(0.7), kashrut_ok=True, quality_verdict="תקני")

    rows_user_1 = store.get_history(1)
    rows_user_2 = store.get_history(2)

    assert {r["label"] for r in rows_user_1} == {"של משתמש א", "עוד של משתמש א"}
    assert {r["label"] for r in rows_user_2} == {"של משתמש ב"}
