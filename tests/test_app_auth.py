import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as app_module
import auth_store
import history_store


def _fresh_app(tmp_path, monkeypatch):
    # מבודד לקובץ SQLite זמני - לא נוגעים במסד האמיתי של הפרויקט.
    # app.py, auth_store.py ו-history_store.py כולם קוראים את
    # history_store.DB_PATH באותו רגע קריאה (לא נשמר מקומי בזמן import),
    # אז מספיק לדרוס את התכונה במודול ולקרוא init_db() מחדש.
    db_path = tmp_path / "test_app.db"
    monkeypatch.setattr(history_store, "DB_PATH", str(db_path))
    history_store.init_db()
    auth_store.init_db()
    app_module.app.config.update(TESTING=True)
    return app_module.app


def _register(client, email, password="password123"):
    return client.post(
        "/register",
        data={"email": email, "password": password, "password_confirm": password},
        follow_redirects=False,
    )


def test_register_then_login_grants_access(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()

    resp = _register(client, "alice@example.com")
    assert resp.status_code == 302
    assert resp.headers["Location"] in ("/", "http://localhost/")

    # ה-session מההרשמה כבר מחובר - הדף הראשי נגיש בלי redirect.
    resp = client.get("/")
    assert resp.status_code == 200

    client.post("/logout")

    # אחרי logout, login מחדש עם אותם פרטים צריך לעבוד.
    resp = client.post(
        "/login", data={"email": "alice@example.com", "password": "password123"},
    )
    assert resp.status_code == 302
    resp = client.get("/")
    assert resp.status_code == 200


def test_unauthenticated_history_redirects_to_login(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()

    resp = client.get("/history")
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]


def test_two_users_see_only_their_own_history(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client_a = flask_app.test_client()
    client_b = flask_app.test_client()

    _register(client_a, "a@example.com")
    _register(client_b, "b@example.com")

    user_a = auth_store.get_user_by_email("a@example.com")
    user_b = auth_store.get_user_by_email("b@example.com")

    fake_report = {
        "shape_count": 10,
        "height_consistency": 0.9,
        "stroke_consistency": 0.9,
        "line_consistency": 0.9,
        "overall_quality": 0.9,
    }
    history_store.save_scan(user_a["id"], "סריקה של א", fake_report, True, "תקני")
    history_store.save_scan(user_b["id"], "סריקה של ב", fake_report, True, "תקני")

    resp_a = client_a.get("/history")
    assert "סריקה של א".encode() in resp_a.data
    assert "סריקה של ב".encode() not in resp_a.data

    resp_b = client_b.get("/history")
    assert "סריקה של ב".encode() in resp_b.data
    assert "סריקה של א".encode() not in resp_b.data
