import base64
import hashlib
import hmac
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as app_module
import auth_store
import history_store


def _fresh_app(tmp_path, monkeypatch):
    db_path = tmp_path / "test_app_credits.db"
    monkeypatch.setattr(history_store, "DB_PATH", str(db_path))
    history_store.init_db()
    auth_store.init_db()
    app_module.app.config.update(TESTING=True)
    return app_module.app


def _register(client, email, password="password123"):
    return client.post(
        "/register",
        data={"email": email, "password": password, "password_confirm": password},
    )


def _scannable_page_png():
    image = np.full((150, 300, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (150, 20), (170, 60), (0, 0, 0), thickness=5)
    cv2.rectangle(image, (100, 20), (120, 60), (0, 0, 0), thickness=5)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()


def test_scan_blocked_when_no_credits(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")
    user = auth_store.get_user_by_email("user@example.com")
    for _ in range(auth_store.FREE_TRIAL_CREDITS):
        auth_store.deduct_credit_if_available(user["id"])

    resp = client.post("/scan", data={"base_rate": "100"})

    assert resp.status_code == 200
    # תת-מחרוזת בלי מרכאות - ה-HTML מברח (escape) מרכאות ל-&#34; ב-Jinja
    assert "אין לך קרדיטים זמינים".encode() in resp.data


def test_analyze_blocked_when_no_credits(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")
    user = auth_store.get_user_by_email("user@example.com")
    for _ in range(auth_store.FREE_TRIAL_CREDITS):
        auth_store.deduct_credit_if_available(user["id"])

    resp = client.post("/analyze", data={"base_rate": "100"})

    assert resp.status_code == 200
    # תת-מחרוזת בלי מרכאות - ה-HTML מברח (escape) מרכאות ל-&#34; ב-Jinja
    assert "אין לך קרדיטים זמינים".encode() in resp.data


def test_successful_scan_deducts_exactly_one_credit(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")
    user = auth_store.get_user_by_email("user@example.com")
    starting_credits = user["credits"]

    resp = client.post(
        "/scan",
        data={
            "scan_image": (io.BytesIO(_scannable_page_png()), "page.png"),
            "base_rate": "100",
        },
        content_type="multipart/form-data",
    )

    assert resp.status_code == 200
    updated = auth_store.get_user_by_id(user["id"])
    assert updated["credits"] == starting_credits - 1


def test_scan_with_no_image_does_not_deduct_credit(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")
    user = auth_store.get_user_by_email("user@example.com")
    starting_credits = user["credits"]

    resp = client.post("/scan", data={"base_rate": "100"})

    assert resp.status_code == 200
    updated = auth_store.get_user_by_id(user["id"])
    assert updated["credits"] == starting_credits


def test_credits_page_shows_balance(tmp_path, monkeypatch):
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")

    resp = client.get("/credits")

    assert resp.status_code == 200
    assert str(auth_store.FREE_TRIAL_CREDITS).encode() in resp.data


def test_purchase_without_payplus_configured_shows_error(tmp_path, monkeypatch):
    monkeypatch.delenv("PAYPLUS_API_KEY", raising=False)
    monkeypatch.delenv("PAYPLUS_SECRET_KEY", raising=False)
    monkeypatch.delenv("PAYPLUS_PAYMENT_PAGE_UID", raising=False)
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")

    resp = client.post("/credits/purchase", data={"package_id": "pack_10"})

    assert resp.status_code == 200
    assert "לא מוגדרת".encode() in resp.data


def test_webhook_credits_account_with_valid_signature(tmp_path, monkeypatch):
    monkeypatch.setenv("PAYPLUS_SECRET_KEY", "webhook-test-secret")
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")
    user = auth_store.get_user_by_email("user@example.com")
    starting_credits = user["credits"]

    body = json.dumps({
        "status": "success",
        "more_info": json.dumps({"user_id": user["id"], "package_id": "pack_50"}),
    }).encode("utf-8")
    signature = base64.b64encode(hmac.new(b"webhook-test-secret", body, hashlib.sha256).digest()).decode("ascii")

    resp = client.post(
        "/credits/callback", data=body, content_type="application/json",
        headers={"hash": signature, "User-Agent": "PayPlus"},
    )

    assert resp.status_code == 200
    updated = auth_store.get_user_by_id(user["id"])
    assert updated["credits"] == starting_credits + 50


def test_webhook_rejects_invalid_signature_without_crediting(tmp_path, monkeypatch):
    monkeypatch.setenv("PAYPLUS_SECRET_KEY", "webhook-test-secret")
    flask_app = _fresh_app(tmp_path, monkeypatch)
    client = flask_app.test_client()
    _register(client, "user@example.com")
    user = auth_store.get_user_by_email("user@example.com")
    starting_credits = user["credits"]

    body = json.dumps({
        "status": "success",
        "more_info": json.dumps({"user_id": user["id"], "package_id": "pack_200"}),
    }).encode("utf-8")

    resp = client.post(
        "/credits/callback", data=body, content_type="application/json",
        headers={"hash": "forged-signature"},
    )

    assert resp.status_code == 400
    updated = auth_store.get_user_by_id(user["id"])
    assert updated["credits"] == starting_credits  # לא זוכה - חתימה לא תקינה
