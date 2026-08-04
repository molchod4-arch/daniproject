import base64
import hashlib
import hmac
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import payplus_client


def _sign(secret, body_bytes):
    return base64.b64encode(hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).digest()).decode("ascii")


def test_is_configured_false_without_env(monkeypatch):
    monkeypatch.delenv("PAYPLUS_API_KEY", raising=False)
    monkeypatch.delenv("PAYPLUS_SECRET_KEY", raising=False)
    monkeypatch.delenv("PAYPLUS_PAYMENT_PAGE_UID", raising=False)

    assert payplus_client.is_configured() is False


def test_is_configured_true_with_all_env(monkeypatch):
    monkeypatch.setenv("PAYPLUS_API_KEY", "key")
    monkeypatch.setenv("PAYPLUS_SECRET_KEY", "secret")
    monkeypatch.setenv("PAYPLUS_PAYMENT_PAGE_UID", "uid")

    assert payplus_client.is_configured() is True


def test_verify_webhook_accepts_valid_signature(monkeypatch):
    monkeypatch.setenv("PAYPLUS_SECRET_KEY", "topsecret")
    body = json.dumps({"more_info": "{}", "status": "success"}).encode("utf-8")
    signature = _sign("topsecret", body)

    result = payplus_client.verify_and_parse_webhook(body, signature, "PayPlus")

    assert result["status"] == "success"


def test_verify_webhook_rejects_invalid_signature(monkeypatch):
    monkeypatch.setenv("PAYPLUS_SECRET_KEY", "topsecret")
    body = json.dumps({"more_info": "{}"}).encode("utf-8")

    with pytest.raises(payplus_client.PayPlusSignatureError):
        payplus_client.verify_and_parse_webhook(body, "not-the-real-signature", "PayPlus")


def test_verify_webhook_rejects_missing_signature(monkeypatch):
    monkeypatch.setenv("PAYPLUS_SECRET_KEY", "topsecret")
    body = json.dumps({"more_info": "{}"}).encode("utf-8")

    with pytest.raises(payplus_client.PayPlusSignatureError):
        payplus_client.verify_and_parse_webhook(body, None, "PayPlus")


def test_verify_webhook_rejects_wrong_user_agent(monkeypatch):
    monkeypatch.setenv("PAYPLUS_SECRET_KEY", "topsecret")
    body = json.dumps({"more_info": "{}"}).encode("utf-8")
    signature = _sign("topsecret", body)

    with pytest.raises(payplus_client.PayPlusSignatureError):
        payplus_client.verify_and_parse_webhook(body, signature, "curl/8.0")


def test_generate_payment_link_raises_when_not_configured(monkeypatch):
    monkeypatch.delenv("PAYPLUS_API_KEY", raising=False)
    monkeypatch.delenv("PAYPLUS_SECRET_KEY", raising=False)
    monkeypatch.delenv("PAYPLUS_PAYMENT_PAGE_UID", raising=False)

    with pytest.raises(payplus_client.PayPlusError):
        payplus_client.generate_payment_link(
            amount_ils=100, description="test", customer_email="a@example.com",
            success_url="https://example.com/success", callback_url="https://example.com/callback",
        )
