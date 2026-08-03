import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import auth_store
import history_store


def _fresh_store(tmp_path, monkeypatch):
    # אותו מסד כמו history_store (auth_store משתמש ב-history_store.DB_PATH),
    # מבודד לקובץ זמני כדי לא לגעת במסד האמיתי של הפרויקט.
    db_path = tmp_path / "test_auth.db"
    monkeypatch.setattr(history_store, "DB_PATH", str(db_path))
    auth_store.init_db()
    return auth_store


def test_create_and_get_user(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    user_id = store.create_user("Test@Example.com", "hunter22")

    user = store.get_user_by_id(user_id)
    assert user["email"] == "test@example.com"  # מנורמל ל-lowercase

    same_user = store.get_user_by_email("TEST@EXAMPLE.COM")
    assert same_user["id"] == user_id


def test_duplicate_email_rejected(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    store.create_user("dup@example.com", "password1")

    with pytest.raises(auth_store.EmailAlreadyRegistered):
        store.create_user("dup@example.com", "password2")


def test_verify_password_correct_and_incorrect(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    user_id = store.create_user("user@example.com", "correct-horse")
    user = store.get_user_by_id(user_id)

    assert store.verify_password(user, "correct-horse") is True
    assert store.verify_password(user, "wrong-password") is False


def test_set_password_changes_verification(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    user_id = store.create_user("user@example.com", "old-password")

    store.set_password(user_id, "new-password")
    user = store.get_user_by_id(user_id)

    assert store.verify_password(user, "old-password") is False
    assert store.verify_password(user, "new-password") is True


def test_get_user_by_email_missing_returns_none(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    assert store.get_user_by_email("nobody@example.com") is None


def test_new_user_gets_free_trial_credits(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    user_id = store.create_user("user@example.com", "password1")

    assert store.get_credits(user_id) == store.FREE_TRIAL_CREDITS


def test_add_credits_increases_balance(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    user_id = store.create_user("user@example.com", "password1")

    store.add_credits(user_id, 50)

    assert store.get_credits(user_id) == store.FREE_TRIAL_CREDITS + 50


def test_deduct_credit_if_available_decrements_and_reports_success(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    user_id = store.create_user("user@example.com", "password1")
    starting_balance = store.get_credits(user_id)

    deducted = store.deduct_credit_if_available(user_id)

    assert deducted is True
    assert store.get_credits(user_id) == starting_balance - 1


def test_deduct_credit_if_available_fails_at_zero(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)
    user_id = store.create_user("user@example.com", "password1")
    for _ in range(store.FREE_TRIAL_CREDITS):
        store.deduct_credit_if_available(user_id)

    assert store.get_credits(user_id) == 0
    assert store.deduct_credit_if_available(user_id) is False
    assert store.get_credits(user_id) == 0  # לא ירד מתחת לאפס
