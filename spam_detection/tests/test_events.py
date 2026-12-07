"""
The event log behind Admin → System Logs and Notifications.
"""

import pytest

import accounts
import event_log

PASSWORD = "correct horse battery"


@pytest.fixture
def admin(client):
    accounts.create_user("admin@example.com", "", PASSWORD, "admin")
    token = client.post("/auth/login", json={"email": "admin@example.com", "password": PASSWORD}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def messages(level=None):
    return [e["message"] for e in event_log.read(level=level)]


def test_read_returns_newest_first_and_filters_by_level():
    event_log.record("INFO", "x", "first")
    event_log.record("WARN", "x", "second")
    assert [e["message"] for e in event_log.read()] == ["second", "first"]
    assert [e["message"] for e in event_log.read(level="WARN")] == ["second"]


def test_a_refused_sign_in_is_logged_without_the_password(client, admin):
    client.post("/auth/login", json={"email": "admin@example.com", "password": "the-wrong-secret"})
    refused = messages("WARN")
    assert refused and "admin@example.com" in refused[0]
    assert "the-wrong-secret" not in open(event_log.EVENTS_FILE, encoding="utf-8").read()


def test_account_changes_are_logged_with_who_made_them(client, admin):
    res = client.post("/admin/users", headers=admin, json={"email": "new@example.com", "password": PASSWORD})
    client.patch(f"/admin/users/{res.json()['id']}", headers=admin, json={"password": "another password"})
    client.delete(f"/admin/users/{res.json()['id']}", headers=admin)
    log = messages()
    assert "admin@example.com created user new@example.com" in log
    assert "admin@example.com changed password for new@example.com" in log
    assert "admin@example.com deleted new@example.com" in log
    assert "another password" not in open(event_log.EVENTS_FILE, encoding="utf-8").read()


def test_logs_are_for_admins_only(client):
    accounts.create_user("admin@example.com", "", PASSWORD, "admin")
    accounts.create_user("user@example.com", "", PASSWORD)
    token = client.post("/auth/login", json={"email": "user@example.com", "password": PASSWORD}).json()["token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert client.get("/admin/logs", headers=auth).status_code == 403
    assert client.get("/admin/notifications", headers=auth).status_code == 403
    assert client.get("/admin/logs").status_code == 401


def test_logs_endpoint_filters_and_rejects_unknown_levels(client, admin):
    event_log.record("ERROR", "x", "broken")
    assert [e["message"] for e in client.get("/admin/logs?level=ERROR", headers=admin).json()] == ["broken"]
    assert client.get("/admin/logs?level=NOPE", headers=admin).status_code == 422


def test_notifications_show_problems_and_retrains_but_not_routine_events(client, admin):
    event_log.record("INFO", "auth", "someone signed in")
    event_log.record("WARN", "inbox", "scan failed")
    event_log.record("ERROR", "server", "boom")
    event_log.record("INFO", "retrain", "Retrain finished")
    items = client.get("/admin/notifications", headers=admin).json()
    assert [(n["title"], n["type"]) for n in items] == [
        ("Model retrain", "success"), ("Server error", "danger"), ("Inbox scan failed", "warning"),
    ]


def test_the_file_is_trimmed_to_the_limit(monkeypatch):
    monkeypatch.setattr(event_log, "MAX_EVENTS", 10)
    monkeypatch.setattr(event_log, "_appended", 499)
    for i in range(12):
        event_log.record("INFO", "x", str(i))
    monkeypatch.setattr(event_log, "_appended", 499)
    event_log.record("INFO", "x", "last")
    assert len(event_log.read(limit=100)) == 10
