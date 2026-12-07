"""
Per-account inboxes: each account scans its own n8n webhook through the API,
and predictions count for the account they were made for.
"""

import json
import sqlite3

import pytest
import requests

import accounts
import key_store
import monitoring

PASSWORD = "correct horse battery"
URL = "http://localhost:5678/webhook/cyberastryx-scan-anya"


def account(client, email, role="user", webhook=None):
    user = accounts.create_user(email, "", PASSWORD, role)
    if webhook is not None:
        accounts.update_user(user["id"], webhook_url=webhook)
    token = client.post("/auth/login", json={"email": email, "password": PASSWORD}).json()["token"]
    return user, {"Authorization": f"Bearer {token}"}


class Reply:
    def __init__(self, status=200, text="[]"):
        self.status_code, self.text = status, text
        self.ok = status < 400

    def json(self):
        return json.loads(self.text)


@pytest.fixture
def n8n(api_server, monkeypatch):
    """A stand-in for n8n that records calls. Set .reply or .error to change it."""
    class Fake:
        reply = Reply(text='[{"subject": "Hi", "verdict": "CLEAN"}]')
        error = None

    fake = Fake()
    fake.calls = []

    def get(url, **kwargs):
        fake.calls.append((url, kwargs))
        if fake.error:
            raise fake.error
        return fake.reply

    monkeypatch.setattr(api_server.requests, "get", get)
    return fake


def test_scan_goes_to_the_accounts_own_webhook_with_the_secret(client, n8n):
    _, auth = account(client, "anya@example.com", webhook=URL)
    account(client, "ben@example.com", webhook=URL + "-ben")
    res = client.get("/v1/inbox/scan?limit=5&filter=UNREAD", headers=auth)
    assert res.json() == [{"subject": "Hi", "verdict": "CLEAN"}]
    url, kwargs = n8n.calls[0]
    assert url == URL
    assert kwargs["params"] == {"limit": 5, "filter": "UNREAD"}
    assert kwargs["headers"]["X-Cyberastryx-Secret"] == accounts.webhook_secret()


def test_scan_without_a_connected_inbox_says_so(client, n8n):
    _, auth = account(client, "anya@example.com")
    res = client.get("/v1/inbox/scan", headers=auth)
    assert res.status_code == 409
    assert not n8n.calls


def test_scan_cannot_name_another_webhook(client, n8n):
    _, auth = account(client, "anya@example.com", webhook=URL)
    client.get("/v1/inbox/scan?url=http://evil.example/&webhook_url=http://evil.example/", headers=auth)
    assert n8n.calls[0][0] == URL


def test_scan_needs_a_signed_in_person(client, n8n, api_key):
    assert client.get("/v1/inbox/scan").status_code == 401
    assert client.get("/v1/inbox/scan", headers={"Authorization": f"Bearer {api_key}"}).status_code == 400


@pytest.mark.parametrize("reply,error,status,phrase", [
    (Reply(text=""), None, 502, "Executions"),
    (Reply(status=404), None, 502, "published"),
    (Reply(status=403), None, 502, "secret"),
    (Reply(status=500), None, 502, "HTTP 500"),
    (Reply(text="<html>"), None, 502, "not JSON"),
    (None, requests.ConnectionError(), 502, "Cannot reach n8n"),
    (None, requests.Timeout(), 504, "too long"),
])
def test_scan_failures_explain_themselves(client, n8n, reply, error, status, phrase):
    _, auth = account(client, "anya@example.com", webhook=URL)
    n8n.reply, n8n.error = reply, error
    res = client.get("/v1/inbox/scan", headers=auth)
    assert res.status_code == status
    assert phrase in res.json()["detail"]


def test_status_reports_this_accounts_inbox_without_running_the_workflow(client, n8n):
    _, connected = account(client, "anya@example.com", webhook=URL)
    _, other = account(client, "ben@example.com")
    mine, theirs = (client.get("/v1/inbox/status", headers=h).json() for h in (connected, other))
    assert (mine["configured"], mine["n8n_up"]) == (True, True)
    assert (theirs["configured"], theirs["n8n_up"]) == (False, True)
    assert mine["gmail"]["connected"] is False and theirs["gmail"]["connected"] is False
    assert all(url.endswith("/healthz") for url, _ in n8n.calls)


@pytest.mark.parametrize("url", ["not a url", "ftp://x/y", "http://localhost:5678/webhook-test/x", "http://localhost:5678"])
def test_a_bad_webhook_address_is_rejected(url):
    user = accounts.create_user("a@example.com", "", PASSWORD)
    with pytest.raises(accounts.AccountError):
        accounts.update_user(user["id"], webhook_url=url)


def test_only_an_admin_sets_a_webhook(client):
    user, auth = account(client, "anya@example.com")
    _, admin = account(client, "admin@example.com", "admin")
    change = {"webhook_url": URL}
    assert client.patch(f"/admin/users/{user['id']}", json=change, headers=auth).status_code == 403
    assert client.patch(f"/admin/users/{user['id']}", json=change, headers=admin).json()["webhook_url"] == URL
    assert client.patch(f"/admin/users/{user['id']}", json={"webhook_url": ""}, headers=admin).json()["webhook_url"] is None


def test_the_webhook_secret_never_reaches_the_browser(client, n8n):
    _, auth = account(client, "anya@example.com", webhook=URL)
    secret = accounts.webhook_secret()
    for path in ("/auth/me", "/v1/inbox/status"):
        assert secret not in client.get(path, headers=auth).text


def test_webhook_secret_is_stable_until_rotated():
    first = accounts.webhook_secret()
    assert accounts.webhook_secret() == first
    assert accounts.webhook_secret(rotate=True) != first


def test_a_database_from_before_inbox_webhooks_is_upgraded():
    con = sqlite3.connect(accounts.USERS_DB)
    con.execute("""CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL UNIQUE,
        name TEXT NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user',
        active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, last_login TEXT)""")
    con.execute("INSERT INTO users (email, name, password_hash, created_at) VALUES ('old@example.com', 'Old', 'x', 'now')")
    con.commit()
    con.close()
    assert accounts.find_user("old@example.com")["webhook_url"] is None


# ── Statistics per account ───────────────────────────────────────────────────

def classify(client, auth, text="hello there"):
    assert client.post("/v1/classify", json={"text": text}, headers=auth).status_code == 200


@pytest.fixture
def clean_log(api_server, tmp_path, monkeypatch):
    """An empty prediction log, used by both the API and /v1/stats."""
    logger = monitoring.PredictionLogger(path=tmp_path / "predictions.jsonl")
    monkeypatch.setattr(api_server, "prediction_logger", logger)
    monkeypatch.setattr(api_server, "MonitoringStats", lambda: monitoring.MonitoringStats(logger))
    return logger


def test_each_account_sees_its_own_predictions_and_an_admin_sees_all(client, clean_log):
    _, anya = account(client, "anya@example.com")
    _, ben = account(client, "ben@example.com")
    _, admin = account(client, "admin@example.com", "admin")
    classify(client, anya)
    classify(client, anya)
    classify(client, ben)
    total = lambda auth: client.get("/v1/stats", headers=auth).json()["total"]
    assert (total(anya), total(ben), total(admin)) == (2, 1, 3)


def test_an_owned_keys_predictions_count_for_its_owner(client, clean_log):
    user, auth = account(client, "anya@example.com")
    key = key_store.generate_api_key("n8n-anya", user_id=user["id"])
    classify(client, {"Authorization": f"Bearer {key}"})
    assert client.get("/v1/stats", headers=auth).json()["total"] == 1


def test_log_lines_from_before_accounts_show_only_to_admins(client, clean_log):
    _, anya = account(client, "anya@example.com")
    _, admin = account(client, "admin@example.com", "admin")
    # Written by hand: the old format has no user_id field at all.
    clean_log.log("old", 0.1, "HAM", 0.9, "baseline")
    lines = [json.loads(line) for line in clean_log.path.read_text().splitlines()]
    clean_log.path.write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "user_id"}) for r in lines) + "\n")
    assert client.get("/v1/stats", headers=anya).json()["total"] == 0
    assert client.get("/v1/stats", headers=admin).json()["total"] == 1


def test_an_owned_key_has_no_admin_rights(client):
    user, _ = account(client, "anya@example.com")
    key = key_store.generate_api_key("n8n-anya", user_id=user["id"])
    assert client.get("/admin/users", headers={"Authorization": f"Bearer {key}"}).status_code == 403


def test_an_existing_key_can_be_given_to_an_account():
    user = accounts.create_user("anya@example.com", "", PASSWORD)
    key = key_store.generate_api_key("n8n")
    assert key_store.assign_key_owner("n8n", user["id"])
    assert key_store.load_api_keys()[key]["user_id"] == user["id"]
    assert not key_store.assign_key_owner("nope", user["id"])
