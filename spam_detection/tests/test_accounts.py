"""
Website accounts: passwords, sessions, roles, and how they combine with API keys.
"""

import sqlite3

import pytest

import accounts

PASSWORD = "correct horse battery"


def make_user(email="user@example.com", role="user", password=PASSWORD):
    return accounts.create_user(email, "", password, role)


def sign_in(client, email="user@example.com", password=PASSWORD) -> dict:
    res = client.post("/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['token']}"}


@pytest.fixture
def user_auth(client):
    make_user()
    return sign_in(client)


@pytest.fixture
def admin_auth(client):
    make_user("admin@example.com", "admin")
    return sign_in(client, "admin@example.com")


# ── Passwords and storage ────────────────────────────────────────────────────

def test_password_hash_verifies_only_the_right_password():
    stored = accounts.hash_password(PASSWORD)
    assert accounts.verify_password(PASSWORD, stored)
    assert not accounts.verify_password(PASSWORD + "x", stored)


def test_same_password_hashes_differently_each_time():
    assert accounts.hash_password(PASSWORD) != accounts.hash_password(PASSWORD)


def test_short_password_is_rejected():
    with pytest.raises(accounts.AccountError) as e:
        make_user(password="short")
    assert e.value.status == 400


def test_email_is_unique_regardless_of_case():
    make_user("Someone@Example.com")
    with pytest.raises(accounts.AccountError) as e:
        make_user("someone@example.COM")
    assert e.value.status == 409


def test_database_holds_neither_passwords_nor_session_tokens(client):
    make_user()
    token = client.post("/auth/login", json={"email": "user@example.com", "password": PASSWORD}).json()["token"]
    raw = open(accounts.USERS_DB, "rb").read()
    assert PASSWORD.encode() not in raw
    assert token.encode() not in raw


def test_user_listing_never_includes_the_password_hash(client, admin_auth):
    users = client.get("/admin/users", headers=admin_auth).json()
    assert users and all("password_hash" not in u for u in users)


# ── Sign-up ──────────────────────────────────────────────────────────────────

def test_config_reports_no_users_and_closed_signup(client):
    assert client.get("/auth/config").json() == {"has_users": False, "signup_open": False}


def test_signup_is_refused_before_the_first_admin_exists(client, api_server, monkeypatch):
    monkeypatch.setattr(api_server, "SIGNUP_OPEN", True)
    res = client.post("/auth/register", json={"email": "a@example.com", "password": PASSWORD})
    assert res.status_code == 403
    assert "manage_users.py" in res.json()["detail"]


def test_signup_is_closed_by_default(client):
    make_user("admin@example.com", "admin")
    res = client.post("/auth/register", json={"email": "a@example.com", "password": PASSWORD})
    assert res.status_code == 403


def test_open_signup_creates_a_regular_user_and_signs_them_in(client, api_server, monkeypatch):
    monkeypatch.setattr(api_server, "SIGNUP_OPEN", True)
    make_user("admin@example.com", "admin")
    res = client.post("/auth/register", json={"email": "a@example.com", "password": PASSWORD, "role": "admin"})
    assert res.status_code == 200
    assert res.json()["user"]["role"] == "user"
    me = client.get("/auth/me", headers={"Authorization": "Bearer " + res.json()["token"]})
    assert me.json()["email"] == "a@example.com"


# ── Sign-in ──────────────────────────────────────────────────────────────────

def test_sign_in_returns_the_user_and_records_the_time(client):
    make_user()
    body = client.post("/auth/login", json={"email": "USER@example.com", "password": PASSWORD}).json()
    assert body["token"].startswith(accounts.SESSION_PREFIX)
    assert body["user"]["email"] == "user@example.com"
    assert body["user"]["last_login"]


@pytest.mark.parametrize("email,password", [("user@example.com", "wrong password"), ("nobody@example.com", PASSWORD)])
def test_wrong_email_and_wrong_password_look_the_same(client, email, password):
    make_user()
    res = client.post("/auth/login", json={"email": email, "password": password})
    assert res.status_code == 401
    assert res.json()["detail"] == "Wrong email or password."


def test_repeated_failures_lock_the_account_even_for_the_right_password(client):
    make_user()
    for _ in range(accounts.MAX_FAILURES):
        client.post("/auth/login", json={"email": "user@example.com", "password": "wrong password"})
    res = client.post("/auth/login", json={"email": "user@example.com", "password": PASSWORD})
    assert res.status_code == 429


def test_signing_out_ends_the_session(client, user_auth):
    assert client.post("/auth/logout", headers=user_auth).status_code == 200
    assert client.get("/auth/me", headers=user_auth).status_code == 401


def test_an_expired_session_is_rejected(client, user_auth):
    con = sqlite3.connect(accounts.USERS_DB)
    con.execute("UPDATE sessions SET expires_at = '2000-01-01T00:00:00Z'")
    con.commit()
    con.close()
    res = client.get("/auth/me", headers=user_auth)
    assert res.status_code == 401
    assert "Sign in again" in res.json()["detail"]


def test_an_unknown_session_token_is_rejected(client):
    make_user()
    res = client.get("/v1/stats", headers={"Authorization": "Bearer sess-made-up"})
    assert res.status_code == 401


def test_me_needs_a_user_session_not_an_api_key(client, auth):
    assert client.get("/auth/me", headers=auth).status_code == 400


# ── What a session can reach ─────────────────────────────────────────────────

def test_creating_an_account_closes_dev_mode(client):
    assert client.get("/v1/stats").status_code == 200
    make_user()
    assert client.get("/v1/stats").status_code == 401


def test_a_session_can_classify_and_read_stats(client, user_auth):
    assert client.post("/v1/classify", json={"text": "hello"}, headers=user_auth).status_code == 200
    assert client.get("/v1/stats", headers=user_auth).status_code == 200


@pytest.mark.parametrize("method,path", [
    ("GET", "/v1/keys"),
    ("GET", "/admin/users"),
    ("POST", "/feedback/retrain?force=false"),
])
def test_admin_routes_refuse_a_regular_user(client, user_auth, method, path):
    assert client.request(method, path, headers=user_auth).status_code == 403


@pytest.mark.parametrize("method,path", [
    ("GET", "/v1/keys"),
    ("GET", "/admin/users"),
    ("POST", "/feedback/retrain?force=false"),
])
def test_admin_routes_admit_an_admin(client, admin_auth, method, path):
    assert client.request(method, path, headers=admin_auth).status_code == 200


def test_an_api_key_keeps_full_access(client, auth):
    make_user()
    assert client.get("/admin/users", headers=auth).status_code == 200
    assert client.get("/v1/keys", headers=auth).status_code == 200


# ── Managing users ───────────────────────────────────────────────────────────

def test_admin_creates_a_user_who_can_then_sign_in(client, admin_auth):
    res = client.post("/admin/users", headers=admin_auth,
                      json={"email": "new@example.com", "name": "New", "password": PASSWORD})
    assert res.status_code == 200 and res.json()["role"] == "user"
    sign_in(client, "new@example.com")


def test_deactivating_a_user_signs_them_out_and_blocks_sign_in(client, admin_auth):
    uid = make_user()["id"]
    user_auth = sign_in(client)
    assert client.patch(f"/admin/users/{uid}", json={"active": False}, headers=admin_auth).status_code == 200
    assert client.get("/auth/me", headers=user_auth).status_code == 401
    res = client.post("/auth/login", json={"email": "user@example.com", "password": PASSWORD})
    assert res.status_code == 403


def test_admin_password_reset_signs_the_user_out(client, admin_auth):
    uid = make_user()["id"]
    user_auth = sign_in(client)
    client.patch(f"/admin/users/{uid}", json={"password": "a brand new one"}, headers=admin_auth)
    assert client.get("/auth/me", headers=user_auth).status_code == 401
    sign_in(client, password="a brand new one")


@pytest.mark.parametrize("change", [{"role": "user"}, {"active": False}])
def test_the_last_admin_cannot_be_demoted_or_disabled(client, admin_auth, change):
    uid = client.get("/auth/me", headers=admin_auth).json()["id"]
    assert client.patch(f"/admin/users/{uid}", json=change, headers=admin_auth).status_code == 409


def test_the_last_admin_cannot_be_deleted(client, admin_auth):
    uid = client.get("/auth/me", headers=admin_auth).json()["id"]
    assert client.delete(f"/admin/users/{uid}", headers=admin_auth).status_code == 409


def test_an_admin_can_step_down_once_there_is_another(client, admin_auth):
    make_user("second@example.com", "admin")
    uid = client.get("/auth/me", headers=admin_auth).json()["id"]
    assert client.patch(f"/admin/users/{uid}", json={"role": "user"}, headers=admin_auth).status_code == 200


def test_an_unknown_role_is_rejected(client, admin_auth):
    res = client.post("/admin/users", headers=admin_auth,
                      json={"email": "x@example.com", "password": PASSWORD, "role": "owner"})
    assert res.status_code == 400


# ── Changing your own password ───────────────────────────────────────────────

def test_changing_password_needs_the_current_one(client, user_auth):
    res = client.post("/auth/password", headers=user_auth,
                      json={"current_password": "wrong password", "new_password": "a brand new one"})
    assert res.status_code == 400


def test_changing_password_keeps_this_session_and_ends_the_others(client, user_auth):
    other = sign_in(client)
    res = client.post("/auth/password", headers=user_auth,
                      json={"current_password": PASSWORD, "new_password": "a brand new one"})
    assert res.status_code == 200
    assert client.get("/auth/me", headers=user_auth).status_code == 200
    assert client.get("/auth/me", headers=other).status_code == 401


# ── Regressions ──────────────────────────────────────────────────────────────

def test_dev_mode_cannot_create_the_first_admin_over_http(client):
    # With no keys and no accounts the API is open; account management must
    # still not be, or anyone reaching the server could make themselves admin.
    res = client.post("/admin/users", json={"email": "x@example.com", "password": PASSWORD, "role": "admin"})
    assert res.status_code == 401
    assert not accounts.has_users()


def test_failed_sign_in_table_drops_stale_entries():
    import time
    stale = time.monotonic() - accounts.FAILURE_WINDOW_SEC - 1
    for i in range(1001):
        accounts._failures[f"ghost{i}@example.com"] = [stale]
    accounts._record_failure("fresh@example.com")
    assert list(accounts._failures) == ["fresh@example.com"]
