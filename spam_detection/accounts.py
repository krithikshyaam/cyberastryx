"""
accounts.py - Website user accounts and their sign-in sessions.

Users and sessions live in users.db, a SQLite file in the state directory
(see state_paths.py). Kept free of model imports, like key_store.py, so
manage_users.py can create accounts without loading TensorFlow.

  - Passwords are hashed with scrypt (standard library), salted per user.
  - A session is a random bearer token. Only its SHA-256 is stored, so the
    database is not a list of live credentials.
  - Roles are "user" and "admin". The first admin is created from the command
    line with manage_users.py; nobody can make themselves an admin from the
    website.

API keys (key_store.py) are separate: they are machine credentials for n8n,
the extension and scripts. Accounts are for people using the website.
"""

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

from state_paths import state_path

_HERE = os.path.dirname(os.path.abspath(__file__))
USERS_DB = state_path(os.path.join(_HERE, "users.db"))

ROLES = ("user", "admin")
MIN_PASSWORD_LEN = 8
MAX_PASSWORD_LEN = 256
SESSION_PREFIX = "sess-"
SESSION_DAYS = 1             # without "remember me"
SESSION_DAYS_REMEMBER = 30

# Failed sign-ins allowed per email before it is locked for the window.
MAX_FAILURES = 5
FAILURE_WINDOW_SEC = 15 * 60

# Sign-in attempts per address per minute, whatever email they name: the lock
# above cannot stop one address trying a common password on many accounts.
MAX_ATTEMPTS_PER_MINUTE = 30

_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_failures: dict = {}          # email -> [monotonic timestamps of failed sign-ins]
_failures_lock = threading.Lock()
_attempts: dict = {}          # client address -> [monotonic timestamps of attempts]


class AccountError(Exception):
    """A request the caller can fix. status is the HTTP status to answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# ── Storage ──────────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email         TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user',
    active        INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL,
    last_login    TEXT,
    webhook_url   TEXT
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gmail_links (
    user_id       INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    address       TEXT NOT NULL UNIQUE,
    refresh_token TEXT NOT NULL,
    label_id      TEXT,
    history_id    TEXT,
    connected_at  TEXT NOT NULL,
    checked_at    TEXT,
    problem       TEXT
);
CREATE TABLE IF NOT EXISTS gmail_states (
    state_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    verifier   TEXT NOT NULL,
    return_to  TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
"""


class _Db:
    """
    One short-lived connection per operation; FastAPI calls in from many
    threads. Each operation is one transaction that takes the write lock up
    front, so a check and the change it guards (such as "is there another
    admin?" before a demotion) cannot interleave with another request's.
    """

    def __enter__(self) -> sqlite3.Connection:
        self.con = sqlite3.connect(USERS_DB, timeout=10, isolation_level=None)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(_SCHEMA)
        self.con.execute("BEGIN IMMEDIATE")
        # A users.db from before inbox webhooks has no such column.
        columns = [r["name"] for r in self.con.execute("PRAGMA table_info(users)")]
        if "webhook_url" not in columns:
            self.con.execute("ALTER TABLE users ADD COLUMN webhook_url TEXT")
        return self.con

    def __exit__(self, exc_type, *_):
        self.con.execute("COMMIT" if exc_type is None else "ROLLBACK")
        self.con.close()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def public(row) -> dict:
    """A user as the API returns it: never the password hash."""
    return {
        "id"        : row["id"],
        "email"     : row["email"],
        "name"      : row["name"],
        "role"      : row["role"],
        "active"    : bool(row["active"]),
        "created_at": row["created_at"],
        "last_login": row["last_login"],
        "webhook_url": row["webhook_url"],
    }


# ── Passwords ────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
        actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual.hex(), digest)


# Compared against when the email is unknown, so a wrong email takes as long
# as a wrong password and response times do not reveal which accounts exist.
_DUMMY_HASH = hash_password(secrets.token_hex(16))


def _check_password_rules(password: str):
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LEN:
        raise AccountError(400, f"Password must be at least {MIN_PASSWORD_LEN} characters.")
    if len(password) > MAX_PASSWORD_LEN:
        raise AccountError(400, f"Password must be at most {MAX_PASSWORD_LEN} characters.")


def _normalise_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not _EMAIL_RE.match(email):
        raise AccountError(400, "Enter a valid email address.")
    return email


# ── Users ────────────────────────────────────────────────────────────────────

def has_users() -> bool:
    with _Db() as db:
        return db.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None


def create_user(email: str, name: str, password: str, role: str = "user") -> dict:
    email = _normalise_email(email)
    _check_password_rules(password)
    if role not in ROLES:
        raise AccountError(400, f"Role must be one of {', '.join(ROLES)}.")
    name = (name or "").strip()[:100] or email.split("@")[0]
    try:
        with _Db() as db:
            cur = db.execute(
                "INSERT INTO users (email, name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (email, name, hash_password(password), role, _iso(_now())),
            )
            row = db.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    except sqlite3.IntegrityError:
        raise AccountError(409, "An account with that email already exists.")
    return public(row)


def get_user(user_id: int) -> dict:
    with _Db() as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        raise AccountError(404, "No such user.")
    return public(row)


def find_user(email: str) -> dict:
    with _Db() as db:
        row = db.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if row is None:
        raise AccountError(404, f"No account for {email}.")
    return public(row)


def list_users() -> list:
    with _Db() as db:
        return [public(r) for r in db.execute("SELECT * FROM users ORDER BY created_at, id")]


def _active_admins(db, excluding: int) -> int:
    return db.execute(
        "SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1 AND id != ?", (excluding,)
    ).fetchone()[0]


def update_user(user_id: int, *, name: str = None, role: str = None, active: bool = None,
                password: str = None, webhook_url: str = None) -> dict:
    """
    Change a user. Changing the password or deactivating the account signs the
    user out everywhere. Refuses to remove the last active admin. An empty
    webhook_url disconnects the user's inbox.
    """
    if webhook_url is not None:
        webhook_url = _check_webhook_url(webhook_url)
    if role is not None and role not in ROLES:
        raise AccountError(400, f"Role must be one of {', '.join(ROLES)}.")
    if password is not None:
        _check_password_rules(password)
    with _Db() as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise AccountError(404, "No such user.")
        losing_admin = row["role"] == "admin" and row["active"] and (
            (role is not None and role != "admin") or active is False
        )
        if losing_admin and _active_admins(db, user_id) == 0:
            raise AccountError(409, "This is the only active admin. Make someone else an admin first.")
        if name is not None:
            db.execute("UPDATE users SET name = ? WHERE id = ?", ((name.strip()[:100] or row["name"]), user_id))
        if role is not None:
            db.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
        if active is not None:
            db.execute("UPDATE users SET active = ? WHERE id = ?", (int(bool(active)), user_id))
        if password is not None:
            db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(password), user_id))
        if webhook_url is not None:
            db.execute("UPDATE users SET webhook_url = ? WHERE id = ?", (webhook_url or None, user_id))
        if password is not None or active is False:
            db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return public(row)


def delete_user(user_id: int):
    with _Db() as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise AccountError(404, "No such user.")
        if row["role"] == "admin" and row["active"] and _active_admins(db, user_id) == 0:
            raise AccountError(409, "This is the only active admin. Make someone else an admin first.")
        db.execute("DELETE FROM users WHERE id = ?", (user_id,))


# ── Inbox webhooks ───────────────────────────────────────────────────────────
# Each person's Gmail is read by their own copy of the n8n workflow. An admin
# stores that copy's webhook on the account; the API calls it on the person's
# behalf, sending a shared secret the browser never sees.

def _check_webhook_url(url: str) -> str:
    url = url.strip()
    if url and not re.match(r"^https?://[^\s/]+/\S+$", url):
        raise AccountError(400, "Enter the full webhook address, starting with http:// or https://.")
    if "/webhook-test/" in url:
        raise AccountError(400, "Use the production /webhook/ address, not /webhook-test/.")
    return url


def any_webhook():
    """A stored webhook address, for checking whether n8n is up; None if there are none."""
    with _Db() as db:
        row = db.execute("SELECT webhook_url FROM users WHERE webhook_url IS NOT NULL LIMIT 1").fetchone()
    return row["webhook_url"] if row else None


def webhook_secret(rotate: bool = False) -> str:
    """The secret sent to every inbox webhook, created on first use."""
    with _Db() as db:
        row = db.execute("SELECT value FROM settings WHERE key = 'webhook_secret'").fetchone()
        if row and not rotate:
            return row["value"]
        secret = secrets.token_urlsafe(32)
        db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('webhook_secret', ?)", (secret,))
    return secret


# ── Sign-in and sessions ─────────────────────────────────────────────────────

def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _too_many_failures(email: str) -> bool:
    cutoff = time.monotonic() - FAILURE_WINDOW_SEC
    with _failures_lock:
        recent = [t for t in _failures.get(email, []) if t > cutoff]
        _failures[email] = recent
        return len(recent) >= MAX_FAILURES


def _record_failure(email: str):
    now = time.monotonic()
    with _failures_lock:
        _failures.setdefault(email, []).append(now)
        # Every made-up email adds an entry; drop those whose window has passed
        # so the table cannot grow without bound.
        if len(_failures) > 1000:
            cutoff = now - FAILURE_WINDOW_SEC
            for key in [k for k, times in _failures.items() if times[-1] <= cutoff]:
                del _failures[key]


def allow_attempt(address: str) -> bool:
    """Count one sign-in attempt from an address. False once it is over the limit."""
    now = time.monotonic()
    with _failures_lock:
        recent = [t for t in _attempts.get(address, []) if t > now - 60]
        recent.append(now)
        _attempts[address] = recent
        if len(_attempts) > 1000:
            for key in [k for k, times in _attempts.items() if times[-1] <= now - 60]:
                del _attempts[key]
    return len(recent) <= MAX_ATTEMPTS_PER_MINUTE


def start_session(user_id: int, remember: bool = False) -> str:
    token = SESSION_PREFIX + secrets.token_urlsafe(32)
    now = _now()
    expires = now + timedelta(days=SESSION_DAYS_REMEMBER if remember else SESSION_DAYS)
    with _Db() as db:
        db.execute("DELETE FROM sessions WHERE expires_at < ?", (_iso(now),))
        db.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (_token_hash(token), user_id, _iso(now), _iso(expires)),
        )
        db.execute("UPDATE users SET last_login = ? WHERE id = ?", (_iso(now), user_id))
    return token


def sign_in(email: str, password: str, remember: bool = False) -> tuple:
    """Check a password and open a session. Returns (token, user)."""
    email = (email or "").strip().lower()
    if _too_many_failures(email):
        raise AccountError(429, "Too many failed sign-ins. Wait 15 minutes and try again.")
    with _Db() as db:
        row = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not verify_password(password or "", row["password_hash"] if row else _DUMMY_HASH) or row is None:
        _record_failure(email)
        raise AccountError(401, "Wrong email or password.")
    if not row["active"]:
        raise AccountError(403, "This account has been deactivated. Ask an admin.")
    with _failures_lock:
        _failures.pop(email, None)
    token = start_session(row["id"], remember)
    return token, get_user(row["id"])


def user_for_token(token: str):
    """The active user a session token belongs to, or None if it is unknown or expired."""
    if not token or not token.startswith(SESSION_PREFIX):
        return None
    with _Db() as db:
        row = db.execute(
            "SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id "
            "WHERE sessions.token_hash = ? AND sessions.expires_at > ? AND users.active = 1",
            (_token_hash(token), _iso(_now())),
        ).fetchone()
    return public(row) if row else None


def end_session(token: str):
    with _Db() as db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def change_own_password(user_id: int, current: str, new: str, keep_token: str) -> dict:
    """Change a password after checking the current one. Other sessions are signed out."""
    with _Db() as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None or not verify_password(current or "", row["password_hash"]):
        raise AccountError(400, "Current password is wrong.")
    _check_password_rules(new)
    with _Db() as db:
        db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(new), user_id))
        db.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user_id, _token_hash(keep_token)))
    return get_user(user_id)
