"""
gmail_link.py - Each person connects their own Gmail to their website account.

The website's "Connect Gmail" button sends the person to Google's own sign-in
page, where they choose a Gmail and allow access. Google returns a refresh
token for that Gmail, which is stored on their account alone, encrypted.
From then on:

  - Inbox scans read that Gmail and no other (scan).
  - A background poller labels new spam in it (label_new_mail).

Nothing here takes an account id from a request: the API passes the
signed-in account, so one person cannot reach another's mail. A Gmail can be
linked to only one account.

Setup (README, "Connecting Gmail"): an OAuth client of type "Web application"
in Google Cloud, with the Gmail API enabled and
<CYBERASTRYX_PUBLIC_URL>/v1/gmail/callback as an authorised redirect URI. Its
JSON goes in google_client.json in the state directory, or its id and secret
in CYBERASTRYX_GOOGLE_CLIENT_ID and CYBERASTRYX_GOOGLE_CLIENT_SECRET.
"""

import base64
import hashlib
import html
import json
import logging
import os
import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

import requests

import accounts
from accounts import AccountError, _Db, _iso, _now
from state_paths import state_path

log = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
CLIENT_FILE = state_path(os.path.join(_HERE, "google_client.json"))
KEY_FILE = state_path(os.path.join(_HERE, "gmail.key"))
PUBLIC_URL = os.environ.get("CYBERASTRYX_PUBLIC_URL", "http://127.0.0.1:8000").rstrip("/")

# Read mail and add labels. It cannot delete mail or send it.
SCOPE = "https://www.googleapis.com/auth/gmail.modify"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"

LABEL_NAME = "Cyberastryx: suspected spam"
STATE_MINUTES = 10
BODY_MAX = 2000              # what the n8n workflow sends, and what the rule was checked on
TIMEOUT = 20
FILTERS = {"INBOX": ["INBOX"], "UNREAD": ["INBOX", "UNREAD"], "SPAM": ["SPAM"]}

http = requests.Session()    # replaced in tests

_TAGS = re.compile(r"<(script|style)\b.*?</\1>|<[^>]+>", re.S | re.I)
_tokens: dict = {}           # account id -> (access token, monotonic expiry)
_tokens_lock = threading.Lock()


class GoogleError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Revoked(Exception):
    """Google no longer honours the stored sign-in: the person must connect again."""


# ── Configuration and storage ────────────────────────────────────────────────

def client():
    """(client id, client secret), or None if Google sign-in is not set up."""
    cid = os.environ.get("CYBERASTRYX_GOOGLE_CLIENT_ID", "").strip()
    secret = os.environ.get("CYBERASTRYX_GOOGLE_CLIENT_SECRET", "").strip()
    if not (cid and secret) and os.path.exists(CLIENT_FILE):
        with open(CLIENT_FILE, encoding="utf-8") as f:
            data = json.load(f)
        data = data.get("web") or data.get("installed") or data
        cid, secret = data.get("client_id", ""), data.get("client_secret", "")
    return (cid, secret) if cid and secret else None


def redirect_uri() -> str:
    return PUBLIC_URL + "/v1/gmail/callback"


def _fernet():
    from cryptography.fernet import Fernet

    if not os.path.exists(KEY_FILE):
        os.makedirs(os.path.dirname(KEY_FILE), exist_ok=True)
        try:
            fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass                 # another thread made it first
        else:
            with os.fdopen(fd, "wb") as f:
                f.write(Fernet.generate_key())
    with open(KEY_FILE, "rb") as f:
        return Fernet(f.read().strip())


def _encrypt(value: str) -> str:
    return _fernet().encrypt(value.encode()).decode()


def _decrypt(value: str) -> str:
    return _fernet().decrypt(value.encode()).decode()


def _link(user_id: int):
    with _Db() as db:
        return db.execute("SELECT * FROM gmail_links WHERE user_id = ?", (user_id,)).fetchone()


def status(user_id: int) -> dict:
    row = _link(user_id)
    return {
        "configured"  : client() is not None,
        "connected"   : row is not None,
        "address"     : row["address"] if row else None,
        "connected_at": row["connected_at"] if row else None,
        "checked_at"  : row["checked_at"] if row else None,
        "problem"     : row["problem"] if row else None,
    }


def is_connected(user_id: int) -> bool:
    return _link(user_id) is not None


# ── Talking to Google ────────────────────────────────────────────────────────

def _token_request(data: dict) -> dict:
    res = http.post(TOKEN_URL, data=data, timeout=TIMEOUT)
    body = res.json() if res.content else {}
    if res.status_code == 400 and body.get("error") == "invalid_grant":
        raise Revoked()
    if not res.ok:
        raise GoogleError(res.status_code, body.get("error_description") or body.get("error") or "token request failed")
    return body


def _cache(user_id: int, token: str, expires_in: int):
    with _tokens_lock:
        _tokens[user_id] = (token, time.monotonic() + max(int(expires_in) - 60, 0))


def _access_token(user_id: int) -> str:
    with _tokens_lock:
        cached = _tokens.get(user_id)
    if cached and cached[1] > time.monotonic():
        return cached[0]
    row = _link(user_id)
    if row is None:
        raise AccountError(409, "Connect your Gmail first.")
    cid, secret = client() or (None, None)
    if not cid:
        raise AccountError(503, "Gmail sign-in is not set up on this server.")
    try:
        body = _token_request({
            "client_id": cid, "client_secret": secret,
            "refresh_token": _decrypt(row["refresh_token"]), "grant_type": "refresh_token",
        })
    except Revoked:
        _set_problem(user_id, "Google ended this Gmail connection. Connect Gmail again.")
        raise
    _cache(user_id, body["access_token"], body.get("expires_in", 3600))
    return body["access_token"]


def _call(token: str, method: str, path: str, **kwargs) -> dict:
    res = http.request(method, GMAIL + path, headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT, **kwargs)
    if not res.ok:
        try:
            message = res.json().get("error", {}).get("message", "")
        except ValueError:
            message = ""
        raise GoogleError(res.status_code, message or f"Gmail returned HTTP {res.status_code}")
    return res.json() if res.content else {}


def _api(user_id: int, method: str, path: str, **kwargs) -> dict:
    try:
        return _call(_access_token(user_id), method, path, **kwargs)
    except GoogleError as e:
        if e.status != 401:
            raise
        with _tokens_lock:        # the cached token was revoked or expired early
            _tokens.pop(user_id, None)
        return _call(_access_token(user_id), method, path, **kwargs)


def _ensure_label(token: str) -> str:
    for label in _call(token, "GET", "/labels").get("labels", []):
        if label.get("name") == LABEL_NAME:
            return label["id"]
    made = _call(token, "POST", "/labels", json={
        "name": LABEL_NAME, "labelListVisibility": "labelShow", "messageListVisibility": "show",
    })
    return made["id"]


# ── Connecting and disconnecting ─────────────────────────────────────────────

def _hash(state: str) -> str:
    return hashlib.sha256(state.encode()).hexdigest()


def start(user_id: int, return_to: str) -> str:
    """The Google sign-in address for this account. The state in it is single-use."""
    c = client()
    if c is None:
        raise AccountError(503, "Gmail sign-in is not set up on this server yet. An admin adds google_client.json (see README).")
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    with _Db() as db:
        db.execute("DELETE FROM gmail_states WHERE expires_at < ?", (_iso(_now()),))
        db.execute(
            "INSERT INTO gmail_states (state_hash, user_id, verifier, return_to, expires_at) VALUES (?, ?, ?, ?, ?)",
            (_hash(state), user_id, verifier, return_to, _iso(_now() + timedelta(minutes=STATE_MINUTES))),
        )
    return AUTH_URL + "?" + urlencode({
        "client_id": c[0], "redirect_uri": redirect_uri(), "response_type": "code", "scope": SCOPE,
        "access_type": "offline", "prompt": "consent", "include_granted_scopes": "false",
        "state": state, "code_challenge": challenge, "code_challenge_method": "S256",
    })


def finish(state: str, code: str, error: str):
    """
    Complete a sign-in Google has sent back. Returns (return_to, outcome,
    address, account id): outcome is "connected", "denied", "scope", "taken"
    or "failed"; return_to is None if the state is unknown, used or expired.
    """
    with _Db() as db:
        row = db.execute("SELECT * FROM gmail_states WHERE state_hash = ?", (_hash(state or ""),)).fetchone()
        db.execute("DELETE FROM gmail_states WHERE state_hash = ?", (_hash(state or ""),))
    if row is None or row["expires_at"] < _iso(_now()):
        return None, "expired", None, None
    user_id, return_to = row["user_id"], row["return_to"]
    if error or not code:
        return return_to, "denied", None, user_id

    cid, secret = client() or (None, None)
    try:
        tokens = _token_request({
            "client_id": cid, "client_secret": secret, "code": code, "grant_type": "authorization_code",
            "redirect_uri": redirect_uri(), "code_verifier": row["verifier"],
        })
    except (GoogleError, Revoked, requests.RequestException) as e:
        log.warning(f"Gmail sign-in for account {user_id} failed: {e}")
        return return_to, "failed", None, user_id
    refresh, access = tokens.get("refresh_token"), tokens.get("access_token")
    if SCOPE not in tokens.get("scope", "").split():
        # Google lets people untick the permission on its consent screen.
        _revoke(refresh or access)
        return return_to, "scope", None, user_id
    if not refresh or not access:
        return return_to, "failed", None, user_id
    try:
        profile = _call(access, "GET", "/profile")
        label_id = _ensure_label(access)
    except (GoogleError, requests.RequestException) as e:
        log.warning(f"Gmail sign-in for account {user_id}: cannot read the mailbox: {e}")
        _revoke(refresh)
        return return_to, "failed", None, user_id

    address = profile["emailAddress"].lower()
    with _Db() as db:
        owner = db.execute("SELECT user_id FROM gmail_links WHERE address = ?", (address,)).fetchone()
        if owner and owner["user_id"] != user_id:
            taken = True
        else:
            taken = False
            db.execute("DELETE FROM gmail_links WHERE user_id = ?", (user_id,))
            db.execute(
                "INSERT INTO gmail_links (user_id, address, refresh_token, label_id, history_id, connected_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, address, _encrypt(refresh), label_id, str(profile.get("historyId", "")), _iso(_now())),
            )
    if taken:
        _revoke(refresh)
        return return_to, "taken", address, user_id
    _cache(user_id, access, tokens.get("expires_in", 3600))
    return return_to, "connected", address, user_id


def stored_token(user_id: int):
    """This account's refresh token, or None: for revoking it once the account is deleted."""
    row = _link(user_id)
    return _decrypt(row["refresh_token"]) if row else None


def revoke(token):
    """Ask Google to cancel a token. Best effort: it is forgotten here either way."""
    _revoke(token)


def _revoke(token):
    if not token:
        return
    try:
        http.post(REVOKE_URL, data={"token": token}, timeout=TIMEOUT)
    except requests.RequestException:
        pass                      # the token is forgotten here either way


def disconnect(user_id: int):
    """Forget this account's Gmail, and ask Google to cancel the access."""
    row = _link(user_id)
    if row is None:
        raise AccountError(404, "No Gmail is connected to your account.")
    with _Db() as db:
        db.execute("DELETE FROM gmail_links WHERE user_id = ?", (user_id,))
    with _tokens_lock:
        _tokens.pop(user_id, None)
    _revoke(_decrypt(row["refresh_token"]))
    return row["address"]


def _set_problem(user_id: int, problem):
    with _Db() as db:
        db.execute("UPDATE gmail_links SET problem = ? WHERE user_id = ?", (problem, user_id))


# ── Reading mail ─────────────────────────────────────────────────────────────

def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace")


def _bodies(part: dict, found: dict):
    mime = part.get("mimeType", "")
    data = (part.get("body") or {}).get("data")
    if data and not (part.get("filename") or "").strip():
        if mime == "text/plain" and "plain" not in found:
            found["plain"] = _decode(data)
        elif mime == "text/html" and "html" not in found:
            found["html"] = html.unescape(_TAGS.sub(" ", _decode(data)))
    for child in part.get("parts") or []:
        _bodies(child, found)


def parse(message: dict) -> dict:
    """
    A Gmail API message (format=full) as the fields the workflow builds,
    including text: "Subject: <subject> From: <sender> <body>", body cut at
    2,000 characters, double quotes swapped for apostrophes. The body is the
    plain-text part, else the HTML part without tags, else Gmail's snippet.
    """
    payload = message.get("payload") or {}
    headers = {h.get("name", "").lower(): h.get("value", "") for h in payload.get("headers") or []}
    found: dict = {}
    _bodies(payload, found)
    snippet = html.unescape(message.get("snippet", ""))
    body = re.sub(r"\s+", " ", found.get("plain") or found.get("html") or snippet).strip()
    subject = headers.get("subject", "").replace('"', "'")
    sender = headers.get("from", "").replace('"', "'")
    labels = message.get("labelIds") or []
    millis = message.get("internalDate")
    return {
        "id"      : message.get("id", ""),
        "subject" : subject,
        "from"    : sender,
        "snippet" : snippet[:300],
        "text"    : f"Subject: {subject} From: {sender} {body[:BODY_MAX]}".replace('"', "'"),
        "category": ",".join(l for l in labels if l.startswith("CATEGORY_")),
        "date"    : datetime.fromtimestamp(int(millis) / 1000, timezone.utc).isoformat() if millis else None,
    }


def verdict(result: dict, category: str) -> str:
    """The n8n If node's rule: SPAM, SUSPICIOUS (the model said spam, the rule did not) or CLEAN."""
    from evaluate_classifier_api import CATEGORISED_MIN_SPAM_PROB, MIN_CONFIDENCE

    if result["label"] != "SPAM":
        return "CLEAN"
    if result["confidence"] < MIN_CONFIDENCE or (category and result["spam_prob"] < CATEGORISED_MIN_SPAM_PROB):
        return "SUSPICIOUS"
    return "SPAM"


def _fetch(user_id: int, ids: list) -> list:
    return [parse(_api(user_id, "GET", f"/messages/{i}", params={"format": "full"})) for i in ids]


def scan(user_id: int, limit: int, filter: str, classify) -> list:
    """
    The newest emails in this account's own Gmail, classified. Read-only.
    classify(texts, email_ids) returns one /v1/classify result per text.
    """
    labels = FILTERS.get(filter)
    if labels is None:
        raise AccountError(400, "Unknown filter.")
    try:
        listed = _api(user_id, "GET", "/messages", params={
            "labelIds": labels, "maxResults": limit, "includeSpamTrash": filter == "SPAM",
        })
        emails = _fetch(user_id, [m["id"] for m in listed.get("messages", [])])
    except Revoked:
        raise AccountError(409, "Google ended this Gmail connection. Connect Gmail again.")
    except (GoogleError, requests.RequestException) as e:
        raise AccountError(502, f"Gmail did not answer: {e}")
    results = classify([e["text"] for e in emails], [e["id"] for e in emails]) if emails else []
    for e, r in zip(emails, results):
        e.update({
            "verdict"   : verdict(r, e["category"]),
            "confidence": r["confidence"],
            "risk"      : round(r["spam_prob"] * 100),
        })
    return emails


# ── Labelling new mail ───────────────────────────────────────────────────────

def _new_inbox_messages(user_id: int, history_id: str):
    """(ids of messages added to the inbox since history_id, the newest history id)."""
    ids, page, newest = [], None, history_id
    while True:
        params = {"startHistoryId": history_id, "historyTypes": "messageAdded", "labelId": "INBOX"}
        if page:
            params["pageToken"] = page
        body = _api(user_id, "GET", "/history", params=params)
        newest = body.get("historyId", newest)
        for record in body.get("history", []):
            for added in record.get("messagesAdded", []):
                msg = added.get("message", {})
                if "INBOX" in (msg.get("labelIds") or []) and msg.get("id") not in ids:
                    ids.append(msg["id"])
        page = body.get("nextPageToken")
        if not page:
            return ids, newest


def label_account(user_id: int, classify) -> int:
    """Label new spam in one account's Gmail. Returns how many were labelled."""
    row = _link(user_id)
    if row is None or row["problem"]:
        return 0
    if not row["history_id"]:
        start_at = _api(user_id, "GET", "/profile").get("historyId", "")
        with _Db() as db:
            db.execute("UPDATE gmail_links SET history_id = ? WHERE user_id = ?", (str(start_at), user_id))
        return 0
    try:
        ids, newest = _new_inbox_messages(user_id, row["history_id"])
    except GoogleError as e:
        if e.status != 404:
            raise
        # Gmail keeps about a week of history. Start again from now.
        ids, newest = [], _api(user_id, "GET", "/profile").get("historyId", row["history_id"])

    labelled = 0
    if ids:
        emails = _fetch(user_id, ids)
        results = classify([e["text"] for e in emails], [e["id"] for e in emails])
        label_id = row["label_id"]
        for e, r in zip(emails, results):
            if verdict(r, e["category"]) != "SPAM":
                continue
            try:
                _api(user_id, "POST", f"/messages/{e['id']}/modify", json={"addLabelIds": [label_id]})
            except GoogleError as err:
                if err.status not in (400, 404):
                    raise
                # Either the email is gone, or the person deleted the label.
                current = _ensure_label(_access_token(user_id))
                if current == label_id:
                    continue
                label_id = current
                with _Db() as db:
                    db.execute("UPDATE gmail_links SET label_id = ? WHERE user_id = ?", (label_id, user_id))
                _api(user_id, "POST", f"/messages/{e['id']}/modify", json={"addLabelIds": [label_id]})
            labelled += 1
    with _Db() as db:
        db.execute("UPDATE gmail_links SET history_id = ?, checked_at = ? WHERE user_id = ?",
                   (str(newest), _iso(_now()), user_id))
    return labelled


def label_new_mail(classify) -> dict:
    """One pass over every active account with a working Gmail connection."""
    with _Db() as db:
        rows = db.execute(
            "SELECT g.user_id FROM gmail_links g JOIN users u ON u.id = g.user_id"
            " WHERE u.active = 1 AND g.problem IS NULL"
        ).fetchall()
    done = {}
    for row in rows:
        user_id = row["user_id"]
        try:
            done[user_id] = label_account(user_id, lambda texts, ids: classify(texts, ids, user_id))
        except Revoked:
            done[user_id] = "revoked"
        except Exception as e:     # one mailbox failing must not stop the others
            log.warning(f"Gmail labelling for account {user_id} failed: {e}")
            done[user_id] = "error"
    return done


class Labeller(threading.Thread):
    """Calls label_new_mail every interval seconds until stopped."""

    def __init__(self, classify, interval: float):
        super().__init__(daemon=True, name="gmail-labeller")
        self.classify, self.interval = classify, interval
        self.stopped = threading.Event()

    def run(self):
        while not self.stopped.wait(self.interval):
            try:
                label_new_mail(self.classify)
            except Exception as e:
                log.warning(f"Gmail labelling pass failed: {e}")

    def stop(self):
        self.stopped.set()
