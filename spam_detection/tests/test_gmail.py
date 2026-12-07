"""
Each person connects their own Gmail, and nobody can reach anyone else's.

Google is replaced by FakeGoogle: two people, two mailboxes, real-shaped
answers from the OAuth and Gmail endpoints gmail_link.py calls.
"""

import base64
import json
from urllib.parse import parse_qs, urlsplit

import pytest

import accounts
import gmail_link

SITE = "http://127.0.0.1:5173/"


def b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def message(mid, subject, body, sender="shop@example.com", labels=("INBOX",), html=None):
    parts = [{"mimeType": "text/plain", "body": {"data": b64(body)}}] if body is not None else []
    if html is not None:
        parts.append({"mimeType": "text/html", "body": {"data": b64(html)}})
    return {
        "id": mid, "labelIds": list(labels), "snippet": "snippet of " + mid, "internalDate": "1793956770000",
        "payload": {"mimeType": "multipart/alternative", "headers": [
            {"name": "Subject", "value": subject}, {"name": "From", "value": sender}], "parts": parts},
    }


class Response:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body if body is not None else {}
        self.ok = status < 400
        self.content = json.dumps(self._body).encode()

    def json(self):
        return self._body


class FakeGoogle:
    """The OAuth and Gmail endpoints, for any number of people."""

    def __init__(self):
        self.people = {}        # code -> address, as Google's sign-in page would return
        self.mail = {}          # address -> {id: message}
        self.labels = {}        # address -> {id: name}
        self.history = {}       # address -> [ids added since the last history id]
        self.revoked = []
        self.granted_scope = gmail_link.SCOPE
        self.refresh_ok = True

    def person(self, address, messages=()):
        self.people["code-" + address] = address
        self.mail[address] = {m["id"]: m for m in messages}
        self.labels[address] = {}
        self.history[address] = []

    def _who(self, headers):
        return headers["Authorization"].split("access-", 1)[1]

    def post(self, url, data=None, timeout=None):
        if url == gmail_link.TOKEN_URL and data["grant_type"] == "authorization_code":
            address = self.people[data["code"]]
            assert data["code_verifier"] and data["redirect_uri"] == gmail_link.redirect_uri()
            return Response(200, {"access_token": "access-" + address, "refresh_token": "refresh-" + address,
                                  "expires_in": 3600, "scope": self.granted_scope})
        if url == gmail_link.TOKEN_URL:
            if not self.refresh_ok:
                return Response(400, {"error": "invalid_grant"})
            return Response(200, {"access_token": "access-" + data["refresh_token"][len("refresh-"):], "expires_in": 3600})
        if url == gmail_link.REVOKE_URL:
            self.revoked.append(data["token"])
            return Response(200)
        raise AssertionError(url)

    def request(self, method, url, headers=None, timeout=None, params=None, json=None):
        address = self._who(headers)
        path = url[len(gmail_link.GMAIL):]
        box = self.mail[address]
        if path == "/profile":
            return Response(200, {"emailAddress": address, "historyId": "100"})
        if path == "/labels" and method == "GET":
            return Response(200, {"labels": [{"id": i, "name": n} for i, n in self.labels[address].items()]})
        if path == "/labels" and method == "POST":
            new_id = f"Label_{len(self.labels[address]) + 1}"
            self.labels[address][new_id] = json["name"]
            return Response(200, {"id": new_id, "name": json["name"]})
        if path == "/messages":
            wanted = set(params["labelIds"])
            found = [m for m in box.values() if wanted <= set(m["labelIds"])][: params["maxResults"]]
            return Response(200, {"messages": [{"id": m["id"]} for m in found]})
        if path == "/history":
            added = [{"messagesAdded": [{"message": {"id": i, "labelIds": box[i]["labelIds"]}}]} for i in self.history[address]]
            self.history[address] = []
            return Response(200, {"history": added, "historyId": "200"})
        if path.startswith("/messages/") and path.endswith("/modify"):
            mid = path.split("/")[2]
            box[mid]["labelIds"] += json["addLabelIds"]
            return Response(200, box[mid])
        if path.startswith("/messages/"):
            mid = path.split("/")[2]
            return Response(200, box[mid]) if mid in box else Response(404, {"error": {"message": "Not Found"}})
        raise AssertionError(path)


@pytest.fixture
def google(monkeypatch):
    fake = FakeGoogle()
    monkeypatch.setattr(gmail_link, "http", fake)
    monkeypatch.setattr(gmail_link, "client", lambda: ("client-id", "client-secret"))
    gmail_link._tokens.clear()
    fake.person("anya@gmail.com", [message("a1", "Your order has shipped", "Your parcel is on its way")])
    fake.person("ben@gmail.com", [message("b1", "Team lunch on Friday", "Shall we meet at noon")])
    return fake


def sign_in(email):
    user = accounts.create_user(email, email.split("@")[0], "a-long-password")
    return user["id"], {"Authorization": f"Bearer {accounts.start_session(user['id'])}"}


def connect(client, google, headers, address, return_to=SITE):
    url = client.post("/v1/gmail/connect", json={"return_to": return_to}, headers=headers).json()["url"]
    state = parse_qs(urlsplit(url).query)["state"][0]
    return client.get("/v1/gmail/callback", params={"state": state, "code": "code-" + address}, follow_redirects=False)


def test_connect_sends_the_person_to_google_asking_only_to_read_and_label(client, google):
    _, headers = sign_in("anya@example.com")
    url = client.post("/v1/gmail/connect", json={"return_to": SITE}, headers=headers).json()["url"]
    query = parse_qs(urlsplit(url).query)
    assert url.startswith(gmail_link.AUTH_URL)
    assert query["scope"] == ["https://www.googleapis.com/auth/gmail.modify"]
    assert query["access_type"] == ["offline"] and query["code_challenge_method"] == ["S256"]
    assert query["redirect_uri"] == ["http://127.0.0.1:8000/v1/gmail/callback"]


def test_connecting_stores_that_gmail_on_that_account_only(client, google, state_dir):
    anya, headers = sign_in("anya@example.com")
    response = connect(client, google, headers, "anya@gmail.com")
    assert response.status_code == 303 and response.headers["location"] == SITE + "?gmail=connected"
    assert client.get("/v1/gmail/status", headers=headers).json()["address"] == "anya@gmail.com"
    _, ben_headers = sign_in("ben@example.com")
    assert client.get("/v1/gmail/status", headers=ben_headers).json()["connected"] is False
    # The refresh token is encrypted at rest.
    assert b"refresh-anya@gmail.com" not in open(accounts.USERS_DB, "rb").read()
    assert gmail_link.stored_token(anya) == "refresh-anya@gmail.com"


def test_a_scan_reads_only_the_signed_in_persons_gmail(client, google):
    _, anya = sign_in("anya@example.com")
    _, ben = sign_in("ben@example.com")
    connect(client, google, anya, "anya@gmail.com")
    connect(client, google, ben, "ben@gmail.com")
    anya_scan = client.get("/v1/inbox/scan", headers=anya).json()
    ben_scan = client.get("/v1/inbox/scan", headers=ben).json()
    assert [e["subject"] for e in anya_scan] == ["Your order has shipped"]
    assert [e["subject"] for e in ben_scan] == ["Team lunch on Friday"]
    assert {"verdict", "confidence", "risk", "text", "date"} <= set(anya_scan[0])


def test_a_scan_changes_nothing_in_gmail(client, google):
    _, anya = sign_in("anya@example.com")
    connect(client, google, anya, "anya@gmail.com")
    before = json.dumps(google.mail)
    client.get("/v1/inbox/scan", headers=anya)
    assert json.dumps(google.mail) == before


def test_without_a_gmail_the_scan_asks_the_person_to_connect_one(client, google):
    _, anya = sign_in("anya@example.com")
    response = client.get("/v1/inbox/scan", headers=anya)
    assert response.status_code == 409 and "Connect Gmail" in response.json()["detail"]


def test_one_gmail_cannot_be_connected_to_two_accounts(client, google):
    _, anya = sign_in("anya@example.com")
    _, other = sign_in("other@example.com")
    connect(client, google, anya, "anya@gmail.com")
    response = connect(client, google, other, "anya@gmail.com")
    assert response.headers["location"].endswith("?gmail=taken")
    assert client.get("/v1/gmail/status", headers=other).json()["connected"] is False
    assert "refresh-anya@gmail.com" in google.revoked


def test_a_sign_in_link_works_once(client, google):
    _, anya = sign_in("anya@example.com")
    url = client.post("/v1/gmail/connect", json={"return_to": SITE}, headers=anya).json()["url"]
    state = parse_qs(urlsplit(url).query)["state"][0]
    params = {"state": state, "code": "code-anya@gmail.com"}
    assert client.get("/v1/gmail/callback", params=params, follow_redirects=False).status_code == 303
    assert client.get("/v1/gmail/callback", params=params, follow_redirects=False).status_code == 400


def test_a_made_up_state_connects_nothing(client, google):
    response = client.get("/v1/gmail/callback", params={"state": "guessed", "code": "code-anya@gmail.com"}, follow_redirects=False)
    assert response.status_code == 400


def test_an_expired_sign_in_is_refused(client, google, monkeypatch):
    _, anya = sign_in("anya@example.com")
    monkeypatch.setattr(gmail_link, "STATE_MINUTES", -1)
    assert connect(client, google, anya, "anya@gmail.com").status_code == 400


@pytest.mark.parametrize("return_to", ["https://evil.example.com/", "javascript:alert(1)", "//evil.example.com"])
def test_google_can_only_send_people_back_to_the_website(client, google, return_to):
    _, anya = sign_in("anya@example.com")
    assert client.post("/v1/gmail/connect", json={"return_to": return_to}, headers=anya).status_code == 400


def test_refusing_the_permission_on_googles_page_connects_nothing(client, google):
    _, anya = sign_in("anya@example.com")
    google.granted_scope = "openid"
    assert connect(client, google, anya, "anya@gmail.com").headers["location"].endswith("?gmail=scope")
    assert client.get("/v1/gmail/status", headers=anya).json()["connected"] is False


def test_an_api_key_cannot_connect_or_read_anyones_gmail(client, google, auth):
    assert client.post("/v1/gmail/connect", json={"return_to": SITE}, headers=auth).status_code == 400
    assert client.get("/v1/gmail/status", headers=auth).status_code == 400


def test_disconnecting_forgets_the_gmail_and_cancels_the_access(client, google):
    _, anya = sign_in("anya@example.com")
    connect(client, google, anya, "anya@gmail.com")
    assert client.post("/v1/gmail/disconnect", headers=anya).json() == {"disconnected": "anya@gmail.com"}
    assert "refresh-anya@gmail.com" in google.revoked
    assert client.get("/v1/inbox/scan", headers=anya).status_code == 409


def test_deleting_an_account_cancels_its_gmail_access(client, google):
    _, admin = sign_in("admin@example.com")
    accounts.update_user(accounts.find_user("admin@example.com")["id"], role="admin")
    anya_id, anya = sign_in("anya@example.com")
    connect(client, google, anya, "anya@gmail.com")
    assert client.delete(f"/admin/users/{anya_id}", headers=admin).status_code == 200
    assert "refresh-anya@gmail.com" in google.revoked
    assert gmail_link.stored_token(anya_id) is None


def classify_by_subject(texts, ids, user_id=None):
    spam = [("WIN" in t) for t in texts]
    return [{"label": "SPAM" if s else "HAM", "confidence": 0.995 if s else 0.9,
             "spam_prob": 0.995 if s else 0.1} for s in spam]


def test_new_spam_is_labelled_in_its_owners_gmail_only(client, google):
    _, anya = sign_in("anya@example.com")
    _, ben = sign_in("ben@example.com")
    connect(client, google, anya, "anya@gmail.com")
    connect(client, google, ben, "ben@gmail.com")
    google.mail["anya@gmail.com"]["a2"] = message("a2", "WIN a prize now", "claim it")
    google.mail["anya@gmail.com"]["a3"] = message("a3", "Receipt", "thanks for your order")
    google.history["anya@gmail.com"] = ["a2", "a3"]

    done = gmail_link.label_new_mail(classify_by_subject)
    label = next(iter(google.labels["anya@gmail.com"]))
    assert google.labels["anya@gmail.com"][label] == gmail_link.LABEL_NAME
    assert label in google.mail["anya@gmail.com"]["a2"]["labelIds"]
    assert "INBOX" in google.mail["anya@gmail.com"]["a2"]["labelIds"]       # labelled, not moved
    assert label not in google.mail["anya@gmail.com"]["a3"]["labelIds"]
    assert all(len(m["labelIds"]) == 1 for m in google.mail["ben@gmail.com"].values())
    assert list(done.values()).count(1) == 1


def test_mail_gmail_categorised_needs_the_stricter_bar(client, google):
    _, anya = sign_in("anya@example.com")
    connect(client, google, anya, "anya@gmail.com")
    google.mail["anya@gmail.com"]["a2"] = message("a2", "Sale ends today", "big discounts", labels=("INBOX", "CATEGORY_PROMOTIONS"))
    google.history["anya@gmail.com"] = ["a2"]
    gmail_link.label_new_mail(lambda texts, ids, uid: [{"label": "SPAM", "confidence": 0.95, "spam_prob": 0.95}])
    assert google.mail["anya@gmail.com"]["a2"]["labelIds"] == ["INBOX", "CATEGORY_PROMOTIONS"]


def test_a_gmail_that_google_disconnected_is_flagged_and_left_alone(client, google):
    _, anya = sign_in("anya@example.com")
    connect(client, google, anya, "anya@gmail.com")
    gmail_link._tokens.clear()
    google.refresh_ok = False
    assert gmail_link.label_new_mail(classify_by_subject) == {accounts.find_user("anya@example.com")["id"]: "revoked"}
    status = client.get("/v1/gmail/status", headers=anya).json()
    assert "Connect Gmail again" in status["problem"]
    assert gmail_link.label_new_mail(classify_by_subject) == {}


def test_a_disabled_account_is_not_labelled(client, google):
    anya_id, anya = sign_in("anya@example.com")
    connect(client, google, anya, "anya@gmail.com")
    accounts.update_user(anya_id, active=False)
    google.history["anya@gmail.com"] = ["a1"]
    assert gmail_link.label_new_mail(classify_by_subject) == {}


@pytest.mark.parametrize("body,html,expected", [
    ("Plain words here", "<p>HTML words</p>", "Plain words here"),
    (None, "<style>x{}</style><p>Only &amp; HTML</p>", "Only & HTML"),
    (None, None, "snippet of m"),
])
def test_the_text_scored_matches_what_the_workflow_sends(body, html, expected):
    parsed = gmail_link.parse(message("m", 'Say "hi"', body, sender='"Shop" <s@x.com>', html=html))
    assert parsed["text"] == f"Subject: Say 'hi' From: 'Shop' <s@x.com> {expected}"


def test_the_body_is_cut_where_the_workflow_cuts_it():
    parsed = gmail_link.parse(message("m", "s", "word " * 1000))
    assert len(parsed["text"]) <= len("Subject: s From: shop@example.com ") + gmail_link.BODY_MAX


@pytest.mark.parametrize("result,category,expected", [
    ({"label": "SPAM", "confidence": 0.995, "spam_prob": 0.995}, "CATEGORY_UPDATES", "SPAM"),
    ({"label": "SPAM", "confidence": 0.95, "spam_prob": 0.95}, "CATEGORY_UPDATES", "SUSPICIOUS"),
    ({"label": "SPAM", "confidence": 0.95, "spam_prob": 0.95}, "", "SPAM"),
    ({"label": "SPAM", "confidence": 0.8, "spam_prob": 0.8}, "", "SUSPICIOUS"),
    ({"label": "HAM", "confidence": 0.9, "spam_prob": 0.1}, "", "CLEAN"),
])
def test_the_verdict_is_the_workflows_rule(result, category, expected):
    assert gmail_link.verdict(result, category) == expected
