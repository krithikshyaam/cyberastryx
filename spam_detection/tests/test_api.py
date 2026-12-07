"""The REST API: response shapes, authentication, input validation, edge cases."""

import json
import os

import pytest

import key_store

SPAM_TEXT = (
    "Subject: WINNER!! Claim your FREE prize now From: Prize Team <winner@lotto-claims.xyz> "
    "Congratulations! You have been selected as the lucky winner of $1000000. "
    "Click here to claim your free cash prize now. Act now!"
)
HAM_TEXT = (
    "Subject: Re: question about the project report From: Dr. Kumar <kumar@college.example> "
    "Thanks for sending the draft. The methodology section reads well. Please add the evaluation "
    "results and a short section on limitations before you submit the final version."
)


def assert_valid_classification(body: dict):
    """What every classification must look like, whatever the input."""
    assert body["label"] in ("SPAM", "HAM")
    assert 0.0 <= body["spam_prob"] <= 1.0
    assert 0.0 <= body["ham_prob"] <= 1.0
    assert abs(body["spam_prob"] + body["ham_prob"] - 1.0) < 1e-3
    assert 0.5 <= body["confidence"] <= 1.0
    assert body["action"] == ("move_to_spam" if body["label"] == "SPAM" else "keep_in_inbox")


# ── Health and discovery ─────────────────────────────────────────────────────

def test_health_reports_a_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_type"] == "baseline"


def test_health_needs_no_key_even_when_keys_exist(client, api_key):
    assert client.get("/health").status_code == 200


def test_model_listing_is_openai_shaped(client):
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "spam-detector-v1"


# ── Classification ───────────────────────────────────────────────────────────

def test_obvious_spam_is_labelled_spam(client):
    body = client.post("/v1/classify", json={"text": SPAM_TEXT}).json()
    assert_valid_classification(body)
    assert body["label"] == "SPAM"
    assert body["spam_prob"] > 0.95


def test_ordinary_correspondence_is_labelled_ham(client):
    body = client.post("/v1/classify", json={"text": HAM_TEXT}).json()
    assert_valid_classification(body)
    assert body["label"] == "HAM"


def test_same_text_gives_the_same_answer(client):
    first = client.post("/v1/classify", json={"text": SPAM_TEXT}).json()
    second = client.post("/v1/classify", json={"text": SPAM_TEXT}).json()
    assert first == second


def test_default_response_has_no_explanation_fields(client):
    body = client.post("/v1/classify", json={"text": SPAM_TEXT}).json()
    assert "signals" not in body and "inference_ms" not in body


def test_explain_adds_signals_and_timing(client):
    text = "URGENT! You are a WINNER. Claim your FREE prize: http://win.xyz/claim verify your account immediately"
    body = client.post("/v1/classify", json={"text": text, "explain": True}).json()
    signals = body["signals"]
    assert {"free", "winner", "prize", "claim"} <= set(signals["spam_keywords"])
    assert "urgent" in signals["urgency_keywords"]
    assert "verify your account" in signals["phishing_keywords"]
    assert signals["url_count"] == 1
    assert signals["exclamations"] == 1
    assert body["inference_ms"] >= 0


def test_keywords_match_whole_words_only(client):
    body = client.post("/v1/classify", json={"text": "freedom is wonderful and she won't come", "explain": True}).json()
    assert body["signals"]["spam_keywords"] == []


# ── Threshold ────────────────────────────────────────────────────────────────

def test_threshold_moves_the_label_but_not_the_probability(client):
    base = client.post("/v1/classify", json={"text": SPAM_TEXT}).json()
    strict = client.post("/v1/classify", json={"text": SPAM_TEXT, "threshold": 1.0}).json()
    loose = client.post("/v1/classify", json={"text": HAM_TEXT, "threshold": 0.0}).json()
    assert strict["spam_prob"] == base["spam_prob"]
    assert strict["label"] == "HAM" or base["spam_prob"] == 1.0
    assert loose["label"] == "SPAM"


@pytest.mark.parametrize("threshold", [-0.1, 1.5, "high"])
def test_threshold_outside_zero_to_one_is_rejected(client, threshold):
    assert client.post("/v1/classify", json={"text": "x", "threshold": threshold}).status_code == 422


# ── Edge-case inputs ─────────────────────────────────────────────────────────

EDGE_TEXTS = {
    "empty string": "",
    "whitespace only": "   \n\t  ",
    "single character": "a",
    "digits and symbols": "0000 1111 !!! ??? ### $$$",
    "non-english and emoji": "வணக்கம் நாளை காலை கூட்டம் உள்ளது 🙏",
    "links only": "http://example.com/a?b=1 https://example.org www.example.net",
    "raw html": "<html><body><p>Welcome</p><a href='https://app.example.com'>Open</a></body></html>",
    "quotes and newlines": 'She said "see you at 5",\r\nthen left.\n\nBye',
    "control characters": "hello\x00world\x07\x1b[31m",
    "very long": "meeting notes attached please review " * 6000,
    "one enormous word": "a" * 50000,
}


@pytest.mark.parametrize("name", sorted(EDGE_TEXTS))
def test_edge_case_text_is_classified_without_error(client, name):
    response = client.post("/v1/classify", json={"text": EDGE_TEXTS[name]})
    assert response.status_code == 200, response.text
    assert_valid_classification(response.json())


@pytest.mark.parametrize("name", ["empty string", "digits and symbols", "non-english and emoji", "links only"])
def test_unreadable_text_is_an_abstention_not_a_score(client, name):
    body = client.post("/v1/classify", json={"text": EDGE_TEXTS[name]}).json()
    assert body["low_evidence"] is True
    assert body["label"] == "HAM" and body["spam_prob"] == 0.5


@pytest.mark.parametrize("text,evidence", [
    ("您的账户已被暂停 请立即验证 https://bafybeigd.ipfs.dweb.link/login.html", "links to dweb.link"),
    ("Ваш аккаунт заблокирован https://pub-9f3a.r2.dev/verify", "links to r2.dev"),
    ("தயவுசெய்து சரிபார்க்கவும் http://185.12.4.9/secure", "links to a raw IP address"),
    ("請確認 https://cloudflare-ipfs.com/ipfs/bafybeigd/index.html", "links to an IPFS gateway"),
])
def test_unreadable_mail_with_phishing_links_is_suspicious_not_ignored(client, text, evidence):
    body = client.post("/v1/classify", json={"text": text}).json()
    assert body["low_evidence"] is True and body["evidence"] == evidence
    assert body["label"] == "SPAM" and body["spam_prob"] == 0.9
    # Under the 0.99 bar, so mail Gmail has categorised is never acted on.
    assert body["spam_prob"] < 0.99


@pytest.mark.parametrize("text", [
    "您好 会议改到星期四 https://docs.google.com/document/d/1",
    "நன்றி https://github.com/apache/kafka/pull/1",
    "請參閱 https://mysite.vercel.app/notes",
])
def test_unreadable_mail_with_everyday_links_still_abstains(client, text):
    body = client.post("/v1/classify", json={"text": text}).json()
    assert body["low_evidence"] is True and "evidence" not in body
    assert body["label"] == "HAM" and body["spam_prob"] == 0.5


def test_a_low_threshold_cannot_turn_an_abstention_into_spam(client):
    body = client.post("/v1/classify", json={"text": EDGE_TEXTS["non-english and emoji"], "threshold": 0.1}).json()
    assert body["label"] == "HAM"


def test_readable_english_is_not_flagged(client):
    body = client.post("/v1/classify", json={"text": "Can we move our meeting to Thursday afternoon please"}).json()
    assert "low_evidence" not in body


@pytest.mark.parametrize("body", [{}, {"text": None}, {"text": 123}, {"text": ["a", "b"]}, {"message": "hi"}])
def test_missing_or_wrongly_typed_text_is_rejected(client, body):
    assert client.post("/v1/classify", json=body).status_code == 422


def test_a_body_that_is_not_json_is_rejected(client):
    response = client.post("/v1/classify", content="not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 422


# ── Batch ────────────────────────────────────────────────────────────────────

def test_batch_matches_single_calls_in_order(client):
    texts = [SPAM_TEXT, HAM_TEXT, "", "see you at 3pm"]
    singles = [client.post("/v1/classify", json={"text": t}).json() for t in texts]
    batch = client.post("/v1/classify-batch", json={"texts": texts}).json()["results"]
    assert len(batch) == len(texts)
    for one, many in zip(singles, batch):
        assert_valid_classification(many)
        assert many["label"] == one["label"]
        assert abs(many["spam_prob"] - one["spam_prob"]) < 1e-3


def test_empty_batch_returns_no_results(client):
    assert client.post("/v1/classify-batch", json={"texts": []}).json() == {"results": []}


def test_batch_accepts_the_maximum_size(client, api_server):
    response = client.post("/v1/classify-batch", json={"texts": ["hello"] * api_server.MAX_BATCH})
    assert response.status_code == 200
    assert len(response.json()["results"]) == api_server.MAX_BATCH


def test_batch_over_the_maximum_is_rejected(client, api_server):
    response = client.post("/v1/classify-batch", json={"texts": ["x"] * (api_server.MAX_BATCH + 1)})
    assert response.status_code == 422


# ── OpenAI-compatible endpoint ───────────────────────────────────────────────

def test_chat_completions_wraps_a_classification(client):
    response = client.post("/v1/chat/completions", json={"messages": [
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": SPAM_TEXT},
    ]})
    body = response.json()
    assert body["object"] == "chat.completion"
    content = json.loads(body["choices"][0]["message"]["content"])
    assert content["label"] == "SPAM"
    assert content["action"] == "move_to_spam"


def test_chat_completions_classifies_the_last_user_message(client):
    response = client.post("/v1/chat/completions", json={"messages": [
        {"role": "user", "content": SPAM_TEXT},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": HAM_TEXT},
    ]})
    assert json.loads(response.json()["choices"][0]["message"]["content"])["label"] == "HAM"


def test_chat_completions_without_a_user_message_is_a_400(client):
    response = client.post("/v1/chat/completions", json={"messages": [{"role": "system", "content": "x"}]})
    assert response.status_code == 400


# ── Authentication ───────────────────────────────────────────────────────────

PROTECTED = [
    ("post", "/v1/classify", {"text": "hi"}),
    ("post", "/v1/classify-batch", {"texts": ["hi"]}),
    ("post", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("get", "/v1/models", None),
    ("get", "/v1/stats", None),
    ("get", "/v1/model", None),
    ("get", "/v1/keys", None),
    ("get", "/feedback/stats", None),
    ("get", "/feedback/history", None),
    ("post", "/feedback", {"text": "x", "correct_label": "HAM", "predicted_label": "HAM"}),
]


def call(client, method, path, body, headers=None):
    if method == "get":
        return client.get(path, headers=headers)
    return client.post(path, json=body, headers=headers)


@pytest.mark.parametrize("method,path,body", PROTECTED)
def test_open_while_no_keys_exist(client, method, path, body):
    assert call(client, method, path, body).status_code == 200


@pytest.mark.parametrize("method,path,body", PROTECTED)
def test_key_required_once_one_exists(client, api_key, method, path, body):
    assert call(client, method, path, body).status_code == 401
    assert call(client, method, path, body, {"Authorization": "Bearer sk-spam-wrong"}).status_code == 401
    assert call(client, method, path, body, {"Authorization": f"Bearer {api_key}"}).status_code == 200


def test_key_without_the_bearer_prefix_is_rejected(client, api_key):
    response = client.post("/v1/classify", json={"text": "hi"}, headers={"Authorization": api_key})
    assert response.status_code == 401


def test_deactivated_key_is_rejected(client, api_key):
    keys = key_store.load_api_keys()
    keys[api_key]["active"] = False
    key_store.save_api_keys(keys)
    response = client.post("/v1/classify", json={"text": "hi"}, headers={"Authorization": f"Bearer {api_key}"})
    assert response.status_code == 401


def test_revoked_key_stops_working(client, api_key, auth):
    other = key_store.generate_api_key("other")
    assert client.post("/v1/classify", json={"text": "hi"}, headers=auth).status_code == 200
    key_store.revoke_api_key(api_key)
    assert client.post("/v1/classify", json={"text": "hi"}, headers=auth).status_code == 401
    assert client.post("/v1/classify", json={"text": "hi"}, headers={"Authorization": f"Bearer {other}"}).status_code == 200


def test_an_unreadable_key_store_closes_the_api_rather_than_opening_it(client):
    with open(key_store.API_KEYS_FILE, "w", encoding="utf-8") as f:
        f.write("{corrupt")
    assert client.post("/v1/classify", json={"text": "hi"}).status_code == 503


def test_key_listing_never_shows_a_full_key(client, api_key, auth):
    response = client.get("/v1/keys", headers=auth)
    assert api_key not in response.text
    (masked, record), = response.json().items()
    assert masked.startswith("sk-spam-") and "..." in masked
    assert record["name"] == "tests" and record["active"] is True
    assert record["requests"] >= 1


# ── Dashboard endpoints ──────────────────────────────────────────────────────

def test_stats_shape_and_consistency(client):
    client.post("/v1/classify", json={"text": SPAM_TEXT})
    body = client.get("/v1/stats?days=7&recent=5").json()
    assert body["period_days"] == 7
    assert body["total"] >= 1
    assert body["spam"] + body["ham"] == body["total"]
    assert len(body["daily"]) == 7
    assert sum(day["total"] for day in body["daily"]) == body["total"]
    assert sum(bucket["count"] for bucket in body["confidence_distribution"]) == body["total"]
    assert len(body["recent"]) <= 5


def test_stats_never_contains_email_text(client):
    marker = "zzuniquemarkerzz"
    client.post("/v1/classify", json={"text": f"hello {marker} world"})
    assert marker not in client.get("/v1/stats?recent=500").text


@pytest.mark.parametrize("query", ["days=0", "days=366", "recent=-1", "recent=501", "days=abc"])
def test_stats_rejects_out_of_range_parameters(client, query):
    assert client.get(f"/v1/stats?{query}").status_code == 422


def test_model_endpoint_describes_the_served_model(client):
    body = client.get("/v1/model").json()
    assert body["model_type"] == "baseline"
    assert body["architecture"] == "BiLSTM"
    assert body["loaded"] is True and body["trained"] is True
    assert body["dataset"]["file"].startswith("processed_data_clean")
    if body["metrics"] is not None:   # only present for the exact file they were measured on
        assert 0.9 < body["metrics"]["accuracy"] <= 1.0


# ── Feedback ─────────────────────────────────────────────────────────────────

def test_feedback_is_stored_and_counted(client, state_dir):
    before = client.get("/feedback/stats").json().get("total", 0)
    response = client.post("/feedback", json={
        "text": "Subject: lunch From: bob@example.com see you at noon",
        "correct_label": "HAM", "predicted_label": "SPAM", "email_id": "fb-1",
    })
    body = response.json()
    assert body["stored"] is True and body["was_wrong"] is True
    assert client.get("/feedback/stats").json()["total"] == before + 1
    assert os.path.exists(os.path.join(state_dir, "feedback_store.jsonl"))


@pytest.mark.parametrize("label", ["MAYBE", "", "2", "spam!"])
def test_feedback_with_an_unknown_label_is_a_400(client, label):
    response = client.post("/feedback", json={"text": "x", "correct_label": label, "predicted_label": "HAM"})
    assert response.status_code == 400


def test_feedback_marks_the_matching_prediction(client):
    client.post("/v1/classify", json={"text": SPAM_TEXT, "email_id": "join-1"})
    client.post("/feedback", json={"text": SPAM_TEXT, "correct_label": "SPAM", "predicted_label": "SPAM", "email_id": "join-1"})
    recent = client.get("/v1/stats?recent=500").json()["recent"]
    row = next(r for r in recent if r["email_id"] == "join-1")
    assert row["correct_label"] == "SPAM"


def test_retrain_is_skipped_below_the_threshold(client):
    assert client.post("/feedback/retrain").json()["status"] == "skipped"


def test_retrain_rejects_an_unknown_model_type(client):
    assert client.post("/feedback/retrain?model_type=bogus").status_code == 400


# ── Runtime files ────────────────────────────────────────────────────────────

def test_predictions_are_logged_to_the_state_directory(client, api_server, state_dir):
    client.post("/v1/classify", json={"text": "hello"})
    assert str(api_server.prediction_logger.path) == os.path.join(state_dir, "predictions.jsonl")
    assert os.path.getsize(api_server.prediction_logger.path) > 0


# ── Hardening ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("origin,allowed", [
    ("http://127.0.0.1:5173", True),
    ("http://localhost:4173", True),
    ("https://evil.example", False),
    ("http://127.0.0.1.evil.example", False),
])
def test_browsers_may_call_only_from_this_machine(client, origin, allowed):
    response = client.get("/health", headers={"Origin": origin})
    assert ("access-control-allow-origin" in response.headers) is allowed


def test_security_headers_are_set(client):
    headers = client.get("/health").headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "cache-control" in client.get("/auth/config").headers


def test_an_oversized_request_is_refused(client, api_server):
    response = client.post("/v1/classify", json={"text": "x" * (api_server.MAX_BODY_BYTES + 1)})
    assert response.status_code == 413


def test_too_many_sign_in_attempts_from_one_address_are_refused(client):
    import accounts

    body = {"email": "a@example.com", "password": "wrong password"}
    codes = [client.post("/auth/login", json=dict(body, email=f"u{i}@example.com")).status_code
             for i in range(accounts.MAX_ATTEMPTS_PER_MINUTE + 1)]
    assert codes[0] == 401 and codes[-1] == 429


def _exhaust(client, forwarded_for):
    import accounts

    headers = {"X-Forwarded-For": forwarded_for}
    return [client.post("/auth/login", json={"email": f"u{i}@example.com", "password": "wrong password"}, headers=headers).status_code
            for i in range(accounts.MAX_ATTEMPTS_PER_MINUTE + 1)]


def test_behind_a_trusted_proxy_each_client_has_its_own_limit(client, api_server, monkeypatch):
    monkeypatch.setattr(api_server, "TRUSTED_PROXIES", {"testclient"})
    assert _exhaust(client, "203.0.113.7")[-1] == 429
    other = client.post("/auth/login", json={"email": "x@example.com", "password": "wrong password"},
                        headers={"X-Forwarded-For": "198.51.100.2"})
    assert other.status_code == 401


def test_a_forged_forwarded_for_header_is_ignored(client, api_server, monkeypatch):
    monkeypatch.setattr(api_server, "TRUSTED_PROXIES", set())
    # Each request claims a new address, but they all come from one client.
    import accounts
    codes = [client.post("/auth/login", json={"email": f"u{i}@example.com", "password": "wrong password"},
                         headers={"X-Forwarded-For": f"203.0.113.{i}"}).status_code
             for i in range(accounts.MAX_ATTEMPTS_PER_MINUTE + 1)]
    assert codes[-1] == 429


def test_the_client_is_the_last_hop_our_proxy_did_not_add(api_server, monkeypatch):
    from starlette.requests import Request

    monkeypatch.setattr(api_server, "TRUSTED_PROXIES", {"127.0.0.1", "10.0.0.5"})
    scope = {"type": "http", "client": ("127.0.0.1", 1), "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.7, 10.0.0.5")]}
    # 6.6.6.6 was written by the client itself; 203.0.113.7 is who reached our proxy.
    assert api_server.client_address(Request(scope)) == "203.0.113.7"
