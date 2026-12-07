"""
api_server.py - OpenAI-compatible REST API for your spam detection model.

Exposes:
  POST /v1/chat/completions   ← n8n "OpenAI Chat Model" node points here
  POST /v1/classify           ← direct classification endpoint
  POST /v1/classify-batch     ← many texts in one call (browser extension)
  POST /v1/check-link         ← URL heuristics (site demo panel)
  POST /v1/check-image        ← image heuristics + OCR (site demo panel)
  POST /feedback              ← submit a correction   (see feedback_loop.py)
  GET  /feedback/stats|history, POST /feedback/retrain
  GET  /v1/stats              ← prediction-log summary for the web dashboards
  GET  /v1/model              ← the served model, its corpus and test metrics
  GET  /v1/models             ← model listing (required by OpenAI-compatible clients)
  GET  /v1/keys               ← masked key listing (admin)
  /auth/*                     ← website sign-in: config, register, login, logout, me, password
  /admin/users                ← website account management (admin)
  GET  /admin/logs|notifications ← the server's event log (admin)
  GET  /v1/inbox/scan|status  ← scan the signed-in account's own Gmail (or its n8n workflow)
  /v1/gmail/*                 ← connect, check or disconnect the signed-in account's Gmail
  GET  /health                ← health check

Callers authenticate with an API key (n8n, the extension, scripts) or a
website session token (accounts.py), both as "Authorization: Bearer ...".

Every classification is logged to outputs/monitoring/predictions.jsonl for
monitoring.py.

n8n Configuration:
  - Credential type : "OpenAI API"
  - Base URL        : http://YOUR_SERVER_IP:8000
  - API Key         : (the key from api_keys.json)
  - Model           : spam-detector-v1

Run:
  python api_server.py
  python api_server.py --port 8000 --model baseline
"""

import os
import re
import sys
import json
import uuid
import time
import argparse
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlencode, urlsplit

# ── FastAPI ──────────────────────────────────────────────────────────────────
from fastapi import FastAPI, HTTPException, Depends, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import requests
import uvicorn

# ── Project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import config
from src.predict import SpamPredictor
from src import model_info
from link_image_checker import LinkImageChecker, address_problem
from key_store import (
    API_KEYS_FILE, load_api_keys, is_active, generate_api_key,
    load_usage, record_request, request_count,
)
import accounts
import event_log
import gmail_link
from feedback_loop import get_feedback_router, RetrainManager
from monitoring import PredictionLogger, MonitoringStats
from email_features import URGENCY_KEYWORDS, SPAM_KEYWORDS, PHISHING_KEYWORDS

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("spam-api")

# ── Auth dependency ───────────────────────────────────────────────────────────
bearer_scheme = HTTPBearer(auto_error=False)

# Whether people can create their own website accounts. Off unless the server
# is started with --open-signup; admins can always add users.
SIGNUP_OPEN = False


@dataclass
class Caller:
    """
    Who made a request. "key" is an API key (n8n, the extension, scripts),
    "session" a person signed in to the website, "dev" an open server that has
    neither keys nor accounts yet. key_owner is the website account an API key
    belongs to, if any: the key of one person's n8n workflow.
    """
    kind: str
    user: Optional[dict] = None
    token: str = ""
    key_owner: Optional[int] = None

    @property
    def is_admin(self) -> bool:
        # An unowned API key is created by whoever runs the server, so it
        # carries full access; everyone else is limited by their role.
        if self.kind == "session":
            return self.user["role"] == "admin"
        return self.key_owner is None

    @property
    def account_id(self) -> Optional[int]:
        """The website account this request counts for, if any."""
        return self.user["id"] if self.user else self.key_owner


def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)) -> Caller:
    token = credentials.credentials if credentials else ""
    if token.startswith(accounts.SESSION_PREFIX):
        user = accounts.user_for_token(token)
        if user is None:
            raise HTTPException(status_code=401, detail="Your session has expired. Sign in again.")
        return Caller("session", user, token)
    try:
        keys = load_api_keys()
    except (json.JSONDecodeError, OSError) as e:
        # Never fall through to dev mode here: an unreadable key store must
        # not silently turn into open access.
        log.error(f"Cannot read {API_KEYS_FILE}: {e}")
        raise HTTPException(status_code=503, detail="API key store unreadable.")
    if not keys and not accounts.has_users():
        # No keys and no accounts configured → open access (dev mode)
        return Caller("dev")
    if not token or token not in keys or not is_active(keys[token]):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    record_request(token)
    return Caller("key", token=token, key_owner=keys[token].get("user_id"))


def require_admin(caller: Caller = Depends(verify_api_key)) -> Caller:
    if not caller.is_admin:
        raise HTTPException(status_code=403, detail="Only an admin can do this.")
    return caller


def require_account_admin(caller: Caller = Depends(require_admin)) -> Caller:
    # Dev mode means no keys and no accounts. Letting it manage accounts would
    # let anyone who reaches the server create the first admin; that is only
    # done on the command line.
    if caller.kind == "dev":
        raise HTTPException(
            status_code=401,
            detail="No accounts exist yet. Create the first admin with: python manage_users.py add EMAIL --admin",
        )
    return caller


def require_session(caller: Caller = Depends(verify_api_key)) -> Caller:
    if caller.kind != "session":
        raise HTTPException(status_code=400, detail="This needs a signed-in user, not an API key.")
    return caller

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str          # "user" | "assistant" | "system"
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "spam-detector-v1"
    messages: list[ChatMessage]
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 256
    stream: Optional[bool] = False

class ClassifyRequest(BaseModel):
    text: str
    threshold: float = Field(0.5, ge=0, le=1)   # spam_prob at or above this is SPAM
    email_id: str = ""      # optional; lets POST /feedback update the prediction log
    explain: bool = False   # also return the keyword signals found in the text

# Upper bound per call — the extension sends at most 40 rows at a time.
MAX_BATCH = 256

class ClassifyBatchRequest(BaseModel):
    texts: list[str] = Field(max_length=MAX_BATCH)
    threshold: float = Field(0.5, ge=0, le=1)

class CheckLinkRequest(BaseModel):
    url: str

class CheckImageRequest(BaseModel):
    image_url: str          # public image URL

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Spam Detection API",
    description="OpenAI-compatible API for your trained spam classifier.",
    version="1.0.0",
)

# Browsers may call the API only from this machine, plus any origins listed in
# CYBERASTRYX_ALLOWED_ORIGINS (comma-separated) for a site hosted elsewhere.
# n8n, scripts and the extension's service worker are not subject to CORS.
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("CYBERASTRYX_ALLOWED_ORIGINS", "").split(",") if o.strip()]
MAX_BODY_BYTES = 5 * 1024 * 1024

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def harden(request: Request, call_next):
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413, content={"detail": "Request too large."})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith(("/auth", "/admin")):
        response.headers["Cache-Control"] = "no-store"
    return response

# Global predictor (loaded once at startup, swapped after a feedback retrain)
predictor: Optional[SpamPredictor] = None
link_checker: Optional[LinkImageChecker] = None
MODEL_TYPE = "baseline"   # overridden by --model arg
prediction_logger = PredictionLogger()


def _require_predictor() -> SpamPredictor:
    # Read the global once, so a hot-swap mid-request can't split one request
    # across two models.
    current = predictor
    if current is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    return current


def _log_predictions(texts: list, results: list, elapsed_ms: float, email_ids: list = None, user_id: int = None):
    """Record predictions for monitoring.py. Never fails the request."""
    per_item_ms = elapsed_ms / max(len(texts), 1)
    for i, (text, r) in enumerate(zip(texts, results)):
        try:
            prediction_logger.log(
                text=text,
                spam_prob=r["spam_prob"],
                label=r["label"],
                confidence=r["confidence"],
                model_type=MODEL_TYPE,
                response_ms=per_item_ms,
                email_id=(email_ids[i] if email_ids else ""),
                user_id=user_id,
            )
        except OSError as e:
            log.warning(f"Could not write prediction log: {e}")
            return


_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def _text_signals(text: str) -> dict:
    """
    Rule-based signals shown next to a verdict. These are the phrase lists
    from email_features.py matched against the text; they describe the email,
    they are not what the model based its score on.
    """
    lowered = text.lower()

    def found(phrases):
        # Whole words only, with the apostrophe counted as part of a word:
        # "won" must not match "wonderful" or "won't".
        return [p for p in phrases if re.search(r"(?<![a-z0-9'])" + re.escape(p) + r"(?![a-z0-9'])", lowered)]

    letters = [c for c in text if c.isalpha()]
    return {
        "spam_keywords"    : found(SPAM_KEYWORDS),
        "urgency_keywords" : found(URGENCY_KEYWORDS),
        "phishing_keywords": found(PHISHING_KEYWORDS),
        "url_count"        : len(_URL_RE.findall(text)),
        "caps_ratio"       : round(sum(c.isupper() for c in letters) / len(letters), 3) if letters else 0.0,
        "exclamations"     : text.count("!"),
    }


def _reload_predictor(model_type: str):
    """Called by the feedback router once a background retrain succeeds."""
    global predictor
    if model_type != MODEL_TYPE:
        log.info(f"Retrained {model_type}, but serving {MODEL_TYPE}; nothing to reload.")
        return
    try:
        predictor = SpamPredictor(model_type=MODEL_TYPE)
        log.info("Retrained model loaded; now serving the new weights.")
        event_log.record("INFO", "model", "Now serving the retrained model")
    except Exception as e:
        log.error(f"Retrained model failed to load; still serving the old one: {e}")
        event_log.record("ERROR", "model", f"Retrained model failed to load; still serving the old one: {e}")


# Feedback writes training data, so every route in it requires a valid key.
app.include_router(
    get_feedback_router(
        on_feedback=prediction_logger.update_correct_label,
        on_retrained=_reload_predictor,
        require_admin=require_admin,
    ),
    dependencies=[Depends(verify_api_key)],
)


@app.on_event("startup")
async def startup():
    global predictor, link_checker
    log.info(f"Loading {MODEL_TYPE} spam detector...")
    try:
        predictor = SpamPredictor(model_type=MODEL_TYPE)
        log.info("Model loaded successfully.")
        event_log.record("INFO", "model", f"Server started, serving the {MODEL_TYPE} model")
    except Exception as e:
        log.error(f"Failed to load model: {e}")
        event_log.record("ERROR", "model", f"The {MODEL_TYPE} model failed to load: {e}")
        log.warning("API will start but /v1/chat/completions will return 503 until model is ready.")

    # Link + image checker (always available, model-independent)
    # public_only: never fetch this machine, its local network, or a local file.
    link_checker = LinkImageChecker(use_model=False, public_only=True)
    log.info("Link/image checker ready.")

    global gmail_labeller
    if GMAIL_POLL_SEC > 0 and predictor is not None:
        gmail_labeller = gmail_link.Labeller(_classify_any, GMAIL_POLL_SEC)
        gmail_labeller.start()
        log.info(f"Labelling new spam in connected Gmail accounts every {GMAIL_POLL_SEC:g}s.")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status"      : "ok" if predictor else "model_not_loaded",
        "model_type"  : MODEL_TYPE,
        "timestamp"   : datetime.utcnow().isoformat(),
    }


@app.get("/v1/models")
def list_models(caller: Caller = Depends(verify_api_key)):
    """Required by OpenAI-compatible clients like n8n."""
    return {
        "object": "list",
        "data": [
            {
                "id"      : "spam-detector-v1",
                "object"  : "model",
                "created" : 1700000000,
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(
    body: ChatCompletionRequest,
    caller: Caller = Depends(verify_api_key),
):
    """
    OpenAI-compatible chat completions endpoint.

    n8n sends the email text as the last user message.
    We classify it and return a structured JSON response that your
    n8n 'If' node can read via the 'message.content' field.

    Response JSON (inside content):
        {
            "label": "SPAM" | "HAM",
            "spam_prob": 0.97,
            "ham_prob": 0.03,
            "confidence": 0.97,
            "action": "move_to_spam" | "keep_in_inbox"
        }
    """
    model = _require_predictor()

    # Extract the email text from the last user message
    user_messages = [m for m in body.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found.")

    email_text = user_messages[-1].content
    log.info(f"Classifying [{len(email_text)} chars]: {email_text[:80]}...")

    # Classify
    start = time.perf_counter()
    result = model.predict(email_text)
    _log_predictions([email_text], [result], (time.perf_counter() - start) * 1000, user_id=caller.account_id)
    result["action"] = "move_to_spam" if result["label"] == "SPAM" else "keep_in_inbox"
    result["model"]  = MODEL_TYPE

    # Format as OpenAI response
    response_text = json.dumps(result)

    return {
        "id"     : f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object" : "chat.completion",
        "created": int(time.time()),
        "model"  : body.model,
        "choices": [
            {
                "index"        : 0,
                "message"      : {
                    "role"   : "assistant",
                    "content": response_text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens"    : len(email_text.split()),
            "completion_tokens": len(response_text.split()),
            "total_tokens"     : len(email_text.split()) + len(response_text.split()),
        },
    }


@app.post("/v1/classify")
def classify(
    body: ClassifyRequest,
    caller: Caller = Depends(verify_api_key),
):
    """
    Direct classification endpoint (simpler than chat/completions).
    Use this if you switch to an HTTP Request node in n8n.
    """
    model = _require_predictor()

    start = time.perf_counter()
    result = model.predict(body.text, body.threshold)
    elapsed_ms = (time.perf_counter() - start) * 1000
    _log_predictions([body.text], [result], elapsed_ms, [body.email_id], caller.account_id)
    result["action"] = "move_to_spam" if result["label"] == "SPAM" else "keep_in_inbox"
    if body.explain:
        result["inference_ms"] = round(elapsed_ms, 1)
        result["signals"] = _text_signals(body.text)
    return result


@app.post("/v1/classify-batch")
def classify_batch(
    body: ClassifyBatchRequest,
    caller: Caller = Depends(verify_api_key),
):
    """
    Classify several texts in one model call. Used by the browser extension,
    which scores a whole page of Gmail rows at once.

    Returns {"results": [...]} with one /v1/classify-shaped result per text,
    in input order.
    """
    model = _require_predictor()

    start = time.perf_counter()
    results = model.predict_batch(body.texts, body.threshold)
    _log_predictions(body.texts, results, (time.perf_counter() - start) * 1000, user_id=caller.account_id)
    for r in results:
        r["action"] = "move_to_spam" if r["label"] == "SPAM" else "keep_in_inbox"
    return {"results": results}


def _require_public(url: str):
    """
    The checks fetch from this machine, so an address here or on the local
    network (n8n, this API, a router) or a file path is refused outright.
    Redirects to such addresses are refused hop by hop inside the checker.
    """
    problem = address_problem(url.strip())
    if problem:
        raise HTTPException(status_code=400, detail=problem)


@app.post("/v1/check-link")
def check_link(
    body: CheckLinkRequest,
    caller: Caller = Depends(verify_api_key),
):
    """
    Scan a URL for spam/phishing signals.

    n8n: HTTP Request node → POST /v1/check-link
    Body: { "url": "http://suspicious.xyz/claim" }

    Returns:
        verdict      : SPAM | PHISHING | SUSPICIOUS | CLEAN
        risk_score   : 0-100
        signals      : list of triggered signals with weights
    """
    _require_public(body.url)
    result = link_checker.check_url(body.url)
    d = result.to_dict()
    d["is_spam"] = result.verdict in ("SPAM", "PHISHING")
    d["action"]  = "block" if d["is_spam"] else "allow"
    return d


@app.post("/v1/check-image")
def check_image(
    body: CheckImageRequest,
    caller: Caller = Depends(verify_api_key),
):
    """
    Scan an image URL for visual spam signals + OCR text classification.

    n8n: HTTP Request node → POST /v1/check-image
    Body: { "image_url": "https://cdn.example.com/promo.jpg" }

    Returns:
        verdict      : SPAM | SUSPICIOUS | CLEAN
        risk_score   : 0-100
        signals      : list of triggered signals with weights
        ocr_text     : text extracted from the image
    """
    _require_public(body.image_url)
    result = link_checker.check_image(body.image_url)
    d = result.to_dict()
    d["is_spam"] = result.verdict in ("SPAM", "PHISHING")
    d["action"]  = "block" if d["is_spam"] else "allow"
    d["ocr_text"] = (result.details.get("ocr") or {}).get("ocr_text", "")
    return d


@app.get("/v1/stats")
def stats(
    days: int = Query(30, ge=1, le=365),
    recent: int = Query(50, ge=0, le=500),
    caller: Caller = Depends(verify_api_key),
):
    """
    Summary of the prediction log for the web dashboards: totals, a daily
    series, the confidence distribution and the latest predictions. The log
    never holds email text, so neither does this. Admins see every account's
    predictions; anyone else sees their own.
    """
    scope = None if caller.is_admin else caller.account_id
    return MonitoringStats().dashboard(days=days, recent=recent, user_id=scope)


@app.get("/v1/model")
def model_details(caller: Caller = Depends(verify_api_key)):
    """
    The model being served: architecture, when it was trained, the corpus, and
    its held-out test metrics when they were recorded for this exact file.
    """
    info = model_info.describe(MODEL_TYPE)
    info["loaded"] = predictor is not None
    return info


@app.get("/v1/keys")
def list_keys(caller: Caller = Depends(require_admin)):
    """
    List API keys in masked form. Requires an API key or an admin session.

    Never returns a full key: CORS is open, so an unauthenticated version of
    this endpoint let any page the user visited read the key store outright.
    """
    keys = load_api_keys()
    usage = load_usage()
    return {
        f"{k[:12]}...{k[-4:]}": {
            "name"    : v.get("name"),
            "created" : v.get("created"),
            "requests": request_count(k, v, usage),
            "active"  : v.get("active", True),
        }
        for k, v in keys.items()
    }


# ── Website accounts ──────────────────────────────────────────────────────────
# Sign-in for people using the web site. See accounts.py.

class RegisterRequest(BaseModel):
    name: str = ""
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str
    remember: bool = False

class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str

class NewUserRequest(BaseModel):
    name: str = ""
    email: str
    password: str
    role: str = "user"

class UserUpdateRequest(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    active: Optional[bool] = None
    password: Optional[str] = None
    webhook_url: Optional[str] = None   # "" disconnects the inbox


@app.exception_handler(accounts.AccountError)
def _account_error(request: Request, exc: accounts.AccountError):
    return JSONResponse(status_code=exc.status, content={"detail": str(exc)})


@app.exception_handler(Exception)
def _server_error(request: Request, exc: Exception):
    event_log.record("ERROR", "server", f"{request.method} {request.url.path}: {type(exc).__name__}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _actor(caller: Caller) -> str:
    return caller.user["email"] if caller.user else "An API key"


@app.get("/auth/config")
def auth_config():
    """Unauthenticated: lets the sign-in page explain what is possible."""
    return {"has_users": accounts.has_users(), "signup_open": SIGNUP_OPEN}


# Behind a reverse proxy every request arrives from the proxy, so one address
# would share the sign-in limit among everyone. List the proxy's address in
# CYBERASTRYX_TRUSTED_PROXIES (comma-separated) and the limit counts the client
# it forwards for, from X-Forwarded-For. The header is believed only from those
# addresses: anyone else could write whatever they like in it.
TRUSTED_PROXIES = {p.strip() for p in os.environ.get("CYBERASTRYX_TRUSTED_PROXIES", "").split(",") if p.strip()}


def client_address(request: Request) -> str:
    address = request.client.host if request.client else "unknown"
    if address in TRUSTED_PROXIES:
        # The last hop not added by one of our proxies is the client.
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
        for hop in reversed(hops):
            if hop not in TRUSTED_PROXIES:
                return hop
    return address


def _limit_attempts(request: Request):
    address = client_address(request)
    if not accounts.allow_attempt(address):
        event_log.record("WARN", "auth", f"Too many sign-in attempts from {address}")
        raise HTTPException(status_code=429, detail="Too many attempts. Wait a minute and try again.")


@app.post("/auth/register", dependencies=[Depends(_limit_attempts)])
def register(body: RegisterRequest):
    if not accounts.has_users():
        raise HTTPException(
            status_code=403,
            detail="No accounts exist yet. Create the first admin with: python manage_users.py add EMAIL --admin",
        )
    if not SIGNUP_OPEN:
        raise HTTPException(status_code=403, detail="Sign-up is closed. Ask an admin to create your account.")
    user = accounts.create_user(body.email, body.name, body.password, role="user")
    event_log.record("INFO", "auth", f"{user['email']} signed up")
    return {"token": accounts.start_session(user["id"]), "user": user}


@app.post("/auth/login", dependencies=[Depends(_limit_attempts)])
def login(body: LoginRequest):
    try:
        token, user = accounts.sign_in(body.email, body.password, body.remember)
    except accounts.AccountError as e:
        event_log.record("WARN", "auth", f"Refused sign-in for {body.email[:100]}: {e}")
        raise
    event_log.record("INFO", "auth", f"{user['email']} signed in")
    return {"token": token, "user": user}


@app.post("/auth/logout")
def logout(caller: Caller = Depends(require_session)):
    accounts.end_session(caller.token)
    return {"ok": True}


@app.get("/auth/me")
def me(caller: Caller = Depends(require_session)):
    return caller.user


@app.post("/auth/password")
def change_password(body: PasswordChangeRequest, caller: Caller = Depends(require_session)):
    """Change your own password. Your other sessions are signed out."""
    return accounts.change_own_password(caller.user["id"], body.current_password, body.new_password, caller.token)


@app.get("/admin/users")
def admin_list_users(caller: Caller = Depends(require_account_admin)):
    return accounts.list_users()


@app.post("/admin/users")
def admin_create_user(body: NewUserRequest, caller: Caller = Depends(require_account_admin)):
    user = accounts.create_user(body.email, body.name, body.password, body.role)
    event_log.record("INFO", "accounts", f"{_actor(caller)} created {user['role']} {user['email']}")
    return user


@app.patch("/admin/users/{user_id}")
def admin_update_user(user_id: int, body: UserUpdateRequest, caller: Caller = Depends(require_account_admin)):
    """Rename, change role, (de)activate or set a new password. Deactivating or a new password signs the user out."""
    user = accounts.update_user(
        user_id, name=body.name, role=body.role, active=body.active,
        password=body.password, webhook_url=body.webhook_url,
    )
    changed = [f for f in ("name", "role", "active", "password", "webhook_url") if getattr(body, f) is not None]
    event_log.record("INFO", "accounts", f"{_actor(caller)} changed {', '.join(changed) or 'nothing'} for {user['email']}")
    return user


@app.delete("/admin/users/{user_id}")
def admin_delete_user(user_id: int, caller: Caller = Depends(require_account_admin)):
    email = accounts.get_user(user_id)["email"]
    gmail_token = gmail_link.stored_token(user_id)
    accounts.delete_user(user_id)
    gmail_link.revoke(gmail_token)      # its row went with the account
    event_log.record("INFO", "accounts", f"{_actor(caller)} deleted {email}")
    return {"deleted": user_id}


# ── Logs and notifications ────────────────────────────────────────────────────

_NOTIFICATION_TITLES = {
    "auth": "Refused sign-in", "inbox": "Inbox scan failed", "retrain": "Model retrain",
    "model": "Model problem", "server": "Server error",
}


@app.get("/admin/logs")
def admin_logs(
    limit: int = Query(200, ge=1, le=1000),
    level: Optional[str] = Query(None, pattern="^(INFO|WARN|ERROR)$"),
    caller: Caller = Depends(require_account_admin),
):
    return event_log.read(limit=limit, level=level)


@app.get("/admin/notifications")
def admin_notifications(caller: Caller = Depends(require_account_admin)):
    """What needs an admin's attention: problems, finished retrains, a retrain falling due."""
    items = []
    due, reason = RetrainManager().should_retrain()
    if due:
        items.append({
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "title": "Retrain due", "body": reason, "type": "info",
        })
    for e in event_log.read(limit=500):
        if e["level"] == "INFO" and e["source"] != "retrain":
            continue
        items.append({
            "ts"   : e["ts"],
            "title": _NOTIFICATION_TITLES.get(e["source"], e["source"].capitalize()),
            "body" : e["message"],
            "type" : "danger" if e["level"] == "ERROR" else "warning" if e["level"] == "WARN" else "success",
        })
        if len(items) >= 50:
            break
    return items


# ── Inbox scan ────────────────────────────────────────────────────────────────
# Each account's Gmail is read by its own copy of the n8n workflow. The site
# asks here, so one person can never name another's webhook, and the secret
# that n8n's Webhook node checks stays on this server.

SCAN_TIMEOUT_SEC = 170      # n8n classifies every email before it answers
WEBHOOK_SECRET_HEADER = "X-Cyberastryx-Secret"


def _n8n_is_up(webhook_url: Optional[str]) -> bool:
    if not webhook_url:
        return False
    try:
        parts = urlsplit(webhook_url)
        return requests.get(f"{parts.scheme}://{parts.netloc}/healthz", timeout=3).ok
    except requests.RequestException:
        return False


@app.get("/v1/inbox/status")
def inbox_status(caller: Caller = Depends(require_session)):
    """Cheap: never runs the workflow. configured is about this account's own inbox."""
    own = caller.user["webhook_url"]
    gmail = gmail_link.status(caller.user["id"])
    return {
        "configured": bool(own) or gmail["connected"],
        "n8n_up": _n8n_is_up(own or accounts.any_webhook()),
        "gmail": gmail,
    }


@app.get("/v1/inbox/scan")
def inbox_scan(
    limit: int = Query(10, ge=1, le=50),
    filter: str = Query("INBOX", max_length=40),
    caller: Caller = Depends(require_session),
):
    """Scan the signed-in account's inbox through its n8n workflow. Read-only."""
    def failed(status: int, detail: str) -> HTTPException:
        event_log.record("WARN", "inbox", f"Scan for {caller.user['email']}: {detail}")
        return HTTPException(status_code=status, detail=detail)

    if gmail_link.is_connected(caller.user["id"]):
        try:
            return gmail_link.scan(caller.user["id"], limit, filter, _classify_for(caller.user["id"]))
        except accounts.AccountError as e:
            raise failed(e.status, str(e))

    url = caller.user["webhook_url"]
    if not url:
        raise HTTPException(status_code=409, detail="Connect your Gmail first: click Connect Gmail on the Inbox Scanner page.")
    try:
        res = requests.get(
            url,
            params={"limit": limit, "filter": filter},
            headers={WEBHOOK_SECRET_HEADER: accounts.webhook_secret()},
            timeout=SCAN_TIMEOUT_SEC,
        )
    except requests.Timeout:
        raise failed(504, "The scan took too long. Try fewer emails.")
    except requests.RequestException:
        raise failed(502, "Cannot reach n8n. Start it, then scan again.")

    if res.status_code in (401, 403):
        raise failed(502, "n8n refused the scan: the webhook secret in its Header Auth credential does not match.")
    if res.status_code == 404:
        raise failed(502, "n8n has no such webhook. Check that this account's workflow is published and its address is right.")
    if not res.ok:
        raise failed(502, f"n8n returned HTTP {res.status_code}. Open n8n > Executions to see which node failed.")
    if not res.text.strip():
        # n8n answers with an empty 200 when a node in the workflow fails.
        raise failed(502, "The n8n workflow failed partway through. Open n8n > Executions to see which node failed.")
    try:
        data = res.json()
    except ValueError:
        raise failed(502, "n8n returned something that is not JSON.")
    if isinstance(data, list):
        return data
    return data.get("emails") or data.get("results") or []


# ── Gmail, connected by each person ───────────────────────────────────────────
# The account a request acts on is always the signed-in one: no endpoint here
# takes an account id, so nobody can connect, read or disconnect another
# person's Gmail. See gmail_link.py.

GMAIL_POLL_SEC = float(os.environ.get("CYBERASTRYX_GMAIL_POLL_SEC", "60"))
gmail_labeller = None
_SITE_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")


def _classify_for(user_id: int):
    """classify(texts, email_ids) for gmail_link, logged against user_id."""
    def classify(texts: list, email_ids: list):
        model = _require_predictor()
        start = time.perf_counter()
        results = model.predict_batch(texts)
        _log_predictions(texts, results, (time.perf_counter() - start) * 1000, email_ids, user_id)
        return results
    return classify


def _classify_any(texts: list, email_ids: list, user_id: int):
    return _classify_for(user_id)(texts, email_ids)


def _site_address(url: str) -> Optional[str]:
    """url if it is a page of the website (the CORS rule), else None. Stops open redirects."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    origin = f"{parts.scheme}://{parts.netloc}"
    if parts.scheme in ("http", "https") and (_SITE_RE.match(origin) or origin in ALLOWED_ORIGINS):
        return f"{origin}{parts.path or '/'}"
    return None


class GmailConnectRequest(BaseModel):
    return_to: str = Field(..., max_length=500, description="The website page to come back to")


@app.get("/v1/gmail/status")
def gmail_status(caller: Caller = Depends(require_session)):
    return gmail_link.status(caller.user["id"])


@app.post("/v1/gmail/connect")
def gmail_connect(body: GmailConnectRequest, caller: Caller = Depends(require_session)):
    """The Google sign-in address to send the browser to."""
    site = _site_address(body.return_to)
    if site is None:
        raise HTTPException(status_code=400, detail="return_to must be a page of this website.")
    return {"url": gmail_link.start(caller.user["id"], site)}


_CALLBACK_EVENTS = {
    "connected": ("INFO", "connected Gmail {address}"),
    "denied": ("INFO", "cancelled connecting Gmail"),
    "scope": ("WARN", "connected Gmail without allowing access to it"),
    "taken": ("WARN", "tried to connect {address}, which another account has connected"),
    "failed": ("WARN", "could not connect Gmail: Google refused the sign-in"),
}


@app.get("/v1/gmail/callback", include_in_schema=False)
def gmail_callback(state: str = "", code: str = "", error: str = ""):
    """Google sends the browser here after its sign-in page. No bearer token: the state is the proof."""
    return_to, outcome, address, user_id = gmail_link.finish(state, code, error)
    if return_to is None:
        return HTMLResponse(
            "<p>This Gmail sign-in has expired or was already used. Go back to Cyberastryx and click "
            "<b>Connect Gmail</b> again.</p>", status_code=400,
        )
    level, message = _CALLBACK_EVENTS[outcome]
    event_log.record(level, "gmail", f"{accounts.get_user(user_id)['email']} {message.format(address=address)}")
    return RedirectResponse(f"{return_to}?{urlencode({'gmail': outcome})}", status_code=303)


@app.post("/v1/gmail/disconnect")
def gmail_disconnect(caller: Caller = Depends(require_session)):
    address = gmail_link.disconnect(caller.user["id"])
    event_log.record("INFO", "gmail", f"{caller.user['email']} disconnected Gmail {address}")
    return {"disconnected": address}


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spam Detection API Server")
    parser.add_argument("--host",  default="127.0.0.1",
                        help="Address to bind (default: 127.0.0.1, this machine only)")
    parser.add_argument("--port",  default=8000, type=int, help="Port (default: 8000)")
    parser.add_argument("--model", default="baseline",
                        choices=["baseline", "transformer"],
                        help="Which trained model to serve (default: baseline)")
    parser.add_argument("--generate-key", metavar="NAME",
                        help="Generate a new API key with this name and exit")
    parser.add_argument("--open-signup", action="store_true",
                        help="Let anyone who can reach the site create a (non-admin) account")
    args = parser.parse_args()

    # Key generation mode
    if args.generate_key:
        key = generate_api_key(args.generate_key)
        print(f"\n{'='*55}")
        print(f"  New API Key Generated")
        print(f"{'='*55}")
        print(f"  Name : {args.generate_key}")
        print(f"  Key  : {key}")
        print(f"{'='*55}")
        print(f"\nAdd this to n8n:")
        print(f"  Credential type : OpenAI API")
        print(f"  Base URL        : http://YOUR_SERVER_IP:{args.port}")
        print(f"  API Key         : {key}")
        print(f"  Model           : spam-detector-v1\n")
        sys.exit(0)

    MODEL_TYPE = args.model
    SIGNUP_OPEN = args.open_signup
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning(f"Listening on {args.host}: other machines can reach this API, over plain HTTP. "
                    "See PRODUCTION_GUIDE.md, Deployment, before doing this on a shared network.")
    log.info(f"Starting Spam Detection API — model={MODEL_TYPE}, port={args.port}")
    if not accounts.has_users():
        log.info("No website accounts yet. Create the first admin with: python manage_users.py add EMAIL --admin")

    # Auto-generate a key if none exist
    if not load_api_keys():
        key = generate_api_key("default")
        print(f"\n{'='*55}")
        print(f"  Auto-generated API Key (no keys found)")
        print(f"{'='*55}")
        print(f"  Key  : {key}")
        print(f"\nCopy this into n8n OpenAI credential > API Key field.")
        print(f"Base URL: http://YOUR_SERVER_IP:{args.port}\n{'='*55}\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")