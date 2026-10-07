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
  GET  /v1/keys               ← masked key listing
  GET  /health                ← health check

Every classification is logged to outputs/monitoring/predictions.jsonl for
monitoring.py.

n8n Configuration:
  - Credential type : "OpenAI API"
  - Base URL        : http://YOUR_SERVER_IP:8000
  - API Key         : (the key from api_keys.json)
  - Model           : spam-detector-v1

Run:
  python api_server.py
  python api_server.py --host 0.0.0.0 --port 8000 --model baseline
"""

import os
import re
import sys
import json
import uuid
import time
import argparse
import logging
from datetime import datetime
from typing import Optional

# ── FastAPI ──────────────────────────────────────────────────────────────────
from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import uvicorn

# ── Project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import config
from src.predict import SpamPredictor
from src import model_info
from link_image_checker import LinkImageChecker
from key_store import (
    API_KEYS_FILE, load_api_keys, is_active, generate_api_key,
    load_usage, record_request, request_count,
)
from feedback_loop import get_feedback_router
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

def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)):
    try:
        keys = load_api_keys()
    except (json.JSONDecodeError, OSError) as e:
        # Never fall through to dev mode here: an unreadable key store must
        # not silently turn into open access.
        log.error(f"Cannot read {API_KEYS_FILE}: {e}")
        raise HTTPException(status_code=503, detail="API key store unreadable.")
    if not keys:
        # No keys configured → open access (dev mode)
        return "dev"
    if (
        credentials is None
        or credentials.credentials not in keys
        or not is_active(keys[credentials.credentials])
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    record_request(credentials.credentials)
    return credentials.credentials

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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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


def _log_predictions(texts: list, results: list, elapsed_ms: float, email_ids: list = None):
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
    except Exception as e:
        log.error(f"Retrained model failed to load; still serving the old one: {e}")


# Feedback writes training data, so every route in it requires a valid key.
app.include_router(
    get_feedback_router(
        on_feedback=prediction_logger.update_correct_label,
        on_retrained=_reload_predictor,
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
    except Exception as e:
        log.error(f"Failed to load model: {e}")
        log.warning("API will start but /v1/chat/completions will return 503 until model is ready.")

    # Link + image checker (always available, model-independent)
    link_checker = LinkImageChecker(use_model=False)
    log.info("Link/image checker ready.")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status"      : "ok" if predictor else "model_not_loaded",
        "model_type"  : MODEL_TYPE,
        "timestamp"   : datetime.utcnow().isoformat(),
    }


@app.get("/v1/models")
def list_models(api_key: str = Depends(verify_api_key)):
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
    api_key: str = Depends(verify_api_key),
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
    _log_predictions([email_text], [result], (time.perf_counter() - start) * 1000)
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
    api_key: str = Depends(verify_api_key),
):
    """
    Direct classification endpoint (simpler than chat/completions).
    Use this if you switch to an HTTP Request node in n8n.
    """
    model = _require_predictor()

    start = time.perf_counter()
    result = model.predict(body.text, body.threshold)
    elapsed_ms = (time.perf_counter() - start) * 1000
    _log_predictions([body.text], [result], elapsed_ms, [body.email_id])
    result["action"] = "move_to_spam" if result["label"] == "SPAM" else "keep_in_inbox"
    if body.explain:
        result["inference_ms"] = round(elapsed_ms, 1)
        result["signals"] = _text_signals(body.text)
    return result


@app.post("/v1/classify-batch")
def classify_batch(
    body: ClassifyBatchRequest,
    api_key: str = Depends(verify_api_key),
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
    _log_predictions(body.texts, results, (time.perf_counter() - start) * 1000)
    for r in results:
        r["action"] = "move_to_spam" if r["label"] == "SPAM" else "keep_in_inbox"
    return {"results": results}


@app.post("/v1/check-link")
def check_link(
    body: CheckLinkRequest,
    api_key: str = Depends(verify_api_key),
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
    result = link_checker.check_url(body.url)
    d = result.to_dict()
    d["is_spam"] = result.verdict in ("SPAM", "PHISHING")
    d["action"]  = "block" if d["is_spam"] else "allow"
    return d


@app.post("/v1/check-image")
def check_image(
    body: CheckImageRequest,
    api_key: str = Depends(verify_api_key),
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
    api_key: str = Depends(verify_api_key),
):
    """
    Summary of the prediction log for the web dashboards: totals, a daily
    series, the confidence distribution and the latest predictions. The log
    never holds email text, so neither does this.
    """
    return MonitoringStats().dashboard(days=days, recent=recent)


@app.get("/v1/model")
def model_details(api_key: str = Depends(verify_api_key)):
    """
    The model being served: architecture, when it was trained, the corpus, and
    its held-out test metrics when they were recorded for this exact file.
    """
    info = model_info.describe(MODEL_TYPE)
    info["loaded"] = predictor is not None
    return info


@app.get("/v1/keys")
def list_keys(api_key: str = Depends(verify_api_key)):
    """
    List API keys in masked form. Requires a valid key.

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


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spam Detection API Server")
    parser.add_argument("--host",  default="0.0.0.0",  help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port",  default=8000, type=int, help="Port (default: 8000)")
    parser.add_argument("--model", default="baseline",
                        choices=["baseline", "transformer"],
                        help="Which trained model to serve (default: baseline)")
    parser.add_argument("--generate-key", metavar="NAME",
                        help="Generate a new API key with this name and exit")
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
    log.info(f"Starting Spam Detection API — model={MODEL_TYPE}, port={args.port}")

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