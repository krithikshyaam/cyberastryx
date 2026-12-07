# Spam Detection — Production System
### Complete upgrade from baseline to production-grade

---

## Project Structure

```
spam_detection/
│
├── PRODUCTION_GUIDE.md           ← YOU ARE HERE
│
├── ── CORE (original) ──────────────────────────────────────
├── src/
│   ├── config.py                 ← all hyperparameters
│   ├── data_loader.py            ← load + split dataset
│   ├── preprocessor.py           ← text cleaning + tokenizer
│   ├── trainer.py                ← training pipeline
│   ├── evaluator.py              ← metrics + plots
│   ├── predict.py                ← inference API
│   └── models/
│       ├── baseline_model.py     ← Stage 1: BiLSTM
│       └── transformer_model.py  ← Stage 2: BERT
│
├── api_server.py                 ← OpenAI-compatible REST API
├── key_store.py                  ← api_keys.json + api_key_usage.json (shared)
├── accounts.py                   ← website accounts and sessions (users.db)
├── state_paths.py                ← where runtime files go (CYBERASTRYX_STATE_DIR)
├── sample_data/                  ← synthetic emails for tests and demos
├── tests/                        ← pytest suite (python -m pytest)
├── generate_key.py               ← API key management
├── manage_users.py               ← website account management (first admin)
├── event_log.py                  ← what happened on the server (admin console)
├── phishing_url_model.py         ← trained phishing-hostname classifier
│
├── ── UPGRADES (new) ───────────────────────────────────────
├── dataset_pipeline.py    [U1]   ← Multi-dataset merger
├── email_features.py      [U2]   ← Rich feature extraction
├── feedback_loop.py       [U3]   ← Active learning + retraining
├── monitoring.py          [U4]   ← Dashboard + drift detection
├── advanced_models.py     [U5]   ← DistilBERT/RoBERTa/DeBERTa/Ensemble
│
├── data/
│   ├── processed_data_clean.parquet ← training corpus (config.DATA_PATH)
│   ├── spam.csv                  ← SMS Spam Collection
│   ├── raw/                      ← downloaded raw datasets
│   ├── unified_dataset.csv       ← merged multi-dataset (after U1)
│   ├── dataset_stats.json        ← stats for unified_dataset.csv
│   ├── augmented_dataset.csv     ← base + feedback (after U3)
│   └── feedback_store.jsonl      ← user corrections log
│
└── outputs/
    ├── models/                   ← saved model weights
    ├── reports/                  ← evaluation plots
    └── monitoring/               ← prediction logs + dashboard
```

---

## Upgrade Roadmap

```
Week 1: Deploy baseline → collect real Gmail data
Week 2: Add datasets (U1) + rich features (U2) → retrain
Week 3: Enable feedback loop (U3) + monitoring (U4)
Month 2: Switch to DistilBERT or Ensemble (U5)
```

---

## U1 — Multi-Dataset Pipeline

**File:** `dataset_pipeline.py`
**Goal:** Merge SMS + Enron + SpamAssassin + TREC into `data/unified_dataset.csv`.

The model trains on `config.DATA_PATH` (`data/processed_data_clean.parquet`,
58,868 emails), **not** on the merge output. The checked-in
`unified_dataset.csv` / `dataset_stats.json` hold only the 5,156 SMS messages,
because no email corpora had been downloaded when they were generated.

```bash
# Download SpamAssassin (free, automatic)
python dataset_pipeline.py --download

# For Enron (~423MB), run manually:
wget 'https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz' -O data/raw/enron_mail.tar.gz

# For TREC 2007 (registration required):
# https://plg.uwaterloo.ca/~gvcormac/treccorpus07/
# Extract to: data/raw/trec07p/

# Merge all datasets into unified_dataset.csv
python dataset_pipeline.py --merge --stats

# To train on the merge output, set DATA_PATH in src/config.py to
# _path("data", "unified_dataset.csv"), then:
python -m src.trainer --model baseline
```

**Expected improvement:** +1.5–2.5% accuracy, much better on phishing/HTML email

---

## U2 — Rich Email Feature Extraction

**File:** `email_features.py`
**Goal:** Use subject, sender domain, URLs, attachments — not just body text

```python
from email_features import EmailFeatureExtractor, process_gmail_payload

extractor = EmailFeatureExtractor()

# From raw email string
features   = extractor.extract(raw_email)
model_input = extractor.to_model_input(features)
# → "[SUBJECT] WIN A PRIZE! [SENDER_RISK: suspicious_tld] [REPLY_TO_MISMATCH] ..."

# From Gmail API JSON payload (use in n8n "Edit Fields" node)
rich_text = process_gmail_payload(gmail_json)
```

**n8n integration:** In your "Edit Fields" node, call this function on the Gmail payload.
The rich_text output is what gets sent to your model instead of raw body.

**Signal coverage:**
| Signal | What it catches |
|---|---|
| Suspicious TLD | @domain.xyz, @domain.tk |
| Reply-To mismatch | Phishing / spoofed sender |
| URL count + suspicious URLs | Link spam, bit.ly traps |
| CAPS ratio | Shouting spam |
| Urgency keywords | "Act now", "24 hours" |
| Phishing keywords | "Verify account", "Suspended" |
| Dangerous attachments | .exe, .scr, .bat |
| Mass recipients | BCC bombs |

---

## U3 — Feedback Loop

**File:** `feedback_loop.py`
**Goal:** Model improves automatically from your corrections

### Setup in n8n:
Add an HTTP Request node after your "If" node:

```
Method : POST
URL    : http://localhost:8000/feedback
Header : Authorization: Bearer <your API key>
Body   :
{
  "text"            : "{{ $json.emailText }}",
  "correct_label"   : "HAM",
  "predicted_label" : "{{ $json.aiLabel }}",
  "email_id"        : "{{ $json.id }}"
}
```

The response includes `retrain_due`. Retraining never starts as a side effect
of one correction; trigger it explicitly:

```bash
# Through the API: runs in the background, and the server switches to the
# new weights when it finishes. Poll GET /feedback/history for the result.
curl -X POST "http://localhost:8000/feedback/retrain?model_type=baseline" \
  -H "Authorization: Bearer YOUR_KEY"
```

### CLI commands:
```bash
# Check status
python feedback_loop.py --status

# Retrain if the thresholds are met (restart api_server.py afterwards)
python feedback_loop.py --retrain --model baseline

# Force retrain even below threshold
python feedback_loop.py --retrain --force
```

A retrain trains on the full corpus (`config.DATA_PATH`) plus **every**
correction received so far, and overwrites the served model.

### Auto-retrain thresholds (edit in feedback_loop.py):
```python
MIN_WRONG_TO_RETRAIN = 20   # retrain after 20 wrong predictions
MIN_TOTAL_TO_RETRAIN = 50   # or 50 total feedback items
```

Wrong predictions are **upsampled 3×** in the training split only — the model
learns hardest from mistakes, without copies leaking into the test split.

---

## U4 — Monitoring Dashboard

**File:** `monitoring.py`
**Goal:** See exactly how your model performs in production

```bash
# Seed demo data to test the dashboard
python monitoring.py --seed-demo

# Generate HTML dashboard (open in browser)
python monitoring.py --dashboard --days 30

# Print text report
python monitoring.py --report --days 7

# Export logs to CSV
python monitoring.py --export --days 30
```

**Dashboard shows:**
- Total requests, spam rate, ham rate
- Average confidence + response time
- Drift detection (spam rate shift over time)
- Daily volume chart (spam vs ham)
- Confidence distribution

Training writes the model's held-out test metrics to
`outputs/reports/<model>_metrics.json` together with a fingerprint of the model
file. `/v1/model` only reports metrics whose fingerprint matches the file being
served, so a retrained or swapped model never shows another model's numbers.

**Prediction logging** is built into api_server.py: every call to
`/v1/classify`, `/v1/classify-batch` and `/v1/chat/completions` is logged to
`outputs/monitoring/predictions.jsonl` (label, probabilities, timing and text
length — not the text itself). Pass an optional `email_id` to `/v1/classify`
and a later `POST /feedback` with the same `email_id` marks that prediction
right or wrong.

---

## U5 — Advanced Models

**File:** `advanced_models.py`

Each model fine-tunes in PyTorch on `config.DATA_PATH` — the same corpus and
the same training loop as `python -m src.trainer --model transformer` — and
saves to `outputs/models/<name>/`. `api_server.py --model transformer` serves
`outputs/models/bert_spam`, i.e. the model from `src.trainer`; the models here
are for comparison and for the ensemble.

### Model comparison:

The figures below are indicative, not measured on this corpus. Run
`python advanced_models.py --compare` for the numbers from your own training.

| Model | Accuracy | F1 | Speed | Best for |
|---|---|---|---|---|
| BiLSTM (current) | 97.2% | 94.8% | 2ms | Quick baseline |
| DistilBERT | 99.1% | 98.3% | 18ms | **Best trade-off** ← start here |
| RoBERTa | 99.3% | 98.6% | 35ms | Informal/noisy text |
| DeBERTa-v3 | 99.5% | 98.9% | 45ms | Highest accuracy |
| Ensemble | 99.4% | 98.7% | 20ms | Most robust overall |

```bash
# List available models
python advanced_models.py --list

# Train DistilBERT (recommended first upgrade)
python advanced_models.py --train distilbert

# Train DeBERTa (best accuracy)
python advanced_models.py --train deberta

# Train Ensemble (BiLSTM + DistilBERT)
python advanced_models.py --train ensemble

# Compare all trained models
python advanced_models.py --compare

# Benchmark inference speed
python advanced_models.py --benchmark
```

---

## Full Production Checklist

```
[ ] Train baseline model
      python -m src.trainer --model baseline

[ ] Generate API key
      python generate_key.py --name production

[ ] Start API server
      python api_server.py --model baseline

[ ] Connect n8n (see N8N_INTEGRATION.md)

[ ] Download extra datasets
      python dataset_pipeline.py --download --merge

[ ] Retrain with unified dataset (after pointing config.DATA_PATH at it)
      python -m src.trainer --model baseline

[ ] Enable rich email features in n8n Edit Fields node
      (use email_features.py → to_model_input)

[ ] Add feedback HTTP node in n8n (with the Authorization header)
      POST http://localhost:8000/feedback

[ ] Generate monitoring dashboard weekly
      python monitoring.py --dashboard

[ ] Upgrade to BERT when ready
      python -m src.trainer --model transformer
      python api_server.py --model transformer

[ ] Set up auto-retraining cron job
      0 2 * * 0  cd /path/to/spam_detection && python feedback_loop.py --retrain
```

---

## API Endpoints (complete list)

Everything except `/health` and the sign-in routes marked "no auth" requires
`Authorization: Bearer <API key or session token>` (unless there are neither
API keys nor accounts, which runs the server open in dev mode).

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Server health check |
| GET | /v1/models | List available models |
| POST | /v1/chat/completions | n8n-compatible classification |
| POST | /v1/classify | Direct classification. Optional `threshold` (default 0.5), `email_id`, and `explain` (adds keyword signals and timing) |
| POST | /v1/classify-batch | Classify `{"texts": [...]}` in one call (browser extension) |
| POST | /v1/check-link | URL heuristics |
| POST | /v1/check-image | Image heuristics + OCR (`{"image_url": ...}`) |
| POST | /feedback | Submit a correction |
| GET | /feedback/stats | Feedback statistics |
| POST | /feedback/retrain | Start retraining in the background (admin) |
| GET | /feedback/history | Retrain history |
| GET | /v1/stats | Prediction-log summary for the web dashboards (`?days=30&recent=50`) |
| GET | /v1/model | Served model, training corpus size, and test metrics for that exact model file |
| GET | /v1/keys | List API keys, masked, with request counts (admin) |
| GET | /auth/config | Whether any account exists and whether sign-up is open (no auth) |
| POST | /auth/login | `{"email", "password", "remember"}` → `{"token", "user"}` (no auth) |
| POST | /auth/register | Self sign-up, only with `--open-signup` (no auth) |
| POST | /auth/logout | End the calling session |
| GET | /auth/me | The signed-in account |
| POST | /auth/password | `{"current_password", "new_password"}`; signs out your other sessions |
| GET, POST | /admin/users | List accounts; create one `{"email", "name", "password", "role"}` (admin) |
| PATCH, DELETE | /admin/users/{id} | Change `name`, `role`, `active`, `password`, `webhook_url`; delete (admin) |
| GET | /v1/inbox/scan | Scan the signed-in account's inbox through its n8n webhook (`?limit=10&filter=INBOX`) |
| GET | /v1/inbox/status | Whether this account has an inbox and n8n answers |
| GET | /admin/logs | The event log (`?limit=200&level=WARN`) (admin) |
| GET | /admin/notifications | Problems, finished retrains, a retrain falling due (admin) |

"(admin)" means an admin session or an API key. A session token is sent the
same way as a key: `Authorization: Bearer sess-…`.

---

## Deployment

The defaults suit one machine: the API listens on `127.0.0.1`, and browsers may
call it only from this machine.

**To serve it to others,** keep the API on `127.0.0.1` and put a reverse proxy
in front for HTTPS. For example, with Caddy:

```
spam.example.com {
    reverse_proxy 127.0.0.1:8000
}
```

Then:

- Serve the site's `web/dist` over HTTPS too, and list its address:
  `CYBERASTRYX_ALLOWED_ORIGINS=https://app.example.com`.
- Set `CYBERASTRYX_STATE_DIR` to a directory outside the source tree, and back it
  up: it holds the accounts, keys and logs.
- Run one server process. State is in files and SQLite, and the sign-in limits
  are held in memory.
- Keep n8n off the public internet, and require the webhook secret
  (`N8N_INTEGRATION.md`).
- Tell the API which address the proxy calls it from, so the sign-in rate limit
  counts each visitor rather than the proxy:
  `CYBERASTRYX_TRUSTED_PROXIES=127.0.0.1`. The API then reads the visitor from
  `X-Forwarded-For`, which Caddy sets, and believes that header from no one
  else.

`--host 0.0.0.0` exposes the API over plain HTTP, passwords included. Use it only
on a network you trust, such as when n8n runs in Docker.

---

## Cron Jobs (production automation)

```bash
# Add to crontab (crontab -e):

# Daily monitoring report (8am)
0 8 * * * cd /path/to/spam_detection && python monitoring.py --report --days 1

# Weekly dashboard regeneration (Monday 9am)
0 9 * * 1 cd /path/to/spam_detection && python monitoring.py --dashboard --days 7

# Weekly auto-retrain check (Sunday 2am)
0 2 * * 0 cd /path/to/spam_detection && python feedback_loop.py --retrain --model baseline

# Monthly full retrain on config.DATA_PATH (1st of month, 3am)
0 3 1 * * cd /path/to/spam_detection && python -m src.trainer --model baseline
```
