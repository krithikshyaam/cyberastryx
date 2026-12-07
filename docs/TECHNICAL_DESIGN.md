# Cyberastryx — Technical Design

Cyberastryx detects spam in a Gmail inbox using a model trained and served on
the user's own machine. This document explains how the parts fit together, how
an email travels through them, and where the system falls short.

For setup instructions see the [README](../README.md).

## Contents

1. [Architecture](#1-architecture)
2. [Model pipeline](#2-model-pipeline)
3. [The decision rule](#3-the-decision-rule)
4. [REST API](#4-rest-api)
5. [n8n and AI-agent integration](#5-n8n-and-ai-agent-integration)
6. [Data flow](#6-data-flow)
7. [Feedback loop](#7-feedback-loop)
8. [Clients: web site and browser extension](#8-clients-web-site-and-browser-extension)
9. [Runtime state and configuration](#9-runtime-state-and-configuration)
10. [Security](#10-security)
11. [Testing](#11-testing)
12. [Limitations](#12-limitations)

---

## 1. Architecture

One service, the API, owns the model. Three clients call it. Nothing leaves
the machine except the calls n8n makes to Gmail on the user's behalf.

```mermaid
flowchart LR
    Gmail[(Gmail)]

    subgraph local["User's machine"]
        direction LR
        subgraph n8n["n8n workflow"]
            T[Gmail Trigger<br/>polls every minute]
            W[Webhook<br/>cyberastryx-scan]
        end
        API["API server<br/>FastAPI :8000"]
        M[["Model<br/>BiLSTM or BERT"]]
        S[("Runtime state<br/>keys · prediction log<br/>feedback store")]
        Web["Web site<br/>React :5173"]
        Ext["Browser extension<br/>on mail.google.com"]
    end

    Gmail <-->|OAuth| n8n
    T -->|POST /v1/classify| API
    W -->|POST /v1/classify| API
    Web -->|scan request| W
    Web -->|classify · stats · feedback| API
    Ext -->|POST /v1/classify-batch| API
    API --- M
    API --- S
```

| Component | Location | Role |
|---|---|---|
| API server | `spam_detection/api_server.py` | Loads the model once, classifies text, logs predictions, accepts feedback |
| Model code | `spam_detection/src/` | Training, text cleaning, inference |
| n8n workflow | `gmail_spam_detection_workflow.json` | Talks to Gmail; labels spam as it arrives; serves on-demand scans |
| Web site | `web/` | Dashboards, manual analysis, inbox scanner, admin console |
| Browser extension | `extension/` | Badges each row of the Gmail inbox with a verdict |

**Why this shape.** Only n8n holds Gmail credentials, so neither the model
code nor the web site ever needs OAuth. The API is the single place that
touches the model, so every client gets the same answer for the same text.
The web site reaches Gmail only through the API, which calls the signed-in
account's n8n webhook; that path is read-only.

## 2. Model pipeline

### 2.1 Data

The training corpus is `spam_detection/data/processed_data_clean.parquet`:
58,868 emails from public corpora (Enron and TREC-era mail), 34,474 spam and
24,394 legitimate (58.6% spam). Each row is a `full_text` string and a 0/1
`label`.

`src/data_loader.py` makes a stratified split with a fixed seed (42):

| Split | Share | Emails |
|---|---|---|
| Train | 75% | 44,150 |
| Validation | 10% | 5,887 |
| Test | 15% | 8,831 |

### 2.2 Text cleaning

`src/preprocessor.py::clean_text` is applied identically in training and in
serving:

1. lowercase
2. remove URLs and email addresses
3. strip HTML tags
4. keep only the letters a–z and whitespace
5. collapse whitespace

The result is tokenised with a Keras tokenizer limited to the 10,000 most
frequent words, then padded or truncated to 256 tokens.

### 2.3 Stage 1 — BiLSTM (the served model)

```mermaid
flowchart LR
    A["Email text"] --> B["clean_text"]
    B --> C["Tokenizer<br/>10,000 words"]
    C --> D["Pad / truncate<br/>256 tokens"]
    D --> E["Embedding<br/>128-d"]
    E --> F["SpatialDropout 0.3"]
    F --> G["Bidirectional LSTM<br/>64 units"]
    G --> H["Global max pool"]
    H --> I["Dense 64 · ReLU<br/>Dropout 0.3"]
    I --> J["Sigmoid"]
    J --> K(["spam_prob 0..1"])
```

Training (`python -m src.trainer --model baseline`): Adam at 1e-3, binary
cross-entropy, batch size 64, up to 15 epochs, class weights to offset the
imbalance, early stopping on validation AUC with patience 3, and the best
epoch checkpointed to `outputs/models/baseline_bilstm/best_model.keras`.

The served model was trained on that corpus plus modern mail: 2024–26 spam
and phishing (Nazario, untroubled.org, once each), 2026 Apache mailing-list
mail (three copies each), 515 public Substack newsletters (six) and 818 emails
from one connected Gmail, inbox as legitimate and Gmail's Spam folder as spam
(eight copies, each also as a 200-character preview). `modern_data.py`
rebuilds this mix on any machine into the git-ignored `data/modern/`, and
`python -m src.trainer --model baseline --modern` trains with it. Measured on the held-out
test split of the old corpus (8,831 emails):

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 0.9921 | 0.9950 | 0.9915 | 0.9932 | 0.9994 |

These figures describe the corpus, not a modern inbox. On held-out modern
mail, under the decision rule: 0.4% of that person's unseen legitimate mail
(249 emails from 21 senders) is labelled as spam, against 14.9% for the
previous model; 59–62% of 2024–26 spam and phishing is acted on, against
18%. See [Limitations](#12-limitations).

### 2.4 Stage 2 — BERT (optional)

`python -m src.trainer --model transformer` fine-tunes `bert-base-uncased` in
PyTorch (max length 128, batch 16, AdamW at 2e-5, up to 4 epochs, early
stopping on validation accuracy). The best epoch and its tokenizer are saved
to `outputs/models/bert_spam/` and served with `api_server.py --model
transformer`. BERT uses its own tokenizer and skips `clean_text`.

`advanced_models.py` fine-tunes DistilBERT, RoBERTa or DeBERTa through the
same loop for comparison, and can average DistilBERT with the BiLSTM as an
ensemble.

### 2.5 Metrics tied to the model file

Training writes test metrics to `outputs/reports/<model>_metrics.json`
together with a SHA-256 of the model file. The API reports metrics only when
that fingerprint matches the file it is serving, so a retrained or replaced
model can never display another model's numbers.

## 3. The decision rule

The model returns a probability. Its raw label (`spam_prob >= 0.5`) is **not**
what the system acts on, because on real mail it flags far too much
legitimate email. An email is treated as spam only when all of these hold:

```mermaid
flowchart TD
    A(["spam_prob from the model"]) --> B{"label is SPAM?<br/>spam_prob ≥ 0.5"}
    B -- no --> SAFE(["Safe"])
    B -- yes --> C{"confidence ≥ 0.85?"}
    C -- no --> SUS(["Suspicious<br/>left in the inbox"])
    C -- yes --> D{"Gmail put it in<br/>a category?"}
    D -- no --> SPAM(["Spam<br/>labelled"])
    D -- yes --> E{"spam_prob ≥ 0.99?"}
    E -- yes --> SPAM
    E -- no --> SUS
```

Gmail assigns a category (`CATEGORY_PERSONAL` included) to nearly every
message it delivers to the inbox, which means Gmail itself has already
declined to call it spam. For those messages the bar is 0.99.

On the 30 labelled real-inbox emails in `spam_detection/emails.csv`, the raw
label has a precision of 0.42 (14 of 20 legitimate emails flagged). The rule
flags none of them and still catches all 10 spam emails.

The rule is implemented in four places that must stay in step:

| Where | File |
|---|---|
| Gmail automation | the *If* node in `gmail_spam_detection_workflow.json` |
| Browser extension | `extension/content.js` |
| Web site | `web/src/lib/verdict.ts` |
| Offline evaluation | `spam_detection/evaluate_classifier_api.py` |

## 4. REST API

FastAPI, one process, model loaded once at startup.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Server up, model loaded |
| POST | `/v1/classify` | Classify one text. Optional `threshold`, `email_id`, `explain` |
| POST | `/v1/classify-batch` | Classify up to 256 texts in one model call |
| POST | `/v1/chat/completions` | The same classification in OpenAI's response format |
| POST | `/v1/check-link` | Heuristic phishing signals for a URL |
| POST | `/v1/check-image` | Heuristic spam signals and OCR for an image |
| GET | `/v1/stats` | Summary of the prediction log |
| GET | `/v1/model` | Served model, corpus, test metrics |
| GET | `/v1/keys` | API keys, masked |
| POST | `/feedback` | Submit a correction |
| GET | `/feedback/stats`, `/feedback/history` | Corrections received, past retrains |
| POST | `/feedback/retrain` | Start a retrain in the background |

A classification looks like this:

```json
{
  "label": "SPAM",
  "confidence": 0.9977,
  "spam_prob": 0.9977,
  "ham_prob": 0.0023,
  "action": "move_to_spam"
}
```

`confidence` is the probability of whichever label was assigned. With
`explain: true` the response also carries `inference_ms` and `signals`: the
phrases from fixed spam, urgency and phishing lists that occur in the text,
plus a link count. Those signals describe the email; they are not the model's
reasoning.

Interactive documentation is served at `/docs`.

## 5. n8n and AI-agent integration

### 5.1 The shipped workflow

`gmail_spam_detection_workflow.json` contains two entry points that share the
classification step.

```mermaid
flowchart LR
    GT["Gmail Trigger"] --> GM["Get a message"]
    WH["Webhook"] --> GMM["Get many messages"]
    GM --> EF["Edit Fields"]
    GMM --> EF
    EF --> CE["Classify Email<br/>HTTP Request"]
    CE --> FG{"From Gmail<br/>Trigger?"}
    CE --> CJ["Code<br/>build verdicts"]
    CJ --> RW["Respond to Webhook"]
    FG -- yes --> IF{"If<br/>decision rule"}
    FG -- no --> STOP(["stop"])
    IF -- spam --> AL["Add label<br/>Cyberastryx: suspected spam"]
    IF -- not spam --> KEEP["Keep in INBOX"]
```

- **Edit Fields** builds the text the model sees:
  `Subject: <subject> From: <sender> <body>`, with double quotes replaced by
  apostrophes and the body cut at 2,000 characters, falling back to the preview
  when a message has no text. On the test split, preview-length text (200
  characters) flags 0.57% of legitimate mail at the 0.99 bar and catches 84.5%
  of spam; 2,000 characters flags 0.11% and catches 94.6%, and more adds
  nothing. It also records the
  message's Gmail categories.
- **Classify Email** is an HTTP Request node calling `POST /v1/classify` with
  a Header Auth credential (`Authorization: Bearer <key>`). It sends the Gmail
  message id as `email_id`.
- **From Gmail Trigger?** stops executions that began at the Webhook before
  any label node. A scan from the web site therefore reads mail but can never
  label or move it.
- **If** applies the decision rule of section 3.
- **Code → Respond to Webhook** returns the scan results as JSON with a
  verdict per email: `SPAM`, `SUSPICIOUS` or `CLEAN`.

Setup is covered step by step in
[`spam_detection/N8N_INTEGRATION.md`](../spam_detection/N8N_INTEGRATION.md).

### 5.2 Use as the model behind an n8n AI Agent

`POST /v1/chat/completions` and `GET /v1/models` follow the OpenAI API shape.
That lets n8n's **OpenAI Chat Model** node, and therefore an **AI Agent**
node, use Cyberastryx in place of a hosted LLM: point an *OpenAI API*
credential's base URL at `http://127.0.0.1:8000`, use an `sk-spam-…` key, and
select the model `spam-detector-v1`.

The endpoint classifies the last `user` message and returns the classification
as a JSON string in `choices[0].message.content`. It is a classifier wearing a
chat interface: it does not generate text, follow instructions, call tools or
keep a conversation. An agent built on it can only branch on the returned
label. The shipped workflow uses the plain HTTP Request node instead, because
that is simpler and exposes the full response.

## 6. Data flow

### 6.1 A new email arrives

```mermaid
sequenceDiagram
    participant G as Gmail
    participant N as n8n
    participant A as API
    participant M as Model
    participant L as Prediction log

    N->>G: poll for new mail (every minute)
    G-->>N: new message id
    N->>G: get message
    G-->>N: subject, sender, snippet, labels
    N->>A: POST /v1/classify {text, email_id}
    A->>M: clean, tokenise, predict
    M-->>A: spam_prob
    A->>L: append scores and timing, never the text
    A-->>N: label, confidence, spam_prob
    alt decision rule says spam
        N->>G: add label "Cyberastryx: suspected spam" (stays in INBOX)
    else
        N->>G: leave in INBOX
    end
```

### 6.2 A scan from the web site

```mermaid
sequenceDiagram
    participant U as Browser
    participant N as n8n
    participant G as Gmail
    participant A as API

    U->>N: GET /webhook/cyberastryx-scan?limit=10&filter=INBOX
    N->>G: list and fetch messages
    G-->>N: messages
    loop each message
        N->>A: POST /v1/classify
        A-->>N: label, confidence, spam_prob
    end
    Note over N: no label nodes run for webhook executions
    N-->>U: [{subject, from, snippet, verdict, risk}, …]
    U->>U: show results, save subjects to local history
```

### 6.3 What is stored, and where

| Data | Stored in | Contains email text? |
|---|---|---|
| Email content | Gmail only | — |
| Prediction log | `predictions.jsonl` on the API host | No: scores, timing, text length, email id |
| Corrections | `feedback_store.jsonl` on the API host | Yes: up to 2,000 characters, needed to retrain |
| Web history | the browser's `localStorage` | Subject line and sender only |
| n8n executions | n8n's own database | Yes, per n8n's retention settings |

## 7. Feedback loop

```mermaid
flowchart LR
    U["User or n8n"] -->|POST /feedback| FS[("feedback_store.jsonl")]
    FS --> CHK{"≥ 20 wrong, or<br/>≥ 50 pending?"}
    CHK -- no --> WAIT(["keep collecting"])
    CHK -- "yes, or forced" --> AUG["Corpus + every correction<br/>corrections override duplicates"]
    AUG --> SPLIT["Stratified split"]
    SPLIT --> UP["Upsample wrong predictions ×3<br/>in the training split only"]
    UP --> TR["Retrain"]
    TR --> SAVE["Save model + metrics"]
    SAVE --> SWAP["API loads the new model"]
```

A correction records the text, the model's label and the right label. A
retrain (`POST /feedback/retrain` or `python feedback_loop.py --retrain`)
trains on the full corpus plus every correction received so far, not only the
new ones, so earlier lessons are not forgotten. Wrong predictions are
duplicated three times, but only inside the training split: upsampling before
the split would leak copies into the test split and inflate the metrics.

Started through the API, a retrain runs on a background thread, and the server
swaps to the new model when it finishes. Started from the command line, the
server needs a restart to pick it up.

## 8. Clients: web site and browser extension

**Web site** (`web/`, React 19 + Vite + Tailwind). The user dashboard offers
manual analysis of an email, a link or an image; an inbox scanner; history;
analytics; and CSV/JSON export. The admin console shows predictions, the
dataset, the served model with a retrain control, and API monitoring. All of
it reads from the endpoints in section 4. People sign in with accounts kept
by the API (section 10), and admins manage those accounts on the Users page.
The API address is entered in the site's Settings page and kept in the
browser. System logs and notifications are
design-only and labelled as such; see `web/USER_GUIDE.md`.

**Browser extension** (`extension/`, Manifest V3). A content script reads the
subject, sender and preview of each visible row in Gmail's list, builds the
same `Subject: … From: … <snippet>` string as the workflow, and asks the
service worker to classify the batch. The service worker makes the request
because a page on `https://mail.google.com` cannot call plain-HTTP localhost.
Results are cached per thread and shown as `SPAM`, `CHECK` or `OK` badges using
the decision rule.

## 9. Runtime state and configuration

The API keeps its state in plain files, written atomically where it matters:

| File | Purpose |
|---|---|
| `api_keys.json` | API keys (name, created, active) |
| `api_key_usage.json` | Request counts, keyed by a hash of each key |
| `users.db` | Website accounts and sign-in sessions (SQLite) |
| `predictions.jsonl` | One line per prediction |
| `feedback_store.jsonl` | One line per correction |
| `retrain_history.json` | Outcome of each retrain |

By default these sit inside `spam_detection/`. Setting the environment
variable `CYBERASTRYX_STATE_DIR` moves all of them to one directory. The test
suite relies on this, and it keeps a deployed server from writing into its own
source tree.

Hyperparameters and paths are constants in `spam_detection/src/config.py`.
The environment variables are listed in the README.

## 10. Security

- **Two kinds of caller.** Every endpoint except `/health` and the sign-in
  routes requires `Authorization: Bearer <credential>` once at least one API
  key or account exists. The credential is either an API key (`sk-spam-…`,
  for n8n, the extension and scripts) or a website session token (`sess-…`).
  With neither keys nor accounts the API is open, which is intended for
  first-run development only. An unreadable key file closes the API (503)
  rather than opening it.
- **Roles.** Website accounts are *user* or *admin*. Managing accounts,
  listing API keys and retraining need an admin account or an API key; an API
  key is created by whoever runs the server, so it carries full access. The
  first admin is created on the command line (`manage_users.py`); nobody can
  grant themselves admin from the site, and the last active admin cannot be
  removed.
- **Accounts** (`accounts.py`). Passwords are hashed with scrypt and a
  per-user salt. A session token is 32 random bytes; only its SHA-256 is
  stored. Sessions last a day, or 30 days with "keep me signed in", and end on
  sign-out, a password change, or suspension. Five failed sign-ins lock an
  email for 15 minutes, and a wrong email takes as long to refuse as a wrong
  password. Self sign-up is off unless the server runs with `--open-signup`,
  and creates only *user* accounts.
- **Key and token handling.** `/v1/keys` returns masked identifiers. The usage
  file stores hashes, not keys. The web site keeps its session token in
  `localStorage`, so a script injected into the site could read it.
- **Network.** The API binds to `127.0.0.1` by default and warns if told
  otherwise. Browsers may call it only from this machine, plus origins listed
  in `CYBERASTRYX_ALLOWED_ORIGINS`; n8n, scripts and the extension's service
  worker are not subject to CORS. Requests over 5 MB are refused, responses
  carry security headers, and one address gets 30 sign-in attempts a minute.
- **Gmail access** is held only by n8n through OAuth.
- **Transport** is plain HTTP on localhost. The API is not meant to be exposed
  to a network as it stands.
- **Inboxes.** Each account has one n8n webhook, set by an admin, for its own
  copy of the workflow. `GET /v1/inbox/scan` calls that webhook, so a person
  cannot name someone else's, and sends a secret in `X-Cyberastryx-Secret` that
  stays on the server. The secret protects a webhook only once its n8n node is
  set to check it. An API key can belong to an account: its predictions count
  for that account, and it has no admin rights.

## 11. Testing

`spam_detection/tests/` holds a pytest suite of about 265 tests that runs the
real API in-process against the trained model:

| File | Covers |
|---|---|
| `test_preprocessor.py` | Text cleaning, including its known quirks |
| `test_decision_rule.py` | Every branch of the decision rule; the text format |
| `test_key_store.py` | Key creation, revocation, usage counting |
| `test_api.py` | Response shapes, authentication on every endpoint, input validation, edge-case inputs, statistics, feedback |
| `test_accounts.py` | Passwords, sessions, sign-up rules, lockout, roles, the last-admin rule |
| `test_monitoring.py` | Accuracy and error rates from the prediction log |
| `test_link_guard.py` | Link and image checks refuse local, private and file addresses |
| `test_inbox.py` | Each account's webhook, the webhook secret, per-account statistics |
| `test_sample_emails.py` | The model and the rule on `sample_data/sample_emails.csv` |

`sample_data/sample_emails.csv` holds 26 synthetic emails: 8 spam, 10
legitimate and 8 edge cases (empty, very short, non-English, links only, raw
HTML, awkward CSV quoting, digits and symbols, and legitimate mail written in
spam vocabulary). All senders use reserved example domains or invented ones.

The suite requires that every spam sample is caught, that no legitimate sample
is flagged by the decision rule, and that every edge case produces a
well-formed result. One test, that the *raw* label is right on all legitimate
samples, is marked as an expected failure: it documents the first limitation
below instead of hiding it.

`web/tests/` holds a Vitest suite (`npm test`) for the site's logic and sign-in,
the extension's content script on a Gmail-shaped page, and the workflow file:
its real Edit Fields expressions run on both Gmail formats, and the decision
rule is compared across all four copies. It does not run n8n or Gmail, or
render the dashboards; those were checked with scripted browser runs during
development, and the
n8n workflow.

## 12. Limitations

**The model**

- **Its raw label still over-flags some legitimate mail.** On one person's
  unseen Gmail it calls 13.7% of legitimate mail spam (the previous model,
  trained on Enron- and TREC-era mail only, 74.3%). The decision rule
  compensates, but it is a workaround, and it depends on Gmail's own
  categorisation being right.
- **Its modern mail comes from one person.** 818 emails from one Gmail taught
  it what present-day newsletters, receipts and account mail look like.
  Someone whose mail is very different (another language, another country's
  banks) may see more false alarms until their own mail is labelled.
- **Test accuracy overstates real-world accuracy.** 99.5% is measured on a
  split of the same corpus. A retrained model scored slightly higher on that
  split yet flagged three legitimate emails from the real-inbox set where the
  original flagged none. Test-split metrics alone must not decide which model
  is deployed.
- **Public modern data alone did not fix it.** Two retrains on 2024–26 spam,
  2026 mailing-list mail and public newsletters caught 96–99% of held-out
  modern spam, but the gate refused both: each would label 12 of the 20
  legitimate real-inbox emails. No public corpus holds modern commercial mail
  (promotions, receipts, bank and broker updates). Adding one person's own
  Gmail fixed that, and two choices made the difference: weighting the public
  phishing once rather than three times (at three, the model learned that any
  invoice or sign-in alert is phishing), and training on 200-character
  previews as well as full bodies (the real-inbox set and the extension see
  previews). The cost is a lower catch rate on modern spam than those refused
  models, 59–62% rather than 96–99%.
- **English only.** Cleaning keeps a–z. Text with too few words in the model's
  vocabulary (other scripts, links or symbols alone) is not scored: the API
  returns `low_evidence: true` and 50%. The exception is a link that gives it
  away in any language, free hosting from the strong half of
  `link_image_checker.FREE_HOSTS` or a raw IP address (`src/predict.py`,
  `link_evidence`): that is labelled SPAM at 0.9 with an `evidence` reason,
  which the site shows as Suspicious and the workflow acts on only for mail
  Gmail has not categorised. Other spam in those languages gets through. It is
  rare in public 2026 spam traps (13 of about 3,100 modern spam and phishing
  emails), so there is not enough of it to train on. Latin-script languages
  such as French share enough words to be scored, unreliably.
- **Cleaning quirks.** URLs and email addresses are removed outright: the
  placeholders meant to replace them are deleted by the letters-only step. A
  URL inside an HTML attribute also takes the text up to the next space with
  it. These are left as they are because the served model was trained on text
  cleaned this way; fixing them requires retraining and re-evaluating.
- **Two classes.** The email model has no phishing class, and no categorisation
  of spam.
- **The thresholds were chosen on previews.** The workflow and the site's own
  Gmail connection now send the body (about 2,000 characters, confirmed on
  live runs), but the real-inbox set holds previews, so the rule is unproven
  on real full bodies. The extension still sees only the list view's preview.

**The system**

- **Link and image checks are mostly heuristics.** `phishing_url_model.py` adds
  one trained signal, on the hostname only, because every legitimate URL in its
  dataset is a bare homepage. AUC 0.91 by held-out domain; at its 0.95 bar
  precision is 99.8% and recall 30%. On real mail it fires for 17.9% of 2025
  phishing emails with links (Nazario corpus) and 2.3% of legitimate 2026
  mailing-list emails. Retraining it on 300,000 current phishing domains
  (Phishing.Database) and the Tranco list scored better on held-out domains
  but no better on real phishing mail, and flagged `amazon.in` and
  `mailer.netflix.com`, so it was not adopted: 2025 phishing mostly links to
  hosts no hostname model can fault, such as google.com, IPFS gateways and
  docusign.com. The `free_hosting_link` signal covers the free hosts phishing
  kits sit on. Both together fire for 23.1% of 2025 phishing emails with
  links, and the free-hosting signal for none of 2,695 legitimate ones. The checks fetch the address
  they are given from the API host. Through the API they refuse
  this machine, private networks and local files, redirect hops included; a
  DNS answer that changes between the check and the fetch is not caught.
- **The decision rule lives in four places** and has to be changed in all of
  them together; a test now fails if they differ.
- **Retraining has a quality gate, on few emails.** `src/quality_gate.py` scores
  a new BiLSTM on the real-inbox set and the samples with the decision rule,
  and refuses it if it flags more legitimate mail or catches less spam than
  the served model. With 30 + 18 emails it catches a worse model but cannot
  prove a better one. BERT retraining goes through the same gate, judged
  against the installed BERT.
- **The real-inbox evaluation set is 30 emails**, and the rule's thresholds
  were chosen on it.
- **Single process, file-based state.** There is no database and no support
  for several API workers sharing state.
- **Accounts are basic.** No email (so no verification or reset links), no
  two-factor sign-in, no sign-in with Google. Each person connects their own
  Gmail on the site (`gmail_link.py`): scans and labelling act only on the
  signed-in account's Gmail, one Gmail per account, with the access stored
  encrypted. While the Google app is in Testing mode, people must be listed as
  test users and reconnect every 7 days. Corrections and retraining are
  shared by all accounts.
- **Not ready for the public internet as it stands.** The API has no HTTPS of
  its own, so it needs a reverse proxy. Behind one, the sign-in rate limit
  counts visitors only if `CYBERASTRYX_TRUSTED_PROXIES` names the proxy.
  Session tokens are in `localStorage`. See *Deployment* in
  `PRODUCTION_GUIDE.md`.
