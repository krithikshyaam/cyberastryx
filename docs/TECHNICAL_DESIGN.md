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
| n8n workflow | `gmail_spam_detection_workflow.json` | Talks to Gmail; archives spam as it arrives; serves on-demand scans |
| Web site | `web/` | Dashboards, manual analysis, inbox scanner, admin console |
| Browser extension | `extension/` | Badges each row of the Gmail inbox with a verdict |

**Why this shape.** Only n8n holds Gmail credentials, so neither the model
code nor the web site ever needs OAuth. The API is the single place that
touches the model, so every client gets the same answer for the same text.
The web site reaches Gmail only through n8n's webhook, which is read-only.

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

Measured on the held-out test split (8,831 emails):

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 0.9947 | 0.9952 | 0.9957 | 0.9955 | 0.9996 |

These figures describe the corpus, not a modern inbox. See
[Limitations](#12-limitations).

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
    D -- no --> SPAM(["Spam<br/>archived"])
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
    IF -- spam --> AL["Add label SPAM"] --> RL["Remove label INBOX"]
    IF -- not spam --> KEEP["Keep in INBOX"]
```

- **Edit Fields** builds the text the model sees:
  `Subject: <subject> From: <sender> <snippet>`, with double quotes replaced by
  apostrophes and the snippet cut at 2,000 characters. It also records the
  message's Gmail categories.
- **Classify Email** is an HTTP Request node calling `POST /v1/classify` with
  a Header Auth credential (`Authorization: Bearer <key>`). It sends the Gmail
  message id as `email_id`.
- **From Gmail Trigger?** stops executions that began at the Webhook before
  any label node. A scan from the web site therefore reads mail but can never
  label, move or archive it.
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
        N->>G: add label SPAM, remove label INBOX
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
it reads from the endpoints in section 4. Connection details (API address,
API key, webhook address) are entered in the site's Settings page and kept in
the browser. Sign-in, user management, system logs and notifications are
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

- **API keys.** Every endpoint except `/health` requires
  `Authorization: Bearer <key>` once at least one key exists. With no keys the
  API is open, which is intended for first-run development only. An unreadable
  key file closes the API (503) rather than opening it.
- **Key handling.** `/v1/keys` returns masked identifiers. The usage file
  stores hashes, not keys. The web site keeps the key in `localStorage`, never
  in source.
- **CORS** is open (`*`), because the site, the extension and n8n call from
  different origins. The API key is the control, not the origin.
- **Gmail access** is held only by n8n through OAuth.
- **Transport** is plain HTTP on localhost. The API is not meant to be exposed
  to a network as it stands.
- **The web site's sign-in is not a security boundary.** It accepts any
  details and stores nothing on a server.

## 11. Testing

`spam_detection/tests/` holds a pytest suite of about 180 tests that runs the
real API in-process against the trained model:

| File | Covers |
|---|---|
| `test_preprocessor.py` | Text cleaning, including its known quirks |
| `test_decision_rule.py` | Every branch of the decision rule; the text format |
| `test_key_store.py` | Key creation, revocation, usage counting |
| `test_api.py` | Response shapes, authentication on every endpoint, input validation, edge-case inputs, statistics, feedback |
| `test_sample_emails.py` | The model and the rule on `sample_data/sample_emails.csv` |

`sample_data/sample_emails.csv` holds 26 synthetic emails: 8 spam, 10
legitimate and 8 edge cases (empty, very short, non-English, links only, raw
HTML, awkward CSV quoting, digits and symbols, and legitimate mail written in
spam vocabulary). All senders use reserved example domains or invented ones.

The suite requires that every spam sample is caught, that no legitimate sample
is archived by the decision rule, and that every edge case produces a
well-formed result. One test, that the *raw* label is right on all legitimate
samples, is marked as an expected failure: it documents the first limitation
below instead of hiding it.

The web site was verified with scripted browser runs during development; it
has no automated tests in the repository, and neither do the extension or the
n8n workflow.

## 12. Limitations

**The model**

- **It over-flags modern legitimate mail.** The corpus is Enron- and TREC-era
  email. On a present-day inbox the raw label marks much ordinary mail as
  spam: 6 of the 10 legitimate samples, and 14 of 20 in the real-inbox set.
  The decision rule compensates, but it is a workaround, and it depends on
  Gmail's own categorisation being right.
- **Test accuracy overstates real-world accuracy.** 99.5% is measured on a
  split of the same corpus. A retrained model scored slightly higher on that
  split yet archived three legitimate emails from the real-inbox set where the
  original archived none. Test-split metrics alone must not decide which model
  is deployed.
- **English, letters only.** Cleaning keeps a–z. Text in other scripts, digits
  and symbols all reduce to an empty input.
- **An empty input is not neutral.** With nothing to read, the model still
  returns a spam probability around 0.8.
- **Cleaning quirks.** URLs and email addresses are removed outright: the
  placeholders meant to replace them are deleted by the letters-only step. A
  URL inside an HTML attribute also takes the text up to the next space with
  it. These are left as they are because the served model was trained on text
  cleaned this way; fixing them requires retraining and re-evaluating.
- **Two classes.** There is no separate phishing class, and no categorisation
  of spam.
- **It sees a snippet, not the email.** The workflow sends Gmail's preview
  text, a sentence or two; the extension sees the even shorter preview in the list view.

**The system**

- **Link and image checks are heuristics**, not learned models, and they fetch
  the URL they are given from the API host.
- **The decision rule lives in four places** and has to be changed in all of
  them together.
- **Retraining replaces the served model with no quality gate.** Nothing
  compares the new model against real-inbox mail before it goes live.
- **The real-inbox evaluation set is 30 emails**, and the rule's thresholds
  were chosen on it.
- **Single process, file-based state.** There is no database and no support
  for several API workers sharing state.
- **No user accounts.** The web site's sign-in, user management, logs and
  notifications are interface only.
- **Local deployment only.** No HTTPS, no rate limiting, open CORS.
