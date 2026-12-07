# Cyberastryx

Spam detection for Gmail, built around a model you train and run on your own
machine. Each person connects their own Gmail on the web site; a local API reads
it, scores it, and labels spam as it arrives, without moving it out of the inbox.
An n8n workflow can do the same instead. A browser extension shows the verdicts
in Gmail.

```mermaid
flowchart LR
    Gmail[(Each person's Gmail)] <--> API["API server<br/>spam_detection/"]
    Gmail <-.-> N8N["n8n workflow<br/>(optional)"]
    N8N -.-> API
    Web["Web site<br/>web/"] --> API
    Ext["Browser extension<br/>extension/"] --> API
    API --- Model[["BiLSTM / BERT"]]
```

| Path | What it is |
|---|---|
| [`spam_detection/`](spam_detection/) | Model training, the REST API, feedback loop, monitoring, tests |
| [`gmail_spam_detection_workflow.json`](gmail_spam_detection_workflow.json) | n8n workflow: Gmail trigger and the site's scan webhook |
| [`web/`](web/) | The site: landing page, user dashboard, admin console (React + Vite) |
| [`extension/`](extension/) | Chrome extension that badges each inbox row |
| [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md) | Architecture, model pipeline, data flow, limitations |

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Training your own model](#training-your-own-model)
- [Sample data and tests](#sample-data-and-tests)
- [API at a glance](#api-at-a-glance)
- [What to expect from the model](#what-to-expect-from-the-model)
- [Documentation](#documentation)
- [License](#license)

## Requirements

| For | Needs |
|---|---|
| The API and training | Python 3.12 or 3.13 |
| The web site | Node.js 20 or newer |
| Gmail automation | [n8n](https://n8n.io) 2.x and a Google account |
| Image text checks (optional) | The Tesseract OCR program on your `PATH` |

## Quick start

Three things run side by side. Use a separate terminal for each.

### 1. The API

```bash
pip install -r spam_detection/requirements.txt
python spam_detection/generate_key.py --name local     # prints an sk-spam-... key
python spam_detection/api_server.py --model baseline
```

A trained baseline model is checked in, so this works without training first.
The server listens on `http://127.0.0.1:8000`; interactive API docs are at
`/docs`. Check it:

```bash
curl -X POST http://127.0.0.1:8000/v1/classify \
  -H "Authorization: Bearer YOUR_KEY" -H "Content-Type: application/json" \
  -d "{\"text\": \"Congratulations! You won a free prize, click now\"}"
```

### 2. n8n

Import `gmail_spam_detection_workflow.json`, attach your Gmail and API-key
credentials, and publish it. Step by step, with troubleshooting, in
[`spam_detection/N8N_INTEGRATION.md`](spam_detection/N8N_INTEGRATION.md).

Publishing starts the automation: new mail that the decision rule calls spam
gets the label *Cyberastryx: suspected spam* and stays in the inbox.

n8n is optional. Without it, each person connects their own Gmail on the web
site; see [Connecting Gmail](#connecting-gmail).

### 3. The web site

```bash
cd web
npm install        # first time only
npm run dev
```

Create your admin account once, from the repository root (it asks for a
password):

```bash
python spam_detection/manage_users.py add you@example.com --name "Your Name" --admin
```

Open <http://127.0.0.1:5173> and sign in with it. **Analyze Email** and **Inbox
Scanner** then work against your own model and Gmail. Add other people under
**Admin → Users**; sign-up is closed unless the API is started with
`--open-signup`. Each person connects their own Gmail from the **Inbox
Scanner**, once the server is set up for it: see [Connecting Gmail](#connecting-gmail).
[`web/USER_GUIDE.md`](web/USER_GUIDE.md) covers accounts and lists which
screens show live data and which are samples.

### Connecting Gmail

When a person signs in to a new account, the site asks them to **Give
access** to their Gmail, and Google's own page lets them choose it and allow
it. Their inbox is scanned as soon as they come back. "Not now" is remembered;
**Connect Gmail** in the Inbox Scanner does the same later. That Gmail is then
theirs alone on the site:

- Their scans read their Gmail and no other. No account, admins included, can
  scan, connect or disconnect someone else's.
- The API checks it for new mail every minute and gives spam the label
  *Cyberastryx: suspected spam*. Nothing is deleted or moved.
- One Gmail can be connected to one account. **Disconnect** forgets it and
  cancels the access at Google; so does deleting the account.
- The access is stored encrypted, in `users.db`, with the key in `gmail.key`
  beside it. Both are git-ignored.

It asks Google for `gmail.modify`, which reads mail and adds labels and cannot
send or delete mail. Set the server up once:

1. In [Google Cloud Console](https://console.cloud.google.com/), in the project
   whose OAuth app n8n uses or a new one, enable the **Gmail API**.
2. **APIs & Services → Credentials → Create credentials → OAuth client ID**,
   type **Web application**. Under *Authorised redirect URIs* add
   `http://127.0.0.1:8000/v1/gmail/callback`.
3. Download the client's JSON and save it as `spam_detection/google_client.json`
   (in `CYBERASTRYX_STATE_DIR` if you set one). Or set
   `CYBERASTRYX_GOOGLE_CLIENT_ID` and `CYBERASTRYX_GOOGLE_CLIENT_SECRET`.
4. **OAuth consent screen → Test users**: add each person's Gmail address.
5. Restart the API.

While the app is in Google's *Testing* mode, only listed test users (up to 100)
can connect, and Google ends each connection after 7 days; the site then asks
the person to connect again. Publishing the app removes both limits, but
Google reviews apps that ask for `gmail.modify` before letting the public use
them.

An account that has no Gmail connected but has an n8n webhook (set under
**Admin → Users**) still scans through n8n.

### Optional: the browser extension

Load `extension/` as an unpacked extension in Chrome and enter the API key in
its options. See [`extension/GUIDE.md`](extension/GUIDE.md).

## Configuration

### Environment variables

All are optional. The project runs with none of them set.

| Variable | Read by | Default | Purpose |
|---|---|---|---|
| `CYBERASTRYX_STATE_DIR` | API server, `generate_key.py`, `manage_users.py`, `feedback_loop.py`, `monitoring.py` | unset | Directory for the files the API writes while running: API keys, website accounts, usage counts, the prediction log, the feedback store and retrain history. Unset, they stay inside `spam_detection/`. Set it to keep runtime state out of the source tree; the test suite uses it to avoid touching real data. The directory is created if missing. |
| `SPAM_API_KEY` | `evaluate_classifier_api.py` | unset | API key for the evaluation script, as an alternative to passing `--api-key` on the command line. |
| `PORT` | `web/` (`npm run dev`, `npm run preview`) | `5173` | Port the web site is served on. |
| `CYBERASTRYX_ALLOWED_ORIGINS` | API server | unset | Comma-separated site addresses browsers may call the API from, besides this machine. |
| `CYBERASTRYX_GOOGLE_CLIENT_ID`, `CYBERASTRYX_GOOGLE_CLIENT_SECRET` | API server | unset | The Google OAuth client for [Connecting Gmail](#connecting-gmail), instead of `google_client.json`. |
| `CYBERASTRYX_PUBLIC_URL` | API server | `http://127.0.0.1:8000` | The API's address as browsers reach it. Google sends people back to `<this>/v1/gmail/callback`, which must be an authorised redirect URI. |
| `CYBERASTRYX_GMAIL_POLL_SEC` | API server | `60` | How often connected Gmail accounts are checked for new mail to label. `0` turns labelling off. |
| `CYBERASTRYX_TRUSTED_PROXIES` | API server | unset | Comma-separated addresses of a reverse proxy in front of the API, so the sign-in rate limit counts each visitor. |

Two variables belonging to the libraries are also useful:

| Variable | Purpose |
|---|---|
| `TF_CPP_MIN_LOG_LEVEL=3` | Silences TensorFlow's startup messages. |
| `HF_HOME` | Where Hugging Face caches downloaded models (BERT training only). |

`CYBERASTRYX_STATE_DIR` is read once at startup, so set it before launching:

```bash
# Linux / macOS
CYBERASTRYX_STATE_DIR=/var/lib/cyberastryx python spam_detection/api_server.py

# Windows PowerShell
$env:CYBERASTRYX_STATE_DIR = "C:\cyberastryx-state"; python spam_detection\api_server.py
```

Use the same value for `generate_key.py` and `manage_users.py`, or the key or
account they create will land in a different place from where the server looks.

### Other settings

| Setting | Where |
|---|---|
| Host, port, which model to serve, open sign-up | Command-line flags of `api_server.py` (`--host`, `--port`, `--model`, `--open-signup`) |
| Dataset path, hyperparameters, output paths | `spam_detection/src/config.py` |
| API address used by the site | The site's **Settings** page; stored in the browser |
| Website accounts and each account's inbox | **Admin → Users**, or `manage_users.py` |
| Each person's Gmail | **Connect Gmail** in the Inbox Scanner; the server's Google client in `google_client.json` |
| Gmail and API-key credentials used by the workflow | n8n's credential store |
| Spam thresholds used by Gmail automation | The **If** node of the n8n workflow |

### Secrets

No secret is read from an environment variable or stored in the repository.
API keys live in `api_keys.json`, which is git-ignored; create them with
`generate_key.py` (`--list` and `--revoke` manage them). Website accounts live
in `users.db`, also git-ignored, with scrypt-hashed passwords. Gmail
connected on the site is held there too, encrypted with `gmail.key`; the
server's Google client is in `google_client.json`. Both files are git-ignored.
Gmail used by the n8n workflow is held by n8n. With no API key and no account created, the API accepts
unauthenticated requests, which is meant for first-run development only.

## Training your own model

Run these from inside `spam_detection/`, as modules. The code imports `src.*`,
so `python src/trainer.py` fails with `No module named 'src'`.

**Stage 1 — BiLSTM.** About 15 minutes on a CPU for the old corpus alone,
about 45 with the modern mail.

```bash
cd spam_detection
python -m src.trainer --model baseline --modern    # with the modern mail (below)
python -m src.trainer --model baseline             # the old corpus only
```

Retrain with `--modern`. The served model learned modern mail from it, and a
retrain without it forgets that; the quality gate then refuses the result.

**Stage 2 — BERT.** Fine-tunes `bert-base-uncased`. Practical on a GPU; many
hours on a CPU.

```bash
python -m src.trainer --model transformer
python api_server.py --model transformer        # serve it
```

**Classify from the command line:**

```bash
python -m src.predict --model baseline --text "Congratulations! You've won $1000!"
```

Training saves the model under `outputs/models/`, evaluation plots under
`outputs/reports/`, and the test metrics next to a fingerprint of the model
file, which is how the API knows which metrics belong to the model it serves.

### Modern mail

The old corpus is Enron- and TREC-era email. The served model also learned
from modern mail, which is not in the repository: it is downloaded or read
fresh into `spam_detection/data/modern/`, which git ignores.

```bash
cd spam_detection
python modern_data.py --download        # public sources, about 400 MB, 10-20 minutes
python modern_data.py --gmail you@example.com   # optional: that account's own Gmail
python modern_data.py --status          # what is there
python -m src.trainer --model baseline --modern
```

- `--download` fetches the Nazario phishing corpus, the untroubled.org spam
  trap, Apache public mailing lists and public Substack newsletters. They are
  for local training only and keep their owners' terms.
- `--gmail` reads a website account's own Gmail, read-only, through its
  [Gmail connection](#connecting-gmail): the inbox as legitimate mail,
  Gmail's Spam folder as spam, leaving out anything Cyberastryx labelled.
  Use it only for an account whose owner has agreed. Public data alone does
  not pass the quality gate (it learns that real invoices and sign-in alerts
  look like phishing); a person's own mail is what taught the served model
  modern newsletters, receipts and account mail.
- A quarter of each source, by sender or campaign, is kept out of training.
  After training, the trainer reports what the model does to it, and the
  same quarter is held out on every machine.
- Feedback retrains (`feedback_loop.py --retrain`, Admin → Retrain) add the
  modern mail by themselves whenever `data/modern/` has it.

### Training on another computer

Everything needed is in the repository except the modern mail, which each
computer builds for itself.

1. Clone it and install: `pip install -r spam_detection/requirements.txt`
   (Python 3.10–3.12).
2. `python modern_data.py --download` in `spam_detection/`.
3. Optionally add a Gmail account's mail. That needs the website running on
   that computer, with `google_client.json` and the account connected through
   **Connect Gmail**; accounts and Gmail connections do not travel with the
   repository.
4. `python -m src.trainer --model baseline --modern`. It is installed only if
   it passes the quality gate against the model already in the repository.
5. Commit `outputs/models/baseline_bilstm/best_model.keras`,
   `outputs/models/tokenizer.json` and `outputs/reports/`, and pull them
   where the API runs. Restart the API to load the new model.

**Using an NVIDIA GPU.** TensorFlow, which trains the BiLSTM, has no GPU
support on native Windows since version 2.11. On Windows, train inside
[WSL2](https://www.tensorflow.org/install/pip#windows-wsl2): install Ubuntu
with `wsl --install`, then the current NVIDIA driver on Windows (not inside
Ubuntu), then in Ubuntu `pip install "tensorflow[and-cuda]"` and the rest of
`requirements.txt`. `python -c "import tensorflow as tf;
print(tf.config.list_physical_devices('GPU'))"` should list the card. On
Linux the same pip command is enough. BERT trains in PyTorch, which uses the
GPU on Windows directly once a CUDA build of PyTorch is installed. A 4 GB
card such as an RTX 3050 Laptop fits the BiLSTM easily; for BERT lower
`TRANSFORMER["batch_size"]` in `src/config.py` to 8 if it runs out of memory.

### Dataset

Training reads `config.DATA_PATH`:
`data/processed_data_clean.parquet`, 58,868 emails, 58.6% spam. To train on
something else, point `DATA_PATH` at a CSV or parquet file with one of these
layouts (0 = legitimate, 1 = spam):

| Text column | Label column | Example |
|---|---|---|
| `full_text` | `label` | the shipped parquet |
| `text` | `label` | `data/unified_dataset.csv` from `dataset_pipeline.py --merge` |

To teach it modern mail, label real emails with the **Spam / Not spam** buttons in
the Inbox Scanner, or load a labelled file:

```bash
python feedback_loop.py --import-csv labelled.csv
```

The file has the columns `subject`, `from`, `snippet` and `true_label`, or `text`
and `label` (0 = legitimate, 1 = spam). Emails in `emails.csv` and the samples
are left out of training, because the quality gate tests against them.

Retraining goes through a quality gate. The new model is scored on labelled
real mail, and it replaces the served model only if it flags no more
legitimate mail and catches no less spam. If it is refused, it stays in
`outputs/models/baseline_bilstm.staging` and nothing changes; `--skip-gate`
overrides this. See
[What to expect from the model](#what-to-expect-from-the-model).

## Sample data and tests

[`spam_detection/sample_data/sample_emails.csv`](spam_detection/sample_data/sample_emails.csv)
holds 26 synthetic emails that are safe to share: 8 spam, 10 legitimate and
8 edge cases (an empty email, a two-word email, non-English text, links only,
raw HTML, awkward CSV quoting, digits and symbols, and a legitimate email
written in spam vocabulary). Every sender is on a reserved example domain or
an invented one.

Run the tests:

```bash
cd spam_detection
pip install -r requirements-dev.txt
python -m pytest
```

The site, the extension and the n8n workflow file have their own tests:

```bash
cd web
npm test
```

About 310 tests run the real API in-process against the trained model, in
about a minute and a half. They cover text cleaning, every branch of the decision
rule, API keys, website accounts, authentication on every endpoint, input validation, edge-case
inputs and the sample file. The suite sets `CYBERASTRYX_STATE_DIR` to a
temporary directory, so it never reads or writes your real keys or logs.

Expect one `xfail` in the output. It checks whether the model's *raw* label is
right on every legitimate sample, which it is not; that is the model's main
known limitation, recorded as an expected failure instead of being left out.

Score the sample file, or your own labelled mail, against a running API:

```bash
python evaluate_classifier_api.py --input sample_data/sample_emails.csv --api-key YOUR_KEY
```

It writes precision, recall and confusion matrices to `outputs/evaluation/`,
for the raw label and for the decision rule. Your own CSV needs the columns
`subject`, `from`, `snippet` and `true_label`, and optionally `gmail_category`.

## API at a glance

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Server up, model loaded |
| POST | `/v1/classify` | Classify one email |
| POST | `/v1/classify-batch` | Classify up to 256 texts in one call |
| POST | `/v1/chat/completions` | The same, in OpenAI's response format |
| POST | `/v1/check-link`, `/v1/check-image` | Heuristic checks on a URL or an image |
| GET | `/v1/stats`, `/v1/model`, `/v1/keys` | Dashboards: predictions, the served model, API keys |
| POST/GET | `/auth/login`, `/auth/me`, `/admin/users`, … | Website sign-in and account management |
| POST | `/feedback`, `/feedback/retrain` | Submit a correction; retrain on corrections |

Everything except `/health`, `/auth/config`, `/auth/login` and `/auth/register`
needs `Authorization: Bearer <API key or session token>` once a key or an
account exists. Account management, `/v1/keys` and retraining also need an
API key or an admin account. Full details are in
[`spam_detection/PRODUCTION_GUIDE.md`](spam_detection/PRODUCTION_GUIDE.md).

## What to expect from the model

The served BiLSTM was trained on Enron- and TREC-era email plus modern mail:
2024–26 spam and phishing, 2026 mailing-list mail, public newsletters and one
person's own Gmail. On the held-out test split of the old corpus it scores:

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 99.21% | 99.50% | 99.15% | 0.9932 | 0.9994 |

What matters more is real, modern mail the model never saw:

| Held-out mail | Previous model | This model |
|---|---|---|
| A person's own legitimate Gmail, labelled as spam by the rule | 14.9% | 0.4% |
| The same mail, called spam by the raw label | 74.3% | 13.7% |
| 2024–25 phishing (Nazario), acted on | 17.8% | 59.1% |
| 2026 spam-trap mail (untroubled.org), acted on | 17.6% | 61.6% |
| 2026 mailing-list mail and newsletters, acted on | 0–0.5% | 0% |

The raw label still calls some legitimate mail spam, so the system does not
act on it. An email is treated as spam only if the model says spam with at
least 85% confidence and, where Gmail has already filed the message in a
category, with a spam probability of at least 99%. Anything the model calls
spam below that bar is shown as *Suspicious* and left alone.

The full list of limitations is in
[`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md#12-limitations).

## Documentation

- [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md) — architecture, model pipeline, n8n integration, data flow, limitations
- [`spam_detection/N8N_INTEGRATION.md`](spam_detection/N8N_INTEGRATION.md) — n8n setup and troubleshooting
- [`spam_detection/PRODUCTION_GUIDE.md`](spam_detection/PRODUCTION_GUIDE.md) — API endpoints, feedback loop, monitoring, other models
- [`web/USER_GUIDE.md`](web/USER_GUIDE.md) — the site: what is live, what is sample, where data is kept
- [`extension/GUIDE.md`](extension/GUIDE.md) — the browser extension

## License

Released under the [MIT License](LICENSE).

The license covers this project's code. The training corpus is derived from
publicly available email corpora (Enron and TREC), which carry their own
terms. The web site's visual design originated as a Figma Make export.
