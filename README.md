# Cyberastryx

Spam detection for Gmail, built around a locally trained model.

```
                 spam_detection/api_server.py   (FastAPI, port 8000)
                                ▲
        ┌───────────────────────┼────────────────────────┐
   n8n workflow           extension/              web/
   auto-archives spam     badges Gmail rows       dashboards, analyzer and
   as mail arrives        in the browser          on-demand inbox scans
```

| Path | What it is |
|---|---|
| [`spam_detection/`](spam_detection/) | Model training, the REST API, feedback loop, monitoring |
| [`gmail_spam_detection_workflow.json`](gmail_spam_detection_workflow.json) | n8n workflow: Gmail trigger + the site's scan webhook |
| [`extension/`](extension/) | Chrome extension that badges each inbox row |
| [`web/`](web/) | The site: landing page, user dashboard, admin console (React + Vite) |

## Run it

Three things have to be running. Use a separate terminal for each.

**1. The API**

```bash
pip install -r spam_detection/requirements.txt
python spam_detection/generate_key.py --name local      # prints an sk-spam-... key
python spam_detection/api_server.py --model baseline
```

A trained baseline model is checked in, so this works without training first.

**2. n8n** — import the workflow, attach credentials, publish. Step by step in
[`spam_detection/N8N_INTEGRATION.md`](spam_detection/N8N_INTEGRATION.md).

**3. The site** (needs Node.js 20 or newer)

```bash
cd web
npm install        # first time only
npm run dev
```

Open <http://127.0.0.1:5173>, sign in with any name and email, then go to
**Settings**, paste your API key and click **Save & test**. After that
**Analyze Email** and **Inbox Scanner** work against your own model and Gmail.

Sign-in is a demo: there is no account system yet, so it accepts anything. The
API key is what actually protects the API. [`web/README.md`](web/README.md)
lists which screens show live data and which are still samples.

## Docs

- [`spam_detection/README.md`](spam_detection/README.md) — training and prediction
- [`spam_detection/PRODUCTION_README.md`](spam_detection/PRODUCTION_README.md) — API endpoints, feedback loop, monitoring, other models
- [`spam_detection/N8N_INTEGRATION.md`](spam_detection/N8N_INTEGRATION.md) — n8n setup and troubleshooting
- [`extension/README.md`](extension/README.md) — the browser extension
- [`web/README.md`](web/README.md) — the site: what is live, what is sample, where data is kept

## What to expect from the model

The baseline BiLSTM is trained on older public corpora (Enron/TREC). On the
held-out test split of that corpus it scores 99.47% accuracy (F1 0.9955, ROC
AUC 0.9996), but on a real inbox its raw label over-flags legitimate mail. The pipeline therefore
only *acts* on a much stricter rule (see the n8n guide); anything the model
calls spam below that bar is shown as `SUSPICIOUS`, not archived.
