# Cyberastryx

Spam detection for Gmail, built around a locally trained model.

```
                 spam_detection/api_server.py   (FastAPI, port 8000)
                                ▲
        ┌───────────────────────┼────────────────────────┐
   n8n workflow           extension/              cyberastryx_site.html
   auto-archives spam     badges Gmail rows       scans the inbox on demand
   as mail arrives        in the browser          (through the n8n webhook)
```

| Path | What it is |
|---|---|
| [`spam_detection/`](spam_detection/) | Model training, the REST API, feedback loop, monitoring |
| [`gmail_spam_detection_workflow.json`](gmail_spam_detection_workflow.json) | n8n workflow: Gmail trigger + the site's scan webhook |
| [`extension/`](extension/) | Chrome extension that badges each inbox row |
| [`cyberastryx_site.html`](cyberastryx_site.html) | Landing page with the inbox scanner and a manual demo |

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

**3. The site**

```bash
python -m http.server 5500
```

Open <http://127.0.0.1:5500/cyberastryx_site.html> and click **Scan Inbox**.

> Serve the site with a plain static server, not an auto-reloading one such as
> VS Code Live Server. The API writes its logs inside this folder on every
> request, which makes a live-reload server refresh the page mid-scan and wipe
> the results.

For the manual demo panel, paste your API key into its *API key* field; it is
kept in the browser, not in the file.

## Docs

- [`spam_detection/README.md`](spam_detection/README.md) — training and prediction
- [`spam_detection/PRODUCTION_README.md`](spam_detection/PRODUCTION_README.md) — API endpoints, feedback loop, monitoring, other models
- [`spam_detection/N8N_INTEGRATION.md`](spam_detection/N8N_INTEGRATION.md) — n8n setup and troubleshooting
- [`extension/README.md`](extension/README.md) — the browser extension

## What to expect from the model

The baseline BiLSTM is trained on older public corpora (Enron/TREC), and on a
real inbox its raw label over-flags legitimate mail. The pipeline therefore
only *acts* on a much stricter rule (see the n8n guide); anything the model
calls spam below that bar is shown as `SUSPICIOUS`, not archived.
