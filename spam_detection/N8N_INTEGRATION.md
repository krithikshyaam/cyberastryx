# n8n Integration Guide

The repo ships one workflow, [`gmail_spam_detection_workflow.json`](../gmail_spam_detection_workflow.json).
It does two jobs:

```
Gmail Trigger ─► Get a message ─┐
                                ├─► Edit Fields ─► Classify Email ─┬─► From Gmail Trigger? ─► If ─┬─► label SPAM, remove INBOX
Webhook ─► Get many messages ───┘                                  │                              └─► keep in INBOX
                                                                   └─► Code ─► Respond to Webhook
```

- **Gmail Trigger path** — every new email is classified; spam is labelled
  `SPAM` and taken out of the inbox.
- **Webhook path** — the site's Inbox Scanner (`web/`) calls it to scan the
  inbox on demand. It is read-only: the *From Gmail Trigger?* node stops webhook runs
  before any label is added or removed.

Tested with n8n 2.11.

---

## 1. Start the API and create a key

```bash
cd spam_detection
python generate_key.py --name n8n
python api_server.py --model baseline
```

Leave the server running. It listens on `http://127.0.0.1:8000`.

## 2. Import the workflow

In n8n: **Workflows → Import from file →** `gmail_spam_detection_workflow.json`.

## 3. Attach credentials

Imported nodes point at credential IDs from another machine, so each one has to
be re-linked. Open the node and pick the credential under *Credential to
connect with*.

| Node | Credential |
|---|---|
| Gmail Trigger, Get a message, **Get many messages**, Add label to message, Remove label from message, Add label to message1 | Gmail OAuth2 |
| Classify Email | Header Auth (below) |

*Get many messages* is easy to miss — it sits on the webhook branch — and the
workflow cannot be published without it.

**Header Auth credential:**

| Field | Value |
|---|---|
| Name | `Authorization` |
| Value | `Bearer sk-spam-...` (the word `Bearer`, a space, then your key) |

If n8n runs in Docker, change the *Classify Email* URL from `127.0.0.1` to
`http://host.docker.internal:8000/v1/classify`.

## 4. Publish

Click **Publish** (top right). n8n 2.x replaced the old *Active* toggle with
this button. Until the workflow is published the production webhook does not
exist, and calls to it fail with *"webhook is not registered"*.

Publishing also starts the Gmail Trigger, so auto-archiving of new mail begins
immediately. To run only the site scanner, deactivate *Add label to message*
and *Remove label from message* before publishing.

## 5. Check it

```bash
curl "http://localhost:5678/webhook/cyberastryx-scan?limit=3&filter=INBOX"
```

This should return a JSON list of emails with a `verdict`, `risk` and
`confidence` each. Use `/webhook/`, not `/webhook-test/`: the test URL only
answers once, right after you click *Execute workflow* in the editor.

---

## The decision rule

The *If* node does not act on the raw label. An email is archived only when

- the model's label is `SPAM`, **and**
- `confidence >= 0.85`, **and**
- if Gmail has put it in any category (`CATEGORY_PERSONAL` included, so in
  practice nearly always): `spam_prob >= 0.99`.

Site scans show the same thing as a verdict: `SPAM` when all three hold,
`SUSPICIOUS` when the model said spam but the email fell short of 0.99.
`evaluate_classifier_api.py` and the browser extension apply the same rule.

## Feedback (optional)

To teach the model from corrections, add an HTTP Request node:

```
POST http://127.0.0.1:8000/feedback          (same Header Auth credential)
{
  "text"           : "{{ $('Edit Fields').item.json.emailText }}",
  "correct_label"  : "HAM",
  "predicted_label": "{{ $json.label }}",
  "email_id"       : "{{ $('Edit Fields').item.json.id }}"
}
```

*Classify Email* already sends `email_id`, so a correction is matched to the
logged prediction for that email. See `PRODUCTION_README.md` → U3.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `webhook ... is not registered` | Workflow not published (step 4) |
| Cannot publish: *Missing required credential: gmailOAuth2* | *Get many messages* has no Gmail credential (step 3) |
| Webhook returns an empty body | A node failed — almost always *Classify Email* because the API is not running. See n8n → Executions |
| *Classify Email*: 401 | Header Auth value is missing the `Bearer ` prefix, or the key was revoked |
| *Classify Email*: connection refused | API not running, or n8n is in Docker and needs `host.docker.internal` |
| Site says the webhook did not answer | Workflow not published, or the webhook address in the site's Settings is wrong |
