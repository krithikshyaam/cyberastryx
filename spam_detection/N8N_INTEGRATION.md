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
| Gmail Trigger, Get a message, **Get many messages**, Add suspected-spam label, Add label to message1 | Gmail OAuth2 |
| Classify Email | Header Auth (below) |

*Get many messages* is easy to miss — it sits on the webhook branch — and the
workflow cannot be published without it.

**The suspected-spam label.** Spam is labelled, not moved: it stays in the
inbox with a label you can review. In Gmail, create a label named
`Cyberastryx: suspected spam` (Settings → Labels → Create new label). Then open
*Add suspected-spam label* and choose it under *Label Names or IDs*, replacing
the placeholder `CHOOSE_YOUR_SUSPECTED_SPAM_LABEL`. Gmail gives every account
its own label ids, so the workflow file cannot carry one. Until you choose it,
emails that meet the rule fail at that node and nothing is labelled.

**Header Auth credential:**

| Field | Value |
|---|---|
| Name | `Authorization` |
| Value | `Bearer sk-spam-...` (the word `Bearer`, a space, then your key) |

If n8n runs in Docker, change the *Classify Email* URL from `127.0.0.1` to
`http://host.docker.internal:8000/v1/classify`, and start the API with
`--host 0.0.0.0`, because by default it listens on this machine only.

## 4. Publish

Click **Publish** (top right). n8n 2.x replaced the old *Active* toggle with
this button. Until the workflow is published the production webhook does not
exist, and calls to it fail with *"webhook is not registered"*.

Publishing also starts the Gmail Trigger, so labelling of new mail begins
immediately. To run only the site scanner, deactivate *Add suspected-spam
label* before publishing.

## 5. Check it

```bash
curl "http://localhost:5678/webhook/cyberastryx-scan?limit=3&filter=INBOX"
```

This should return a JSON list of emails with a `verdict`, `risk` and
`confidence` each. Use `/webhook/`, not `/webhook-test/`: the test URL only
answers once, right after you click *Execute workflow* in the editor.

---

## The decision rule

The *If* node does not act on the raw label. An email is labelled as suspected
spam only when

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
logged prediction for that email. See `PRODUCTION_GUIDE.md` → U3.

---

## Protecting the scan webhook

The site never calls n8n itself. It asks the API, and the API calls the webhook
of the signed-in account, sending a secret in the `X-Cyberastryx-Secret` header.
Until n8n checks that header, anyone who can reach n8n can start a scan.

1. Show the secret:

   ```bash
   python spam_detection/manage_users.py webhook-secret
   ```

2. In n8n, create a **Header Auth** credential named `Cyberastryx webhook secret`:

   | Field | Value |
   |---|---|
   | Name | `X-Cyberastryx-Secret` |
   | Value | the secret, with no `Bearer` prefix |

3. Open the **Webhook** node, set *Authentication* to **Header Auth**, pick that
   credential, and save.

## Adding another person's Gmail

Simpler: let them click **Connect Gmail** in the site's Inbox Scanner, which
needs no n8n at all (README, *Connecting Gmail*). To use n8n instead, each
Gmail account has its own copy of the workflow. For a new person:

1. Create their website account under **Admin → Users**.
2. If your Google OAuth app is in *Testing*, add their Gmail address as a test
   user in Google Cloud Console.
3. In n8n, add a **Gmail OAuth2** credential and have them sign in to Google.
4. **Duplicate** the workflow and give the copy these changes:

   | Node | Change |
   |---|---|
   | Webhook | A path of its own, such as `cyberastryx-scan-anya`. Two published workflows cannot share a path. |
   | Gmail Trigger, Get a message, Get many messages, Add suspected-spam label, Add label to message1 | Their Gmail credential |
   | Classify Email | A new Header Auth credential holding their API key (next step) |

5. Create their API key. Its predictions then count for their account, and it
   has no admin rights:

   ```bash
   python spam_detection/manage_users.py key anya@example.com
   ```

6. Publish the copy.
7. Under **Admin → Users**, click **Connect** on their row and paste the
   webhook address: `http://localhost:5678/webhook/cyberastryx-scan-anya`.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `webhook ... is not registered` | Workflow not published (step 4) |
| Cannot publish: *Missing required credential: gmailOAuth2* | *Get many messages* has no Gmail credential (step 3) |
| Webhook returns an empty body | A node failed — almost always *Classify Email* because the API is not running. See n8n → Executions |
| *Classify Email*: 401 | Header Auth value is missing the `Bearer ` prefix, or the key was revoked |
| *Classify Email*: connection refused | API not running, or n8n is in Docker and needs `host.docker.internal` |
| Site says *n8n has no such webhook* | Workflow not published, or the address under Admin → Users is wrong |
| Site says *n8n refused the scan* | The secret in the Webhook node's credential differs from `manage_users.py webhook-secret` |
| Site says *No inbox is connected* | Connect the account under Admin → Users |
| `refresh token is invalid, expired, revoked` | Google ended the Gmail sign-in. Reconnect the credential. In *Testing* mode this happens every 7 days, so publish the OAuth app. |
