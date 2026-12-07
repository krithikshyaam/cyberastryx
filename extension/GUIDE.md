# CyberAstryx Inbox Guard

A Chrome extension that scores every row in your Gmail inbox against the local
CyberAstryx classifier and badges it in place.

```
SPAM 99%   Congratulations! You have won...
CHECK 94%  Limited time offer inside...
OK 2%      Priya — standup moved to 3pm
```

## Install

1. Start the API server:

   ```bash
   cd spam_detection
   python api_server.py --model baseline
   ```

2. Open `chrome://extensions`, turn on **Developer mode**, click
   **Load unpacked**, and pick this `extension/` folder.

3. Click the extension icon. Set the API key if `api_keys.json` has one — the
   server runs open when that file is empty. Hit **Test connection**; it should
   report which model is being served.

4. Open Gmail. Badges appear on the thread list within a second.

## What the badges mean

| Badge | Meaning |
|---|---|
| `SPAM n%` | Cleared both bars — this is what the n8n workflow would label as suspected spam |
| `CHECK n%` | Model said spam, but below the action threshold |
| `OK n%` | Model said ham |
| `···` | Scoring in flight |
| `!` | API unreachable or erroring — hover for the reason |

The percentage is always `spam_prob`, so `OK 2%` and `SPAM 99%` read on the
same scale. Hover any badge for the exact probability, the confidence, and the
thresholds currently in force.

## Why `CHECK` exists

The n8n `If` node does not act on the raw label. It requires
`confidence >= 0.85` **and** `spam_prob >= 0.99` for anything Gmail has
categorised — and since Gmail stamps nearly every inbox message with some
`CATEGORY_*` label, `CATEGORY_PERSONAL` included, that second clause is in
force almost always. That downgrade is what moved precision from 0.42 to 0.69
on the real-inbox test set.

The extension reproduces it. `CHECK` is the band between what the model calls
spam and what the pipeline actually acts on, which is the most informative
place to look when you are tuning thresholds.

## Design notes

**All network calls happen in the service worker.** A content script on
`https://mail.google.com` inherits that page's origin rules, so its fetch to
`http://127.0.0.1:8000` is blocked as mixed content. The service worker runs on
the `chrome-extension://` origin, where Chrome treats localhost as trustworthy.
This is the single most common reason a first attempt at this extension fails.

**The text format is load-bearing.** The extension builds
`Subject: <s> From: <f> <snippet[:2000]>`, matching the n8n Edit Fields node
byte for byte, so the extension and the workflow score the same input for the
same email. A different string is a different email as far as the model is
concerned.

**Verdicts are cached by thread id.** Gmail recycles DOM nodes on every scroll
and label change, so without the cache a `MutationObserver` fires hundreds of
duplicate requests a minute.

**Batch first, sequential as fallback.** The extension sends each page of rows
to `/v1/classify-batch` in one call, and drops back to per-email `/v1/classify`
if the server returns 404, so it still works against a checkout that predates
the batch endpoint.

## Tuning

The options page exposes both thresholds. Changing them repaints from cache —
no re-scoring, no extra API calls — so you can watch the SPAM/CHECK boundary
move across your real inbox instantly.

## Known limits

- **Gmail DOM selectors.** Row scraping keys off `tr.zA`, `span[email]`,
  `.bog`, `.y2`. These have been stable for years, but they are Gmail's
  internals, not an API. If badges stop appearing, check these first.
- **List view only.** Nothing is injected into an opened message.
- **Snippet, not body.** Gmail's list view exposes roughly 100 characters of
  preview, so the model sees far less than the 2000-character slice n8n sends
  after a full message fetch. Expect the extension and the workflow to disagree
  on borderline mail.
