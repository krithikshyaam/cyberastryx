/*
 * background.js — the only part of the extension that touches the network.
 *
 * This indirection is not architectural taste, it is a requirement. A content
 * script on https://mail.google.com inherits that page's origin rules, so its
 * fetch to http://127.0.0.1:8000 is blocked as mixed content. The service
 * worker runs on the chrome-extension:// origin, where Chrome treats localhost
 * as a trustworthy origin and lets the plain-http call through.
 */

'use strict';

const DEFAULTS = {
  apiUrl: 'http://127.0.0.1:8000',
  apiKey: '',
};

// Null until the first call tells us whether this server has /v1/classify-batch.
// Older checkouts of api_server.py only have the single-text endpoint.
let batchSupported = null;

function getSettings() {
  return new Promise((resolve) => chrome.storage.local.get(DEFAULTS, resolve));
}

async function buildRequest() {
  const { apiUrl, apiKey } = await getSettings();
  const base = (apiUrl || DEFAULTS.apiUrl).replace(/\/+$/, '');
  const headers = { 'Content-Type': 'application/json' };
  if (apiKey) headers['Authorization'] = 'Bearer ' + apiKey;
  return { base, headers };
}

async function classifyBatch(base, headers, items) {
  const resp = await fetch(base + '/v1/classify-batch', {
    method: 'POST',
    headers,
    body: JSON.stringify({ texts: items.map((i) => i.text) }),
  });

  if (resp.status === 404) return null;          // server predates the endpoint
  if (!resp.ok) throw new Error(await describe(resp));

  const data = await resp.json();
  const results = data.results || [];
  return items.map((item, i) => ({ key: item.key, ...(results[i] || {}) }));
}

async function classifySequential(base, headers, items) {
  const out = [];
  for (const item of items) {
    const resp = await fetch(base + '/v1/classify', {
      method: 'POST',
      headers,
      body: JSON.stringify({ text: item.text }),
    });
    if (!resp.ok) throw new Error(await describe(resp));
    out.push({ key: item.key, ...(await resp.json()) });
  }
  return out;
}

async function describe(resp) {
  let detail = '';
  try {
    const body = await resp.json();
    detail = body.detail || '';
  } catch (_) {
    /* non-JSON error body */
  }
  if (resp.status === 401) return 'HTTP 401 — bad or missing API key.';
  if (resp.status === 503) return 'HTTP 503 — model still loading on the server.';
  return 'HTTP ' + resp.status + (detail ? ' — ' + detail : '');
}

async function classify(items) {
  const { base, headers } = await buildRequest();

  if (batchSupported !== false) {
    const results = await classifyBatch(base, headers, items);
    if (results) {
      batchSupported = true;
      return results;
    }
    batchSupported = false;   // 404 — fall through, and stop trying next time
  }

  return classifySequential(base, headers, items);
}

async function ping() {
  const { base, headers } = await buildRequest();
  const resp = await fetch(base + '/health', { headers });
  if (!resp.ok) throw new Error(await describe(resp));
  return resp.json();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || (msg.type !== 'classify' && msg.type !== 'ping')) return;

  const work = msg.type === 'ping' ? ping() : classify(msg.items || []);

  work
    .then((data) => sendResponse({ ok: true, data }))
    .catch((err) => {
      // A refused connection surfaces as a bare "Failed to fetch", which tells
      // the user nothing about what to go and start.
      const raw = String((err && err.message) || err);
      const msgOut = /failed to fetch/i.test(raw)
        ? 'Cannot reach the API — is api_server.py running?'
        : raw;
      sendResponse({ ok: false, error: msgOut });
    });

  return true;   // keep the message channel open for the async reply
});
