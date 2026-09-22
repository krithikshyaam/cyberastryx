'use strict';

const DEFAULTS = {
  enabled: true,
  showHam: true,
  apiUrl: 'http://127.0.0.1:8000',
  apiKey: '',
  confMin: 0.85,
  spamMin: 0.99,
};

const $ = function (id) { return document.getElementById(id); };
const statusEl = $('status');

function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.className = 'status' + (kind ? ' ' + kind : '');
}

chrome.storage.local.get(DEFAULTS, function (s) {
  $('enabled').checked = s.enabled;
  $('showHam').checked = s.showHam;
  $('apiUrl').value = s.apiUrl;
  $('apiKey').value = s.apiKey;
  $('confMin').value = s.confMin;
  $('spamMin').value = s.spamMin;
});

function clamp(value, fallback) {
  const n = parseFloat(value);
  if (!isFinite(n) || n < 0 || n > 1) return fallback;
  return n;
}

function save(done) {
  const values = {
    enabled: $('enabled').checked,
    showHam: $('showHam').checked,
    apiUrl: $('apiUrl').value.trim() || DEFAULTS.apiUrl,
    apiKey: $('apiKey').value.trim(),
    confMin: clamp($('confMin').value, DEFAULTS.confMin),
    spamMin: clamp($('spamMin').value, DEFAULTS.spamMin),
  };

  // Reflect any value that was rejected, so a bad entry does not silently
  // save as something different from what is on screen.
  $('confMin').value = values.confMin;
  $('spamMin').value = values.spamMin;

  chrome.storage.local.set(values, done);
}

$('save').addEventListener('click', function () {
  save(function () {
    setStatus('Saved. Reload the Gmail tab if it is already open.', 'ok');
  });
});

$('test').addEventListener('click', function () {
  setStatus('Contacting server…');

  // Save first — the worker reads the URL and key out of storage, so testing
  // an unsaved field would quietly check the previous server instead.
  save(function () {
    // Route through the service worker: it holds the host permission, and an
    // options page fetch to plain http would hit the same mixed-content wall.
    chrome.runtime.sendMessage({ type: 'ping' }, onPing);
  });
});

function onPing(resp) {
  if (chrome.runtime.lastError) {
    setStatus(chrome.runtime.lastError.message, 'bad');
    return;
  }
  if (!resp || !resp.ok) {
    setStatus((resp && resp.error) || 'Unknown error', 'bad');
    return;
  }
  const d = resp.data || {};
  if (d.status === 'ok') {
    setStatus('Connected — serving the ' + d.model_type + ' model.', 'ok');
  } else {
    setStatus('Server up, but the model has not loaded (' + d.status + ').', 'bad');
  }
}
