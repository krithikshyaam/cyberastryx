/*
 * content.js — scrape Gmail's thread list, badge every row with a verdict.
 *
 * Two details decide whether this agrees with the n8n pipeline on the same
 * mail, and both are easy to get wrong:
 *
 * 1. The text format. The Edit Fields node in gmail_spam_detection_workflow
 *    sends "Subject: <s> From: <f> <snippet>". Building the identical string
 *    here means both paths hand the model the same input for the same email;
 *    any other shape and the model is scoring a different email.
 *
 * 2. The decision rule. The If node is not "label === SPAM" — it is
 *    confidence >= 0.85 AND, for anything Gmail has categorised, spam_prob
 *    >= 0.99. Gmail labels nearly every inbox message CATEGORY_SOMETHING
 *    (CATEGORY_PERSONAL included), so in practice that second clause applies
 *    to the whole inbox and 0.99 is the real bar. That gap is what took
 *    precision from 0.42 to 0.69, so it is reproduced here rather than
 *    reading the raw label.
 */

'use strict';

const SNIPPET_MAX = 2000;   // matches the n8n slice
const BATCH_MAX = 40;
const DEBOUNCE_MS = 400;
const RETRY_MS = 30000;      // a failed row is scored again after this long
const CACHE_MAX = 5000;      // verdicts kept; the oldest go first

const DEFAULTS = {
  enabled: true,
  showHam: true,
  confMin: 0.85,
  spamMin: 0.99,
};

let settings = Object.assign({}, DEFAULTS);

const verdicts = new Map();   // row key -> model result
const inflight = new Set();   // row keys currently being scored

chrome.storage.local.get(DEFAULTS, function (stored) {
  settings = Object.assign({}, DEFAULTS, stored);
  schedule();
});

chrome.storage.onChanged.addListener(function (changes, area) {
  if (area !== 'local') return;
  Object.keys(changes).forEach(function (k) {
    if (k in settings) settings[k] = changes[k].newValue;
  });
  // Thresholds moved: repaint from cache, no need to re-score anything.
  document.querySelectorAll('.cax-badge').forEach(function (b) { b.remove(); });
  schedule();
});

// ── Scraping ────────────────────────────────────────────────────────────────

function textOf(el) {
  return el ? (el.innerText || el.textContent || '').trim() : '';
}

function stripQuotes(s) {
  // The n8n node swaps double quotes for apostrophes while building its JSON.
  // Mirrored here so the two paths send byte-identical text.
  return s.replace(/"/g, "'");
}

function scrapeRow(tr) {
  const senderEl = tr.querySelector('span[email]');
  const name = senderEl ? senderEl.getAttribute('name') || '' : '';
  const addr = senderEl ? senderEl.getAttribute('email') || '' : '';
  const from = addr ? (name ? name + ' <' + addr + '>' : addr) : name;

  const subject = textOf(tr.querySelector('.bog'));
  // Gmail renders the snippet as " - the preview text"; drop the separator.
  const snippet = textOf(tr.querySelector('.y2')).replace(/^\s*-\s*/, '');

  if (!subject && !from && !snippet) return null;

  const text =
    'Subject: ' + stripQuotes(subject) +
    ' From: ' + stripQuotes(from) +
    ' ' + stripQuotes(snippet).slice(0, SNIPPET_MAX);

  return { subject: subject, from: from, snippet: snippet, text: text };
}

function hash(str) {
  let h = 5381;
  for (let i = 0; i < str.length; i++) h = ((h << 5) + h + str.charCodeAt(i)) | 0;
  return 'h' + (h >>> 0).toString(36);
}

function rowKey(tr, text) {
  // Gmail recycles DOM nodes aggressively, so the row's own id is useless as a
  // cache key. The thread id tells threads apart; the content hash is part of
  // the key too, because a reply changes the row's preview but not its thread,
  // and the new preview needs its own verdict.
  const holder = tr.hasAttribute('data-legacy-thread-id')
    ? tr
    : tr.querySelector('[data-legacy-thread-id], [data-thread-id]');
  const id =
    holder &&
    (holder.getAttribute('data-legacy-thread-id') ||
      holder.getAttribute('data-thread-id'));
  return (id ? id + ':' : '') + hash(text);
}

function remember(key, result) {
  verdicts.delete(key);          // re-insert, so Map order is oldest-first
  verdicts.set(key, result);
  if (verdicts.size > CACHE_MAX) verdicts.delete(verdicts.keys().next().value);
}

function verdictFor(result) {
  // A result without a probability (an error, or a reply missing an entry)
  // shows as an error rather than as a badge reading "undefined".
  return result.error ? 'ERROR' : decide(result) || 'ERROR';
}

// ── Verdict ─────────────────────────────────────────────────────────────────

function decide(r) {
  if (!r || typeof r.spam_prob !== 'number') return null;
  if (r.label !== 'SPAM') return 'HAM';
  // Model called it spam, but the shipped rule needs both bars cleared.
  if (r.confidence < settings.confMin || r.spam_prob < settings.spamMin) {
    return 'UNSURE';
  }
  return 'SPAM';
}

const LABELS = {
  SPAM: 'SPAM',
  UNSURE: 'CHECK',
  HAM: 'OK',
  PENDING: '···',
  ERROR: '!',
};

function paint(tr, verdict, result) {
  if (verdict === 'HAM' && !settings.showHam) {
    const stale = tr.querySelector('.cax-badge');
    if (stale) stale.remove();
    return;
  }

  const host = tr.querySelector('.y6') || tr.querySelector('.xY.a4W');
  if (!host) return;

  let badge = tr.querySelector('.cax-badge');
  if (!badge) {
    badge = document.createElement('span');
    badge.className = 'cax-badge';
    host.insertBefore(badge, host.firstChild);
  }

  badge.dataset.verdict = verdict;
  if (result && typeof result.spam_prob === 'number') {
    const pct = Math.round(result.spam_prob * 100);
    badge.textContent = LABELS[verdict] + ' ' + pct + '%';
    badge.title =
      'spam_prob ' + result.spam_prob.toFixed(4) +
      ' · confidence ' + Number(result.confidence).toFixed(4) +
      '\nbar: confidence >= ' + settings.confMin +
      ', spam_prob >= ' + settings.spamMin;
  } else {
    badge.textContent = LABELS[verdict];
    badge.title = (result && result.error) || 'Scoring…';
  }
}

// ── Scan loop ───────────────────────────────────────────────────────────────

function scan() {
  if (!settings.enabled) {
    document.querySelectorAll('.cax-badge').forEach(function (b) { b.remove(); });
    return;
  }

  const pending = [];
  const seen = new Set();

  document.querySelectorAll('tr.zA').forEach(function (tr) {
    const row = scrapeRow(tr);
    if (!row) return;

    const key = rowKey(tr, row.text);
    tr.dataset.caxKey = key;

    if (verdicts.has(key)) {
      const result = verdicts.get(key);
      // An error is not a verdict: once it is old enough, score the row again,
      // so starting the API fixes the badges without reloading Gmail.
      if (!(result.error && Date.now() - result.at > RETRY_MS)) {
        paint(tr, verdictFor(result), result);
        return;
      }
      verdicts.delete(key);
    }

    paint(tr, 'PENDING', null);

    // One request per thread, even when the row appears twice mid-render.
    if (!inflight.has(key) && !seen.has(key)) {
      seen.add(key);
      pending.push({ key: key, text: row.text });
    }
  });

  for (let i = 0; i < pending.length; i += BATCH_MAX) {
    send(pending.slice(i, i + BATCH_MAX));
  }
}

function send(items) {
  items.forEach(function (i) { inflight.add(i.key); });

  chrome.runtime.sendMessage({ type: 'classify', items: items }, function (resp) {
    items.forEach(function (i) { inflight.delete(i.key); });

    if (chrome.runtime.lastError) {
      // Worker asleep or extension reloaded — drop it, the next scan retries.
      return;
    }

    if (!resp || !resp.ok) {
      const error = (resp && resp.error) || 'Unknown error';
      const at = Date.now();
      items.forEach(function (i) { remember(i.key, { error: error, at: at }); });
      repaint();
      // Its own timer: schedule() is reset by every Gmail DOM change, which
      // would keep cancelling a retry left on it.
      setTimeout(schedule, RETRY_MS + 100);
      return;
    }

    resp.data.forEach(function (r) {
      if (r && r.key) remember(r.key, r);
    });
    repaint();
  });
}

function repaint() {
  document.querySelectorAll('tr.zA').forEach(function (tr) {
    const key = tr.dataset.caxKey;
    if (!key || !verdicts.has(key)) return;
    paint(tr, verdictFor(verdicts.get(key)), verdicts.get(key));
  });
}

// ── Wiring ──────────────────────────────────────────────────────────────────

let timer = null;
function schedule() {
  clearTimeout(timer);
  timer = setTimeout(scan, DEBOUNCE_MS);
}

// Gmail is a single-page app: rows arrive by mutation, never by page load.
new MutationObserver(function (mutations) {
  // Ignore the storm our own badges cause.
  const external = mutations.some(function (m) {
    return !(m.target instanceof Element) || !m.target.closest('.cax-badge');
  });
  if (external) schedule();
}).observe(document.body, { childList: true, subtree: true });

window.addEventListener('hashchange', schedule);
schedule();
