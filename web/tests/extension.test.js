// The Gmail extension's content script, on a page shaped like Gmail's inbox.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const script = readFileSync(resolve(__dirname, "../../extension/content.js"), "utf8")
  .replace("'use strict';", "")
  .replace("const RETRY_MS = 30000;", "const RETRY_MS = 200;");

const row = (id, subject, snippet) => `
  <tr class="zA" data-legacy-thread-id="${id}">
    <td class="xY a4W"><div class="y6"><span class="bog">${subject}</span><span class="y2"> - ${snippet}</span></div></td>
    <td><span email="a@example.com" name="Alice">Alice</span></td>
  </tr>`;

const SPAM = { label: "SPAM", confidence: 0.995, spam_prob: 0.995 };
const HAM = { label: "HAM", confidence: 0.9, spam_prob: 0.1 };
const verdictFor = (text) => (text.includes("WIN CASH") ? SPAM : HAM);

// The script watches the page for good; each test must stop the last one's.
const observers = [];
const RealObserver = globalThis.MutationObserver;
globalThis.MutationObserver = class extends RealObserver {
  constructor(callback) {
    super(callback);
    observers.push(this);
  }
};

let api;
const badges = () => [...document.querySelectorAll(".cax-badge")].map((b) => b.textContent);
const settle = (ms = 700) => vi.advanceTimersByTimeAsync(ms);

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = `<table><tbody id="list">${row("t1", "Lunch?", "noon")}${row("t2", "WIN CASH", "claim")}</tbody></table>`;
  api = { up: true, sent: [], reply: (i) => ({ key: i.key, ...verdictFor(i.text) }) };
  globalThis.chrome = {
    storage: { local: { get: (d, cb) => setTimeout(() => cb(d), 0) }, onChanged: { addListener() {} } },
    runtime: {
      lastError: null,
      sendMessage(msg, cb) {
        api.sent.push(...msg.items.map((i) => i.text));
        setTimeout(() => cb(api.up ? { ok: true, data: msg.items.map(api.reply) } : { ok: false, error: "Cannot reach the API" }), 1);
      },
    },
  };
  new Function(script)();
});

afterEach(() => {
  observers.splice(0).forEach((o) => o.disconnect());
  vi.clearAllTimers();
  vi.useRealTimers();
  delete globalThis.chrome;
});

describe("content script", () => {
  it("builds the same text as the n8n workflow", async () => {
    await settle();
    expect(api.sent[0]).toBe("Subject: Lunch? From: Alice <a@example.com> noon");
  });

  it("badges rows using the decision rule", async () => {
    await settle();
    expect(badges()).toEqual(["OK 10%", "SPAM 100%"]);
  });

  it("calls a borderline row CHECK, not SPAM", async () => {
    api.reply = (i) => ({ key: i.key, label: "SPAM", confidence: 0.9, spam_prob: 0.9 });
    await settle();
    expect(badges()).toEqual(["CHECK 90%", "CHECK 90%"]);
  });

  it("recovers by itself when the API comes back", async () => {
    api.up = false;
    await settle();
    expect(badges()).toEqual(["!", "!"]);
    api.up = true;
    await settle(1200);
    expect(badges()).toEqual(["OK 10%", "SPAM 100%"]);
  });

  it("scores a thread again when a reply changes its preview", async () => {
    await settle();
    document.querySelector('[data-legacy-thread-id="t1"] .bog').textContent = "WIN CASH";
    await settle();
    expect(badges()[0]).toBe("SPAM 100%");
  });

  it("does not score the same row twice", async () => {
    await settle();
    document.body.appendChild(document.createElement("div"));
    await settle();
    expect(api.sent).toHaveLength(2);
  });

  it("shows an error for a malformed result", async () => {
    api.reply = (i) => ({ key: i.key });
    await settle();
    expect(badges()).toEqual(["!", "!"]);
  });
});
