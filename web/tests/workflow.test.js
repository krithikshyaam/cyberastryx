// The n8n workflow file, and the decision rule that lives in four places.
// n8n itself is not run: these evaluate the workflow's real expressions.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { MIN_CONFIDENCE, MIN_SPAM_PROB } from "../src/lib/verdict";

const root = resolve(__dirname, "../..");
const read = (path) => readFileSync(resolve(root, path), "utf8");
const workflow = JSON.parse(read("gmail_spam_detection_workflow.json"));
const node = (name) => workflow.nodes.find((n) => n.name === name);

/** Run the Edit Fields node's expression on one item, as n8n would. */
function editFields($json) {
  const template = node("Edit Fields").parameters.jsonOutput.replace(/^=/, "");
  const filled = template.replace(/\{\{([\s\S]*?)\}\}/g, (_, expr) => new Function("$json", `return (${expr});`)($json));
  return JSON.parse(filled);
}

const SUMMARY = {
  id: "abc", threadId: "t1", Subject: 'Say "hi"', From: "Ann <ann@example.com>",
  snippet: "the preview", internalDate: "1700000000000", labels: [{ id: "INBOX" }, { id: "CATEGORY_PERSONAL" }],
};
const FULL = {
  id: "abc", threadId: "t1", subject: 'Say "hi"', from: { text: "Ann <ann@example.com>" },
  text: 'Line one\r\n\tLine "two" \\ back\n\nLine three', date: "2026-01-02T03:04:05.000Z",
  labelIds: ["INBOX", "CATEGORY_UPDATES"],
};

describe("Edit Fields", () => {
  it("builds the production text from Gmail's summary format", () => {
    const out = editFields(SUMMARY);
    expect(out.emailText).toBe("Subject: Say 'hi' From: Ann <ann@example.com> the preview");
    expect(out.gmailCategory).toBe("CATEGORY_PERSONAL");
    expect(out.internalDate).toBe("1700000000000");
  });

  it("reads the whole body from the full format, and survives its line breaks and quotes", () => {
    const out = editFields(FULL);
    expect(out.emailText).toBe("Subject: Say 'hi' From: Ann <ann@example.com> Line one Line 'two' \\ back Line three");
    expect(out.gmailCategory).toBe("CATEGORY_UPDATES");
  });

  it("gives the Code node a date it can parse", () => {
    expect(new Date(Number(editFields(FULL).internalDate)).toISOString()).toBe(FULL.date);
  });

  it("falls back to the HTML, then the preview", () => {
    expect(editFields({ id: "1", html: "<p>Hello <b>there</b></p>" }).emailText).toContain("Hello there");
    expect(editFields({ id: "1", snippet: "only this" }).emailText).toContain("only this");
  });

  it("stops at 2,000 characters of body", () => {
    const out = editFields({ id: "1", text: "x".repeat(5000) });
    expect(out.emailText.match(/x+$/)[0]).toHaveLength(2000);
  });

  it("copes with a message that has nothing in it", () => {
    expect(editFields({ id: "1" }).emailText).toBe("Subject:  From:  ");
  });
});

describe("the workflow", () => {
  it("asks Gmail for full messages on both paths", () => {
    expect(node("Get a message").parameters.simple).toBe(false);
    expect(node("Get many messages").parameters.simple).toBe(false);
  });

  it("can never label or move mail from a webhook scan", () => {
    const { connections } = workflow;
    const targets = (name) => (connections[name]?.main ?? []).flat().map((c) => c.node);
    expect(targets("Classify Email")).toContain("From Gmail Trigger?");
    expect(targets("Classify Email")).not.toContain("If");
    expect(JSON.stringify(node("From Gmail Trigger?").parameters)).toContain("$('Webhook').isExecuted");
    expect(JSON.stringify(node("If").parameters)).toContain("$('Webhook').isExecuted");
  });

  it("sends the text and the email id to the API", () => {
    expect(node("Classify Email").parameters.jsonBody).toContain("email_id: $json.id");
  });
});

describe("the decision rule stays the same in all four places", () => {
  const workflowRule = JSON.stringify(node("If").parameters);
  const extension = read("extension/content.js");
  const evaluator = read("spam_detection/evaluate_classifier_api.py");

  it("minimum confidence", () => {
    expect(workflowRule).toContain(`m.confidence >= ${MIN_CONFIDENCE}`);
    expect(extension).toContain(`confMin: ${MIN_CONFIDENCE}`);
    expect(evaluator).toContain(`MIN_CONFIDENCE = ${MIN_CONFIDENCE}`);
  });

  it("minimum spam probability", () => {
    expect(workflowRule).toContain(`m.spam_prob < ${MIN_SPAM_PROB}`);
    expect(extension).toContain(`spamMin: ${MIN_SPAM_PROB}`);
    expect(evaluator).toContain(`CATEGORISED_MIN_SPAM_PROB = ${MIN_SPAM_PROB}`);
  });
});
