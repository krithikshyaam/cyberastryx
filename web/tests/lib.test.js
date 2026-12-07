// The site's logic that does not need a server.
import { beforeEach, describe, expect, it } from "vitest";
import { history, pct, timeAgo, toCsv } from "../src/lib/history";
import { session, settings } from "../src/lib/settings";
import { normaliseVerdict, riskLevel, verdictOf } from "../src/lib/verdict";

const user = (id, email) => ({ id, email, name: "N", role: "user", active: true, created_at: "", last_login: null, webhook_url: null });
const entry = { source: "Manual", subject: "Hi", from: "", verdict: "Safe", risk: 1, confidence: 99, ms: 1 };

beforeEach(() => {
  session.end();
  localStorage.clear();
});

describe("verdictOf", () => {
  const r = (label, confidence, spam_prob) => ({ label, confidence, spam_prob });
  it("needs both bars before calling something spam", () => {
    expect(verdictOf(r("SPAM", 0.995, 0.995))).toBe("Spam");
    expect(verdictOf(r("SPAM", 0.9, 0.9))).toBe("Suspicious");
    expect(verdictOf(r("HAM", 0.9, 0.1))).toBe("Safe");
  });
});

describe("normaliseVerdict and riskLevel", () => {
  it("reads every verdict n8n and the checkers send", () => {
    expect(normaliseVerdict("SPAM")).toBe("Spam");
    expect(normaliseVerdict("PHISHING")).toBe("Spam");
    expect(normaliseVerdict("suspicious")).toBe("Suspicious");
    expect(normaliseVerdict("CLEAN")).toBe("Safe");
    expect(normaliseVerdict(undefined)).toBe("Unknown");
  });
  it("buckets risk", () => {
    expect([99, 85, 50, 49].map(riskLevel)).toEqual(["Critical", "High", "Medium", "Low"]);
  });
});

describe("CSV export", () => {
  const cell = (value) => toCsv([{ a: value }], ["a"]).split("\r\n")[1];

  it.each(["=HYPERLINK(1)", "+1", "-1", "@SUM(A1)", "\tx", "\rx"])("neutralises the formula %j", (value) => {
    expect(cell(value).replace(/^"/, "")).toMatch(/^'/);
  });
  it("leaves numbers and ordinary text alone", () => {
    expect(cell(-0.5)).toBe("-0.5");
    expect(cell("Hello")).toBe("Hello");
  });
  it("quotes commas, quotes and newlines", () => {
    expect(cell('a,"b"')).toBe('"a,""b"""');
  });
  it("leaves empty values empty", () => {
    expect(cell(null)).toBe("");
  });
});

describe("history", () => {
  it("is kept per account", () => {
    session.start("t1", user(1, "a@example.com"));
    history.add([entry]);
    expect(history.get()).toHaveLength(1);
    session.start("t2", user(2, "b@example.com"));
    expect(history.get()).toHaveLength(0);
    session.start("t1", user(1, "a@example.com"));
    expect(history.get()).toHaveLength(1);
  });
  it("does not inherit a list when a recreated database reuses an id", () => {
    session.start("t1", user(1, "a@example.com"));
    history.add([entry]);
    session.start("t2", user(1, "other@example.com"));
    expect(history.get()).toHaveLength(0);
  });
});

describe("session and settings", () => {
  it("ignores a session saved by the old demo sign-in", () => {
    session.end();
    expect(session.get()).toBeNull();
  });
  it("drops the API key and webhook older versions stored", () => {
    settings.set({ apiUrl: "http://x:1///" });
    expect(settings.get()).toEqual({ apiUrl: "http://x:1" });
  });
  it("updates the account but keeps the token", () => {
    session.start("t1", user(1, "a@example.com"));
    session.setUser({ ...user(1, "a@example.com"), role: "admin" });
    expect(session.get()).toMatchObject({ token: "t1", user: { role: "admin" } });
  });
});

describe("formatting", () => {
  it("formats percentages and blanks", () => {
    expect(pct(0.1234, 2)).toBe("12.34%");
    expect(pct(null)).toBe("—");
  });
  it("says how long ago", () => {
    expect(timeAgo(new Date(Date.now() - 2 * 3600e3).toISOString())).toBe("2h ago");
  });
});
