// The dashboards, against a stand-in for the API.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import UserDashboard from "../src/components/user/UserDashboard";
import AdminDashboard from "../src/components/admin/AdminDashboard";
import { session } from "../src/lib/settings";

const json = (status, body) => new Response(JSON.stringify(body), { status });
const person = (id, role, extra = {}) => ({
  id, email: `p${id}@example.com`, name: `Person ${id}`, role, active: true,
  created_at: "2026-11-01T00:00:00Z", last_login: null, webhook_url: null, ...extra,
});

function mockApi(routes) {
  const calls = [];
  vi.stubGlobal("fetch", vi.fn(async (url, init = {}) => {
    const path = new URL(url).pathname;
    calls.push({ path, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body) : undefined });
    const route = routes[`${init.method ?? "GET"} ${path}`] ?? routes[path];
    return route ? route(calls.at(-1)) : json(404, { detail: "not here" });
  }));
  return calls;
}

const classification = (spam_prob, extra = {}) => () => json(200, {
  label: spam_prob >= 0.5 ? "SPAM" : "HAM", confidence: spam_prob >= 0.5 ? spam_prob : 1 - spam_prob,
  spam_prob, ham_prob: 1 - spam_prob, action: "", ...extra,
});

async function analyze(text) {
  fireEvent.click(screen.getAllByRole("button", { name: "Analyze Email" })[0]);
  fireEvent.change(screen.getByLabelText("Email content"), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: /^analy[sz]e$/i }));
}

beforeEach(() => {
  localStorage.clear();
  // Charts measure their box; jsdom has no layout.
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  session.end();
});

describe("UserDashboard, Analyze Email", () => {
  beforeEach(() => session.start("sess-1", person(3, "user")));

  it.each([
    [0.995, "Spam"],
    [0.9, "Suspicious"],
    [0.1, "Safe"],
  ])("shows a spam probability of %s as %s", async (p, verdict) => {
    mockApi({ "/health": () => json(200, { status: "ok" }), "/v1/classify": classification(p) });
    render(<UserDashboard onNavigate={() => {}} />);
    await analyze("Subject: hello From: a@b.c some words here");
    expect(await screen.findByText(verdict.toUpperCase())).toBeTruthy();
  });

  it("sends the text with the request and records it in history", async () => {
    const calls = mockApi({ "/health": () => json(200, { status: "ok" }), "/v1/classify": classification(0.1) });
    render(<UserDashboard onNavigate={() => {}} />);
    await analyze("Lunch on Thursday?");
    await screen.findByText("SAFE");
    expect(calls.find((c) => c.path === "/v1/classify").body.text).toBe("Lunch on Thursday?");
    expect(localStorage.getItem("cyberastryx.history.3") ?? JSON.stringify(localStorage)).toContain("Lunch on Thursday?");
  });

  it("says unreadable mail was left alone, not found safe", async () => {
    mockApi({ "/health": () => json(200, { status: "ok" }), "/v1/classify": () => json(200, { label: "HAM", confidence: 0.5, spam_prob: 0.5, ham_prob: 0.5, action: "", low_evidence: true }) });
    render(<UserDashboard onNavigate={() => {}} />);
    await analyze("您好");
    expect((await screen.findByRole("status")).textContent).toContain("left alone, not found to be safe");
  });

  it("names the link that makes unreadable mail suspicious", async () => {
    mockApi({ "/health": () => json(200, { status: "ok" }), "/v1/classify": classification(0.9, { low_evidence: true, evidence: "links to r2.dev" }) });
    render(<UserDashboard onNavigate={() => {}} />);
    await analyze("您的账户 https://pub-1.r2.dev/x");
    expect((await screen.findByRole("status")).textContent).toContain("links to r2.dev");
    expect(screen.getByText("SUSPICIOUS")).toBeTruthy();
  });

  it("shows a server error instead of a result", async () => {
    mockApi({ "/health": () => json(200, { status: "ok" }), "/v1/classify": () => json(500, { detail: "Internal error" }) });
    render(<UserDashboard onNavigate={() => {}} />);
    await analyze("anything at all");
    await waitFor(() => expect(document.body.textContent).toContain("API returned HTTP 500"));
    expect(screen.queryByText("SAFE")).toBeNull();
  });

  it("ends the session when the API no longer accepts it", async () => {
    mockApi({ "/health": () => json(200, { status: "ok" }), "/v1/classify": () => json(401, { detail: "Session expired" }) });
    render(<UserDashboard onNavigate={() => {}} />);
    await analyze("anything at all");
    await waitFor(() => expect(session.get()).toBeNull());
  });
});

describe("AdminDashboard", () => {
  beforeEach(() => session.start("sess-1", person(1, "admin")));

  it("lists the accounts and which have an inbox connected", async () => {
    mockApi({
      "/health": () => json(200, { status: "ok" }),
      "/admin/users": () => json(200, [person(1, "admin"), person(3, "user", { webhook_url: "http://localhost:5678/webhook/x" })]),
    });
    render(<AdminDashboard onNavigate={() => {}} />);
    fireEvent.click(screen.getAllByRole("button", { name: "Users" })[0]);
    expect(await screen.findByText("p3@example.com")).toBeTruthy();
    expect(screen.getByText("p1@example.com")).toBeTruthy();
  });

  it("shows logged events with their level and source", async () => {
    mockApi({
      "/health": () => json(200, { status: "ok" }),
      "/admin/logs": () => json(200, [{ ts: "2026-11-06T09:21:46Z", level: "WARN", source: "auth", message: "Refused sign-in for p3@example.com" }]),
    });
    render(<AdminDashboard onNavigate={() => {}} />);
    fireEvent.click(screen.getAllByRole("button", { name: "System Logs" })[0]);
    expect(await screen.findByText("Refused sign-in for p3@example.com")).toBeTruthy();
    expect(screen.getByText("[auth]")).toBeTruthy();
  });

  it("asks the API for one level when filtered", async () => {
    const calls = mockApi({ "/health": () => json(200, { status: "ok" }), "/admin/logs": () => json(200, []) });
    render(<AdminDashboard onNavigate={() => {}} />);
    fireEvent.click(screen.getAllByRole("button", { name: "System Logs" })[0]);
    await screen.findByText("Nothing logged yet.");
    fireEvent.click(screen.getByRole("button", { name: "error" }));
    await waitFor(() => expect(calls.some((c) => c.path === "/admin/logs" && fetch.mock.calls.at(-1)[0].includes("level=ERROR"))).toBe(true));
  });
});

describe("UserDashboard, connecting Gmail", () => {
  const gmail = (extra) => () => json(200, { configured: true, connected: false, address: null, connected_at: null, checked_at: null, problem: null, ...extra });
  const base = { "/health": () => json(200, { status: "ok" }), "/v1/inbox/status": () => json(200, { configured: false, n8n_up: false }) };
  const openInbox = () => fireEvent.click(screen.getAllByRole("button", { name: "Inbox Scanner" })[0]);

  beforeEach(() => session.start("sess-1", person(3, "user")));
  afterEach(() => window.history.replaceState(null, "", "/"));

  it("offers to connect the person's own Gmail and sends them to Google", async () => {
    const calls = mockApi({ ...base, "/v1/gmail/status": gmail(), "/v1/gmail/connect": () => json(200, { url: "about:blank#google" }) });
    render(<UserDashboard onNavigate={() => {}} />);
    openInbox();
    fireEvent.click(await screen.findByRole("button", { name: /Connect Gmail/ }));
    await waitFor(() => expect(calls.some((c) => c.path === "/v1/gmail/connect")).toBe(true));
    expect(calls.find((c) => c.path === "/v1/gmail/connect").body).toEqual({ return_to: "http://127.0.0.1:5173/" });
  });

  it("shows the connected Gmail and disconnects it", async () => {
    let connected = true;
    const calls = mockApi({
      ...base,
      "/v1/gmail/status": () => (connected ? gmail({ connected: true, address: "anya@gmail.com" })() : gmail()()),
      "/v1/gmail/disconnect": () => { connected = false; return json(200, { disconnected: "anya@gmail.com" }); },
    });
    render(<UserDashboard onNavigate={() => {}} />);
    openInbox();
    expect(await screen.findByText("anya@gmail.com")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Disconnect" }));
    expect(await screen.findByRole("button", { name: /Connect Gmail/ })).toBeTruthy();
    expect(calls.some((c) => c.path === "/v1/gmail/disconnect" && c.method === "POST")).toBe(true);
  });

  it("asks to connect again when Google ended the connection", async () => {
    mockApi({ ...base, "/v1/gmail/status": gmail({ connected: true, address: "anya@gmail.com", problem: "Google ended this Gmail connection. Connect Gmail again." }) });
    render(<UserDashboard onNavigate={() => {}} />);
    openInbox();
    expect((await screen.findByRole("alert")).textContent).toContain("Connect Gmail again");
    expect(screen.getByRole("button", { name: "Connect Gmail again" })).toBeTruthy();
  });

  it("explains that the server has no Google sign-in set up", async () => {
    mockApi({ ...base, "/v1/gmail/status": gmail({ configured: false }) });
    render(<UserDashboard onNavigate={() => {}} />);
    openInbox();
    expect(await screen.findByText(/not set up on this server/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Connect Gmail/ })).toBeNull();
  });

  it("opens the scanner after Google's sign-in and says how it went, once", async () => {
    window.history.replaceState(null, "", "/?gmail=taken");
    mockApi({ ...base, "/v1/gmail/status": gmail() });
    render(<UserDashboard onNavigate={() => {}} />);
    expect((await screen.findByRole("status")).textContent).toContain("already connected to another");
    expect(window.location.search).toBe("");
  });
});

describe("UserDashboard, asking for Gmail access", () => {
  const status = (extra) => () => json(200, { configured: true, connected: false, address: null, connected_at: null, checked_at: null, problem: null, ...extra });
  const base = { "/health": () => json(200, { status: "ok" }), "/v1/inbox/status": () => json(200, { configured: false, n8n_up: false }) };

  beforeEach(() => session.start("sess-1", person(7, "user")));
  afterEach(() => window.history.replaceState(null, "", "/"));

  it("asks a person with no Gmail connected to give access, and sends them to Google", async () => {
    const calls = mockApi({ ...base, "/v1/gmail/status": status(), "/v1/gmail/connect": () => json(200, { url: "about:blank#google" }) });
    render(<UserDashboard onNavigate={() => {}} />);
    const dialog = await screen.findByRole("dialog", { name: "Give access to your Gmail" });
    expect(dialog.textContent).toContain("Nothing is deleted, moved or sent");
    fireEvent.click(screen.getByRole("button", { name: /Give access/ }));
    await waitFor(() => expect(calls.some((c) => c.path === "/v1/gmail/connect")).toBe(true));
  });

  it("remembers Not now for that person", async () => {
    mockApi({ ...base, "/v1/gmail/status": status() });
    const { unmount } = render(<UserDashboard onNavigate={() => {}} />);
    fireEvent.click(await screen.findByRole("button", { name: "Not now" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    unmount();
    render(<UserDashboard onNavigate={() => {}} />);
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it.each([
    ["Gmail is already connected", { connected: true, address: "a@gmail.com" }],
    ["the server has no Google sign-in", { configured: false }],
  ])("does not ask when %s", async (_, extra) => {
    mockApi({ ...base, "/v1/gmail/status": status(extra) });
    render(<UserDashboard onNavigate={() => {}} />);
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("scans the inbox as soon as access is given", async () => {
    window.history.replaceState(null, "", "/?gmail=connected");
    const calls = mockApi({
      ...base,
      "/v1/gmail/status": status({ connected: true, address: "a@gmail.com" }),
      "/v1/inbox/scan": () => json(200, [{ id: "m1", subject: "Your receipt", from: "shop@example.com", snippet: "", verdict: "CLEAN", confidence: 0.9, risk: 10, date: "2026-11-07T10:00:00Z" }]),
    });
    render(<UserDashboard onNavigate={() => {}} />);
    expect(await screen.findByText("Your receipt")).toBeTruthy();
    expect(calls.filter((c) => c.path === "/v1/inbox/scan")).toHaveLength(1);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("does not scan or ask again when access was refused", async () => {
    window.history.replaceState(null, "", "/?gmail=denied");
    const calls = mockApi({ ...base, "/v1/gmail/status": status() });
    render(<UserDashboard onNavigate={() => {}} />);
    expect((await screen.findByRole("status")).textContent).toContain("cancelled");
    expect(calls.some((c) => c.path === "/v1/inbox/scan")).toBe(false);
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("moving between the consoles", () => {
  it("takes an admin from the admin console to their own inbox and back", async () => {
    session.start("sess-1", person(1, "admin"));
    mockApi({ "/health": () => json(200, { status: "ok" }) });
    const onNavigate = vi.fn();
    render(<AdminDashboard onNavigate={onNavigate} />);
    fireEvent.click(screen.getByRole("button", { name: "My inbox" }));
    expect(onNavigate).toHaveBeenCalledWith("user-dashboard");
    cleanup();
    render(<UserDashboard onNavigate={onNavigate} />);
    fireEvent.click(screen.getByRole("button", { name: "Admin console" }));
    expect(onNavigate).toHaveBeenCalledWith("admin-dashboard");
  });

  it("shows no admin console link to other people", () => {
    session.start("sess-1", person(3, "user"));
    mockApi({ "/health": () => json(200, { status: "ok" }) });
    render(<UserDashboard onNavigate={() => {}} />);
    expect(screen.queryByRole("button", { name: "Admin console" })).toBeNull();
  });
});
