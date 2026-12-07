// Sign-in, against a stand-in for the API.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AuthPage from "../src/components/auth/AuthPage";
import { api, ApiError } from "../src/lib/api";
import { session } from "../src/lib/settings";

const json = (status, body) => new Response(JSON.stringify(body), { status });
const user = (role) => ({ id: 1, email: "a@example.com", name: "A", role, active: true, created_at: "", last_login: null, webhook_url: null });

function mockApi(routes) {
  const calls = [];
  vi.stubGlobal("fetch", vi.fn(async (url, init = {}) => {
    const path = new URL(url).pathname;
    calls.push({ path, headers: init.headers ?? {}, body: init.body });
    return routes[path] ? routes[path]() : json(404, {});
  }));
  return calls;
}

function signIn(password = "a-password") {
  fireEvent.change(screen.getByLabelText("Email address"), { target: { value: "a@example.com" } });
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: password } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

const config = (has_users = true, signup_open = false) => () => json(200, { has_users, signup_open });

beforeEach(() => {
  localStorage.clear();
  session.end();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("AuthPage", () => {
  it("shows the API's reason for a refused sign-in and starts no session", async () => {
    mockApi({ "/auth/config": config(), "/auth/login": () => json(401, { detail: "Wrong email or password." }) });
    render(<AuthPage mode="login" onNavigate={() => {}} />);
    signIn();
    expect((await screen.findByRole("alert")).textContent).toContain("Wrong email or password.");
    expect(session.get()).toBeNull();
  });

  it.each([["admin", "admin-dashboard"], ["user", "user-dashboard"]])("sends a %s to %s", async (role, page) => {
    mockApi({ "/auth/config": config(), "/auth/login": () => json(200, { token: "sess-1", user: user(role) }) });
    const onNavigate = vi.fn();
    render(<AuthPage mode="login" onNavigate={onNavigate} />);
    signIn();
    await waitFor(() => expect(onNavigate).toHaveBeenCalledWith(page));
    expect(session.get()?.token).toBe("sess-1");
  });

  it("explains how to create the first admin", async () => {
    mockApi({ "/auth/config": config(false) });
    render(<AuthPage mode="login" onNavigate={() => {}} />);
    expect((await screen.findByText(/manage_users.py add/)).textContent).toContain("--admin");
  });

  it("disables sign-up when the server has it closed", async () => {
    mockApi({ "/auth/config": config(true, false) });
    render(<AuthPage mode="register" onNavigate={() => {}} />);
    await screen.findByText(/Sign-up is closed/);
    expect(screen.getByRole("button", { name: "Create account" }).disabled).toBe(true);
  });

  it("says so when the API is not running", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    render(<AuthPage mode="login" onNavigate={() => {}} />);
    await screen.findByText(/Cannot reach the Cyberastryx API/);
  });
});

describe("the API client", () => {
  it("sends the session token", async () => {
    session.start("sess-1", user("user"));
    const calls = mockApi({ "/auth/me": () => json(200, user("user")) });
    await api.me();
    expect(calls[0].headers.Authorization).toBe("Bearer sess-1");
  });

  it("ends the session when the API rejects it", async () => {
    session.start("sess-1", user("user"));
    mockApi({ "/auth/me": () => json(401, { detail: "Your session has expired. Sign in again." }) });
    await expect(api.me()).rejects.toBeInstanceOf(ApiError);
    expect(session.get()).toBeNull();
  });

  it("does not touch the session on a wrong password", async () => {
    session.start("sess-1", user("user"));
    const calls = mockApi({ "/auth/login": () => json(401, { detail: "Wrong email or password." }) });
    await expect(api.login("a", "b", false)).rejects.toThrow("Wrong email or password.");
    expect(session.get()?.token).toBe("sess-1");
    expect(calls[0].headers.Authorization).toBeUndefined();
  });

  it("shows why a scan failed, in the API's words", async () => {
    session.start("sess-1", user("user"));
    mockApi({ "/v1/inbox/scan": () => json(502, { detail: "Cannot reach n8n. Start it, then scan again." }) });
    await expect(api.scanInbox(5, "INBOX")).rejects.toThrow(/^Cannot reach n8n/);
  });
});
