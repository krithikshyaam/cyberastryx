import logo from "../../imports/logo.jpeg";
import { Fragment, useState, type FormEvent, type ReactNode } from "react";
import {
  LayoutDashboard, Users, Database, Brain, Activity, ScrollText, Bell, Settings,
  LogOut, Server, AlertTriangle, CheckCircle, BarChart2, Globe, Key, Zap, RefreshCw,
  Download, Search, ChevronLeft, ChevronRight, Menu, Hash, BookOpen, Target, Timer,
  MessageSquareWarning, ExternalLink, UserPlus, Inbox,
} from "lucide-react";
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, AreaChart, Area, Legend, PieChart, Pie, Cell,
} from "recharts";
import { api, isN8nUp, errorMessage, signOut, type FeedbackStats, type ModelInfo, type Stats } from "../../lib/api";
import { download, formatDateTime, pct, timeAgo, toCsv } from "../../lib/history";
import { session, settings, initials, type User } from "../../lib/settings";
import { createStore } from "../../lib/store";
import { VERDICT_STYLE } from "../../lib/verdict";
import {
  AXIS_TICK, DISPLAY_FONT, TOOLTIP_STYLE, EmptyState, LabelBadge, Loader, PageHeader,
  Spinner, StatCard, shortDate, useLoad, type Stat,
} from "../shared/ui";
import { ConnectionSettings } from "../user/UserDashboard";

interface AdminDashboardProps {
  onNavigate: (page: string) => void;
}

type AdminPage =
  | "overview" | "users" | "predictions" | "analytics" | "dataset"
  | "ml-model" | "api" | "logs" | "notifications" | "docs" | "settings";

type Go = (page: AdminPage) => void;

const NAV_ITEMS: { id: AdminPage; label: string; icon: typeof Users }[] = [
  { id: "overview", label: "Dashboard", icon: LayoutDashboard },
  { id: "users", label: "Users", icon: Users },
  { id: "predictions", label: "Predictions", icon: Hash },
  { id: "analytics", label: "Analytics", icon: BarChart2 },
  { id: "dataset", label: "Dataset", icon: Database },
  { id: "ml-model", label: "ML Model", icon: Brain },
  { id: "api", label: "API Monitoring", icon: Activity },
  { id: "logs", label: "System Logs", icon: ScrollText },
  { id: "notifications", label: "Notifications", icon: Bell },
  { id: "docs", label: "Documentation", icon: BookOpen },
  { id: "settings", label: "Settings", icon: Settings },
];

// ─── Shared ───────────────────────────────────────────────────────────────────

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, string> = {
    Active: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
    Suspended: "text-red-400 bg-red-500/10 border-red-500/20",
    Revoked: "text-red-400 bg-red-500/10 border-red-500/20",
  };
  return <span className={`inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-medium ${map[status] ?? "text-neutral-400 border-white/10"}`}>{status}</span>;
}

function Dot({ ok }: { ok: boolean | undefined }) {
  return <span className={`w-2 h-2 rounded-full shrink-0 ${ok === undefined ? "bg-yellow-400" : ok ? "bg-emerald-400" : "bg-red-400"}`} />;
}

function Panel({ title, children, className = "" }: { title: string; children: ReactNode; className?: string }) {
  return (
    <div className={`glass rounded-xl p-5 ${className}`}>
      <h3 className="text-sm font-semibold text-white mb-4">{title}</h3>
      {children}
    </div>
  );
}

function testAccuracy(m: ModelInfo): { value: string; delta: string } {
  if (m.metrics) return { value: pct(m.metrics.accuracy, 2), delta: `F1 ${m.metrics.f1.toFixed(4)} on ${m.metrics.test_samples.toLocaleString()} test emails` };
  return { value: "—", delta: "not recorded for this model file" };
}

// ─── Overview ────────────────────────────────────────────────────────────────

interface OverviewData {
  stats: Stats;
  model: ModelInfo;
  feedback: FeedbackStats;
  keys: number;
  n8n: boolean;
}

async function loadOverview(): Promise<OverviewData> {
  const [stats, model, feedback, keys, n8n] = await Promise.all([
    api.stats(30, 0), api.model(), api.feedbackStats(), api.keys(), isN8nUp(),
  ]);
  return { stats, model, feedback, keys: Object.values(keys).filter((k) => k.active).length, n8n };
}

function OverviewPage({ go }: { go: Go }) {
  const data = useLoad(loadOverview, 30000);
  return (
    <div className="space-y-6">
      <PageHeader title="Admin Dashboard" subtitle={`System overview · ${new Date().toLocaleDateString(undefined, { dateStyle: "long" })}`} />
      <Loader state={data} onOpenSettings={() => go("settings")}>
        {({ stats: s, model: m, feedback: f, keys, n8n }) => {
          const acc = testAccuracy(m);
          const today = s.daily[s.daily.length - 1]?.total ?? 0;
          const cards: Stat[] = [
            { label: "Total Predictions", value: s.total.toLocaleString(), delta: `last ${s.period_days} days`, icon: Hash, color: "rose" },
            { label: "Predictions Today", value: today.toLocaleString(), delta: "since midnight UTC", icon: Activity, color: "emerald" },
            { label: "Flagged as Spam", value: s.spam.toLocaleString(), delta: s.total ? `${pct(s.spam_rate)} of predictions` : "no predictions yet", icon: AlertTriangle, color: "red" },
            { label: "Passed as Safe", value: s.ham.toLocaleString(), delta: s.total ? `${pct(s.ham / s.total)} of predictions` : "no predictions yet", icon: CheckCircle, color: "emerald" },
            { label: "Served Model", value: m.architecture, delta: m.loaded ? `${m.model_type}, loaded` : "not loaded", icon: Brain, color: "orange" },
            { label: "Test Accuracy", value: acc.value, delta: acc.delta, icon: Target, color: "orange" },
            { label: "Avg Response", value: s.avg_response_ms === null ? "—" : `${s.avg_response_ms} ms`, delta: "model inference per email", icon: Timer, color: "rose" },
            { label: "95th Percentile", value: s.p95_response_ms === null ? "—" : `${s.p95_response_ms} ms`, delta: "response time", icon: Zap, color: "rose" },
            { label: "Training Corpus", value: m.dataset.total === null ? "—" : m.dataset.total.toLocaleString(), delta: m.dataset.total ? `${pct((m.dataset.spam ?? 0) / m.dataset.total)} spam` : m.dataset.file, icon: Database, color: "slate" },
            { label: "Corrections", value: f.total.toLocaleString(), delta: f.total ? `${f.pending ?? 0} not yet trained on` : "no feedback submitted yet", icon: MessageSquareWarning, color: "yellow" },
            { label: "Checked Accuracy", value: pct(s.accuracy), delta: s.labelled ? `on ${s.labelled} emails with feedback` : "needs feedback to measure", icon: Target, color: "emerald" },
            { label: "Active API Keys", value: String(keys), delta: keys ? "for n8n, the extension and scripts" : "none — n8n and the extension need one", icon: Key, color: keys ? "slate" : "yellow" },
          ];
          const daily = s.daily.map((d) => ({ day: shortDate(d.date), count: d.total, safe: d.ham, spam: d.spam }));
          return (
            <>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                {cards.map((c) => <StatCard key={c.label} {...c} />)}
              </div>

              <div className="grid lg:grid-cols-2 gap-5">
                <Panel title="Daily Predictions — 30 days">
                  <ResponsiveContainer width="100%" height={200}>
                    <AreaChart data={daily}>
                      <defs>
                        <linearGradient id="gPred" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#f0524f" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#f0524f" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                      <XAxis dataKey="day" tick={AXIS_TICK} axisLine={false} tickLine={false} interval={4} />
                      <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={35} allowDecimals={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Area type="monotone" dataKey="count" name="predictions" stroke="#f0524f" fill="url(#gPred)" strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                </Panel>

                <Panel title="Spam vs Safe — 14 days">
                  <ResponsiveContainer width="100%" height={200}>
                    <BarChart data={daily.slice(-14)}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                      <XAxis dataKey="day" tick={AXIS_TICK} axisLine={false} tickLine={false} interval={1} />
                      <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={35} allowDecimals={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                      <Bar dataKey="safe" stackId="a" fill="#10b981" />
                      <Bar dataKey="spam" stackId="a" fill="#be123c" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </Panel>
              </div>

              <Panel title="System Health">
                <div className="grid sm:grid-cols-3 gap-4">
                  {[
                    { label: "API server", ok: true, note: "answering requests" },
                    { label: "Model", ok: m.loaded, note: m.loaded ? `${m.architecture} in memory` : "failed to load — see the API console" },
                    { label: "n8n", ok: n8n, note: n8n ? "reachable" : "not reachable — inbox scans will fail" },
                  ].map((row) => (
                    <div key={row.label} className="flex items-center gap-3 bg-white/3 rounded-lg p-3">
                      <Dot ok={row.ok} />
                      <div className="min-w-0">
                        <p className="text-sm text-white">{row.label}</p>
                        <p className="text-xs text-neutral-500 truncate">{row.note}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </Panel>
            </>
          );
        }}
      </Loader>
    </div>
  );
}

// ─── Users ───────────────────────────────────────────────────────────────────

const FIELD = "w-full px-3 py-2 bg-white/5 border border-white/10 rounded-lg text-sm text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors";

function UsersPage() {
  const users = useLoad(() => api.users());
  const me = session.use()?.user;
  const [search, setSearch] = useState("");
  const [adding, setAdding] = useState(false);
  const [resetFor, setResetFor] = useState<number | null>(null);
  const [inboxFor, setInboxFor] = useState<number | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);

  async function act(user: User, run: () => Promise<unknown>, done: string) {
    setBusy(user.id);
    setNote(null);
    try {
      const updated = await run();
      // Changing your own role takes effect at once: stepping down from admin
      // moves you to the user dashboard instead of leaving a console the API
      // now refuses.
      if (user.id === me?.id && updated && typeof updated === "object" && "role" in updated) {
        session.setUser(updated as User);
      }
      setNote({ ok: true, text: done });
      users.reload();
    } catch (err) {
      setNote({ ok: false, text: errorMessage(err) });
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="space-y-5">
      <PageHeader
        title="User Management"
        subtitle="Website accounts. n8n and the browser extension use API keys instead (see API Monitoring)."
        action={
          <button onClick={() => setAdding(!adding)} className="flex items-center gap-2 px-4 py-2 rounded-xl gradient-bg text-white text-sm font-semibold hover:opacity-90">
            <UserPlus size={14} /> Add user
          </button>
        }
      />

      {adding && (
        <AddUserForm
          onDone={(created) => {
            setAdding(false);
            setNote({ ok: true, text: `Created ${created.email}. Give them their password; they can change it under Profile.` });
            users.reload();
          }}
          onCancel={() => setAdding(false)}
        />
      )}

      {note && <p role="status" className={`text-sm ${note.ok ? "text-emerald-400" : "text-red-400"}`}>{note.text}</p>}

      <Loader state={users}>
        {(list) => {
          const q = search.toLowerCase();
          const filtered = list.filter((u) => u.name.toLowerCase().includes(q) || u.email.includes(q));
          const activeAdmins = list.filter((u) => u.role === "admin" && u.active).length;
          return (
            <div className="glass rounded-xl overflow-hidden">
              <div className="p-4 border-b border-white/5 flex items-center gap-3">
                <div className="relative flex-1">
                  <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-neutral-500" />
                  <input
                    aria-label="Search users"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search users..."
                    className={FIELD + " pl-9"}
                  />
                </div>
                <span className="text-xs text-neutral-500 whitespace-nowrap">{list.length} account{list.length === 1 ? "" : "s"}</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-white/5">
                      {["Name", "Email", "Role", "Inbox", "Status", "Joined", "Last sign-in", ""].map((h, i) => (
                        <th key={i} className="px-4 py-3 text-left text-xs text-neutral-600 font-medium whitespace-nowrap">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((u) => {
                      const self = u.id === me?.id;
                      // The API refuses to remove the last active admin; don't offer it.
                      const lastAdmin = u.role === "admin" && u.active && activeAdmins === 1;
                      return (
                        <Fragment key={u.id}>
                          <tr className="border-b border-white/3">
                            <td className="px-4 py-3 text-white whitespace-nowrap">
                              {u.name}
                              {self && <span className="ml-2 text-[10px] text-neutral-500">(you)</span>}
                            </td>
                            <td className="px-4 py-3 text-neutral-400 whitespace-nowrap">{u.email}</td>
                            <td className="px-4 py-3">
                              <select
                                aria-label={`Role of ${u.email}`}
                                value={u.role}
                                disabled={busy === u.id || lastAdmin}
                                title={lastAdmin ? "The only active admin can't be demoted" : undefined}
                                onChange={(e) => {
                                  const role = e.target.value as User["role"];
                                  act(u, () => api.updateUser(u.id, { role }), `${u.email} is now ${role === "admin" ? "an admin" : "a user"}.`);
                                }}
                                className="bg-white/5 border border-white/10 rounded px-2 py-1 text-xs text-neutral-300 disabled:opacity-50"
                              >
                                <option value="user">User</option>
                                <option value="admin">Admin</option>
                              </select>
                            </td>
                            <td className="px-4 py-3 whitespace-nowrap">
                              <button onClick={() => setInboxFor(inboxFor === u.id ? null : u.id)} className={`text-xs hover:text-white ${u.webhook_url ? "text-emerald-400" : "text-neutral-500"}`}>
                                {u.webhook_url ? "Connected" : "Connect"}
                              </button>
                            </td>
                            <td className="px-4 py-3"><StatusBadge status={u.active ? "Active" : "Suspended"} /></td>
                            <td className="px-4 py-3 text-neutral-500 whitespace-nowrap">{new Date(u.created_at).toLocaleDateString(undefined, { dateStyle: "medium" })}</td>
                            <td className="px-4 py-3 text-neutral-500 text-xs whitespace-nowrap">{u.last_login ? timeAgo(u.last_login) : "Never"}</td>
                            <td className="px-4 py-3">
                              <div className="flex items-center justify-end gap-3 text-xs whitespace-nowrap">
                                {busy === u.id && <Spinner size={12} />}
                                <button onClick={() => setResetFor(resetFor === u.id ? null : u.id)} className="text-neutral-400 hover:text-white">
                                  Set password
                                </button>
                                {!self && !lastAdmin && (
                                  <button
                                    onClick={() =>
                                      act(u, () => api.updateUser(u.id, { active: !u.active }),
                                        u.active ? `${u.email} is suspended and signed out.` : `${u.email} can sign in again.`)
                                    }
                                    className="text-neutral-400 hover:text-white"
                                  >
                                    {u.active ? "Suspend" : "Reactivate"}
                                  </button>
                                )}
                                {!self && !lastAdmin && (
                                  <button
                                    onClick={() => {
                                      if (window.confirm(`Delete the account ${u.email}? This cannot be undone.`)) {
                                        act(u, () => api.deleteUser(u.id), `Deleted ${u.email}.`);
                                      }
                                    }}
                                    className="text-red-400 hover:text-red-300"
                                  >
                                    Delete
                                  </button>
                                )}
                              </div>
                            </td>
                          </tr>
                          {inboxFor === u.id && (
                            <tr className="border-b border-white/3 bg-white/2">
                              <td colSpan={8} className="px-4 py-3">
                                <InboxForm
                                  user={u}
                                  onCancel={() => setInboxFor(null)}
                                  onSave={(webhook_url) => {
                                    setInboxFor(null);
                                    act(u, () => api.updateUser(u.id, { webhook_url }),
                                      webhook_url ? `${u.email}'s inbox is connected.` : `${u.email}'s inbox is disconnected.`);
                                  }}
                                />
                              </td>
                            </tr>
                          )}
                          {resetFor === u.id && (
                            <tr className="border-b border-white/3 bg-white/2">
                              <td colSpan={8} className="px-4 py-3">
                                <SetPasswordForm
                                  user={u}
                                  self={self}
                                  onCancel={() => setResetFor(null)}
                                  onSave={(password) => {
                                    setResetFor(null);
                                    act(u, () => api.updateUser(u.id, { password }),
                                      self
                                        ? "Password changed. You'll need to sign in again."
                                        : `New password set for ${u.email}; their sessions were signed out.`);
                                  }}
                                />
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          );
        }}
      </Loader>
    </div>
  );
}

function AddUserForm({ onDone, onCancel }: { onDone: (u: User) => void; onCancel: () => void }) {
  const [form, setForm] = useState({ name: "", email: "", password: "", role: "user" as User["role"] });
  const [state, setState] = useState<{ busy: boolean; error: string }>({ busy: false, error: "" });

  async function submit(e: FormEvent) {
    e.preventDefault();
    setState({ busy: true, error: "" });
    try {
      onDone(await api.createUser(form));
    } catch (err) {
      setState({ busy: false, error: errorMessage(err) });
    }
  }

  return (
    <form onSubmit={submit} className="glass rounded-xl p-5 space-y-4">
      <h3 className="text-sm font-semibold text-white">New account</h3>
      <div className="grid sm:grid-cols-2 gap-3">
        <input aria-label="Name" placeholder="Name" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} className={FIELD} />
        <input aria-label="Email" type="email" required placeholder="Email" value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} className={FIELD} />
        <input
          aria-label="Password"
          type="password"
          required
          minLength={8}
          autoComplete="new-password"
          placeholder="Password (at least 8 characters)"
          value={form.password}
          onChange={(e) => setForm({ ...form, password: e.target.value })}
          className={FIELD}
        />
        <select aria-label="Role" value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as User["role"] })} className={FIELD}>
          <option value="user">User</option>
          <option value="admin">Admin</option>
        </select>
      </div>
      {state.error && <p role="alert" className="text-sm text-red-400">{state.error}</p>}
      <div className="flex gap-3">
        <button type="submit" disabled={state.busy} className="flex items-center gap-2 px-4 py-2 rounded-xl gradient-bg text-white text-sm font-semibold hover:opacity-90 disabled:opacity-40">
          {state.busy && <Spinner size={14} />} Create account
        </button>
        <button type="button" onClick={onCancel} className="px-4 py-2 rounded-xl border border-white/10 text-sm text-neutral-300 hover:bg-white/5">
          Cancel
        </button>
      </div>
    </form>
  );
}

function InboxForm({ user, onSave, onCancel }: { user: User; onSave: (url: string) => void; onCancel: () => void }) {
  const [url, setUrl] = useState(user.webhook_url ?? "");
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        onSave(url.trim());
      }}
      className="flex flex-wrap items-center gap-3"
    >
      <input
        aria-label={`Inbox webhook for ${user.email}`}
        type="url"
        spellCheck={false}
        placeholder="http://localhost:5678/webhook/cyberastryx-scan-name"
        value={url}
        onChange={(e) => setUrl(e.target.value)}
        className={FIELD + " max-w-md font-mono"}
      />
      <button type="submit" className="px-3 py-1.5 rounded-lg gradient-bg text-white text-xs font-semibold">Save</button>
      <button type="button" onClick={onCancel} className="text-xs text-neutral-400 hover:text-white">Cancel</button>
      <span className="text-xs text-neutral-500">The webhook of this person's copy of the n8n workflow. Leave empty to disconnect.</span>
    </form>
  );
}

function SetPasswordForm({ user, self, onSave, onCancel }: { user: User; self: boolean; onSave: (password: string) => void; onCancel: () => void }) {
  const [password, setPassword] = useState("");
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        onSave(password);
      }}
      className="flex flex-wrap items-center gap-3"
    >
      <input
        aria-label={`New password for ${user.email}`}
        type="password"
        required
        minLength={8}
        autoComplete="new-password"
        placeholder={`New password for ${user.email}`}
        value={password}
        onChange={(e) => setPassword(e.target.value)}
        className={FIELD + " max-w-xs"}
      />
      <button type="submit" className="px-3 py-1.5 rounded-lg gradient-bg text-white text-xs font-semibold">Save</button>
      <button type="button" onClick={onCancel} className="text-xs text-neutral-400 hover:text-white">Cancel</button>
      <span className="text-xs text-neutral-500">{self ? "This signs you out everywhere." : "This signs them out everywhere."}</span>
    </form>
  );
}

// ─── Predictions ─────────────────────────────────────────────────────────────

function PredictionsPage({ go }: { go: Go }) {
  const data = useLoad(() => api.stats(365, 500), 30000);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [page, setPage] = useState(1);
  const PER_PAGE = 15;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Prediction Logs"
        subtitle="The latest 500 predictions made by the API, from every client. Email text is never logged."
        action={
          data.data && data.data.recent.length > 0 ? (
            <button
              onClick={() => download(`cyberastryx-predictions-${new Date().toISOString().slice(0, 10)}.csv`, toCsv(data.data!.recent as unknown as Record<string, unknown>[], ["ts", "email_id", "label", "spam_prob", "confidence", "response_ms", "text_len", "model_type", "correct_label"]), "text/csv")}
              className="flex items-center gap-2 px-4 py-2 rounded-xl border border-white/10 text-sm text-neutral-300 hover:bg-white/5 whitespace-nowrap"
            >
              <Download size={14} /> Export CSV
            </button>
          ) : undefined
        }
      />

      <Loader state={data} onOpenSettings={() => go("settings")}>
        {(s) => {
          const needle = search.toLowerCase();
          const rows = s.recent.filter(
            (r) => (filter === "all" || r.label.toLowerCase() === filter) && (r.email_id.toLowerCase().includes(needle) || r.model_type.toLowerCase().includes(needle)),
          );
          const totalPages = Math.max(1, Math.ceil(rows.length / PER_PAGE));
          const current = Math.min(page, totalPages);
          const paged = rows.slice((current - 1) * PER_PAGE, current * PER_PAGE);
          return (
            <div className="glass rounded-xl overflow-hidden">
              <div className="p-4 flex flex-col sm:flex-row gap-3 border-b border-white/5">
                <div className="relative flex-1">
                  <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-neutral-500" />
                  <input
                    aria-label="Search predictions"
                    value={search}
                    onChange={(e) => { setSearch(e.target.value); setPage(1); }}
                    placeholder="Search by email ID or model..."
                    className="w-full pl-9 pr-4 py-2 bg-white/5 border border-white/10 rounded-lg text-sm text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500"
                  />
                </div>
                <div className="flex gap-2">
                  {["all", "spam", "ham"].map((f) => (
                    <button key={f} onClick={() => { setFilter(f); setPage(1); }} className={`px-3 py-2 rounded-lg text-xs font-medium capitalize transition-all ${filter === f ? "gradient-bg text-white" : "border border-white/10 text-neutral-400 hover:text-white"}`}>
                      {f === "ham" ? "safe" : f}
                    </button>
                  ))}
                </div>
              </div>

              {paged.length === 0 ? (
                <EmptyState icon={Hash} title={s.recent.length ? "Nothing matches." : "The API has not logged any predictions yet."} />
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-white/5">
                        {["Time", "Email ID", "Label", "Spam prob.", "Confidence", "Response", "Length", "Feedback"].map((h) => (
                          <th key={h} className="px-4 py-3 text-left text-xs text-neutral-600 font-medium whitespace-nowrap">{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {paged.map((r, i) => (
                        <tr key={r.ts + i} className="border-b border-white/3 hover:bg-white/2">
                          <td className="px-4 py-3 text-xs text-neutral-500 whitespace-nowrap">{formatDateTime(r.ts)}</td>
                          <td className="px-4 py-3 font-mono text-xs text-neutral-400 max-w-[160px] truncate">{r.email_id || "—"}</td>
                          <td className="px-4 py-3"><LabelBadge label={r.label} /></td>
                          <td className="px-4 py-3 font-mono text-xs text-neutral-300">{pct(r.spam_prob, 2)}</td>
                          <td className="px-4 py-3 font-mono text-xs text-neutral-300">{pct(r.confidence)}</td>
                          <td className="px-4 py-3 font-mono text-xs text-neutral-500 whitespace-nowrap">{r.response_ms} ms</td>
                          <td className="px-4 py-3 font-mono text-xs text-neutral-500 whitespace-nowrap">{r.text_len.toLocaleString()} ch</td>
                          <td className="px-4 py-3 text-xs whitespace-nowrap">
                            {r.correct_label === null ? <span className="text-neutral-600">—</span>
                              : r.correct_label === r.label ? <span className="text-emerald-400">confirmed</span>
                              : <span className="text-yellow-400">corrected to {r.correct_label === "SPAM" ? "spam" : "safe"}</span>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="p-4 flex items-center justify-between border-t border-white/5">
                <p className="text-xs text-neutral-600">{rows.length} of {s.recent.length} shown</p>
                <div className="flex items-center gap-2">
                  <button aria-label="Previous page" disabled={current === 1} onClick={() => setPage(current - 1)} className="p-1.5 rounded border border-white/10 text-neutral-400 disabled:opacity-30"><ChevronLeft size={14} /></button>
                  <span className="text-xs text-neutral-400 px-2">{current} / {totalPages}</span>
                  <button aria-label="Next page" disabled={current >= totalPages} onClick={() => setPage(current + 1)} className="p-1.5 rounded border border-white/10 text-neutral-400 disabled:opacity-30"><ChevronRight size={14} /></button>
                </div>
              </div>
            </div>
          );
        }}
      </Loader>
    </div>
  );
}

// ─── Analytics ───────────────────────────────────────────────────────────────

function AnalyticsPage({ go }: { go: Go }) {
  const data = useLoad(() => Promise.all([api.stats(30, 0), api.feedbackHistory()]), 60000);
  return (
    <div className="space-y-6">
      <PageHeader title="Analytics" subtitle="Platform-wide figures from the prediction log, last 30 days" />
      <Loader state={data} onOpenSettings={() => go("settings")}>
        {([s, runs]) => {
          const trend = s.daily.map((d) => ({ day: shortDate(d.date), rate: d.total ? Math.round((d.spam / d.total) * 1000) / 10 : null }));
          const split = [
            { name: "Flagged as spam", value: s.spam, color: VERDICT_STYLE.Spam.fill },
            { name: "Passed as safe", value: s.ham, color: VERDICT_STYLE.Safe.fill },
          ];
          const retrains = runs
            .filter((r) => r.status === "success" && r.metrics)
            .map((r) => ({ run: shortDate(r.timestamp.slice(0, 10)), accuracy: r.metrics!.accuracy * 100, precision: r.metrics!.precision * 100, recall: r.metrics!.recall * 100 }));
          return (
            <div className="grid lg:grid-cols-2 gap-5">
              <Panel title="Spam Rate Trend">
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={trend}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                    <XAxis dataKey="day" tick={AXIS_TICK} axisLine={false} tickLine={false} interval={4} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={40} unit="%" domain={[0, 100]} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Line type="monotone" dataKey="rate" name="spam rate" stroke="#ef4444" strokeWidth={2} dot={{ fill: "#ef4444", r: 2 }} connectNulls />
                  </LineChart>
                </ResponsiveContainer>
              </Panel>

              <Panel title="Label Split">
                {s.total === 0 ? (
                  <EmptyState icon={Hash} title="No predictions yet" />
                ) : (
                  <div className="flex items-center gap-4">
                    <ResponsiveContainer width="50%" height={180}>
                      <PieChart>
                        <Pie data={split} cx="50%" cy="50%" innerRadius={40} outerRadius={75} paddingAngle={3} dataKey="value">
                          {split.map((entry) => <Cell key={entry.name} fill={entry.color} />)}
                        </Pie>
                        <Tooltip contentStyle={TOOLTIP_STYLE} />
                      </PieChart>
                    </ResponsiveContainer>
                    <div className="space-y-2 flex-1">
                      {split.map((c) => (
                        <div key={c.name} className="flex items-center gap-2">
                          <div className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: c.color }} />
                          <span className="text-xs text-neutral-400 flex-1">{c.name}</span>
                          <span className="text-xs font-mono text-neutral-300">{pct(c.value / s.total)}</span>
                        </div>
                      ))}
                      <p className="text-xs text-neutral-600 pt-2 leading-relaxed">
                        The model has two classes. It does not sort spam into categories such as phishing or promotions.
                      </p>
                    </div>
                  </div>
                )}
              </Panel>

              <Panel title="Confidence Distribution">
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={s.confidence_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                    <XAxis dataKey="range" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={40} allowDecimals={false} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                    <Bar dataKey="count" name="predictions" fill="#be123c" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </Panel>

              <Panel title="Performance After Each Retrain">
                {retrains.length === 0 ? (
                  <EmptyState icon={Brain} title="No retrains recorded yet" hint="Each feedback retrain adds a point here with its test-split metrics." />
                ) : (
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart data={retrains}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                      <XAxis dataKey="run" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                      <YAxis domain={["auto", 100]} tick={AXIS_TICK} axisLine={false} tickLine={false} width={40} unit="%" />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Legend iconSize={8} wrapperStyle={{ fontSize: "11px", color: "#94a3b8" }} />
                      <Line type="monotone" dataKey="accuracy" stroke="#f0524f" strokeWidth={2} dot={{ r: 4 }} />
                      <Line type="monotone" dataKey="precision" stroke="#be123c" strokeWidth={2} dot={{ r: 4 }} />
                      <Line type="monotone" dataKey="recall" stroke="#fb923c" strokeWidth={2} dot={{ r: 4 }} />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </Panel>
            </div>
          );
        }}
      </Loader>
    </div>
  );
}

// ─── Dataset ─────────────────────────────────────────────────────────────────

function DatasetPage({ go }: { go: Go }) {
  const data = useLoad(() => api.model());
  return (
    <div className="space-y-6">
      <PageHeader title="Dataset" subtitle="The corpus the served model is trained on" />
      <Loader state={data} onOpenSettings={() => go("settings")}>
        {(m) => {
          const d = m.dataset;
          const known = d.total !== null && d.total > 0;
          const spamShare = known ? (d.spam ?? 0) / d.total! : 0;
          return (
            <>
              <div className="grid sm:grid-cols-3 gap-4">
                {[
                  { label: "Total Emails", value: d.total },
                  { label: "Spam Samples", value: d.spam },
                  { label: "Safe Samples", value: d.ham },
                ].map((c) => (
                  <div key={c.label} className="glass rounded-xl p-5">
                    <p className="text-xs text-neutral-500 mb-2">{c.label}</p>
                    <p style={DISPLAY_FONT} className="text-2xl font-700 gradient-text">{c.value === null ? "—" : c.value.toLocaleString()}</p>
                  </div>
                ))}
              </div>

              <Panel title="Class Balance">
                {known ? (
                  <>
                    <div className="h-3 rounded-full overflow-hidden flex bg-white/5">
                      <div className="h-full bg-red-500" style={{ width: `${spamShare * 100}%` }} />
                      <div className="h-full bg-emerald-500 flex-1" />
                    </div>
                    <div className="flex justify-between text-xs mt-2">
                      <span className="text-red-400">Spam {pct(spamShare)}</span>
                      <span className="text-emerald-400">Safe {pct(1 - spamShare)}</span>
                    </div>
                    <p className="text-xs text-neutral-500 mt-3 leading-relaxed">
                      The classes are uneven, so training weights each class to compensate.
                    </p>
                  </>
                ) : (
                  <p className="text-sm text-neutral-500">
                    The API could not read the corpus to count it. Reading the parquet file needs the <code className="text-red-400">pyarrow</code> package.
                  </p>
                )}
              </Panel>

              <div className="glass rounded-xl overflow-hidden">
                <div className="p-4 border-b border-white/5">
                  <h3 className="text-sm font-semibold text-white">Source</h3>
                </div>
                <div className="p-4 space-y-2 text-sm">
                  {[
                    { label: "File", value: "spam_detection/data/" + d.file },
                    { label: "Used by", value: `${m.architecture} (${m.model_type})` },
                    { label: "Text read per email", value: `first ${m.max_sequence_length} tokens` },
                  ].map((r) => (
                    <div key={r.label} className="flex justify-between gap-4">
                      <span className="text-neutral-500">{r.label}</span>
                      <span className="text-neutral-300 font-mono text-xs text-right break-all">{r.value}</span>
                    </div>
                  ))}
                </div>
                <p className="px-4 pb-4 text-xs text-neutral-600 leading-relaxed">
                  To train on a different corpus, point <code>DATA_PATH</code> in <code>spam_detection/src/config.py</code> at
                  it and retrain. Corrections submitted through feedback are added on top of this corpus at retrain time.
                </p>
              </div>
            </>
          );
        }}
      </Loader>
    </div>
  );
}

// ─── ML model ────────────────────────────────────────────────────────────────

function RetrainControl({ feedback, onStarted }: { feedback: FeedbackStats; onStarted: () => void }) {
  const [state, setState] = useState<{ busy: boolean; note?: { ok: boolean; text: string }; offerForce?: boolean }>({ busy: false });

  async function retrain(force: boolean) {
    if (!window.confirm(
      "Retrain the model now?\n\nThis trains on the full corpus plus every correction and takes several minutes. " +
      "The new model replaces the served one only if it does no worse on real mail.",
    )) return;
    setState({ busy: true });
    try {
      const res = await api.retrain(force);
      if (res.status === "started") {
        setState({ busy: false, note: { ok: true, text: "Retraining started in the background. The result appears under Retrain history." } });
        onStarted();
      } else if (res.status === "already_running") {
        setState({ busy: false, note: { ok: true, text: "A retrain is already running." } });
      } else {
        setState({ busy: false, note: { ok: false, text: "Not started: " + (res.reason ?? res.status) }, offerForce: !force });
      }
    } catch (err) {
      setState({ busy: false, note: { ok: false, text: errorMessage(err) } });
    }
  }

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-3 gap-3">
        {[
          { label: "Corrections", value: feedback.total },
          { label: "Not yet trained on", value: feedback.pending ?? 0 },
          { label: "Model was wrong", value: feedback.wrong_only ?? 0 },
        ].map((c) => (
          <div key={c.label} className="bg-white/3 rounded-lg p-3">
            <p className="text-xs text-neutral-500 mb-0.5">{c.label}</p>
            <p style={DISPLAY_FONT} className="text-lg font-700 text-white">{c.value}</p>
          </div>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <button disabled={state.busy} onClick={() => retrain(false)} className="flex items-center gap-2 px-4 py-2.5 rounded-xl gradient-bg text-white text-sm font-semibold disabled:opacity-40">
          {state.busy ? <Spinner size={14} /> : <RefreshCw size={14} />} Retrain
        </button>
        {state.offerForce && (
          <button disabled={state.busy} onClick={() => retrain(true)} className="px-4 py-2.5 rounded-xl border border-white/10 text-sm text-neutral-300 hover:bg-white/5">
            Retrain anyway
          </button>
        )}
      </div>
      {state.note && <p role="status" className={`text-xs ${state.note.ok ? "text-emerald-400" : "text-yellow-400"}`}>{state.note.text}</p>}
      <p className="text-xs text-neutral-600 leading-relaxed">
        A higher test score does not guarantee a better model on your own inbox. After a retrain, compare on labelled
        real mail with <code>evaluate_classifier_api.py</code> before relying on it.
      </p>
    </div>
  );
}

function MLModelPage({ go }: { go: Go }) {
  const data = useLoad(() => Promise.all([api.model(), api.feedbackStats(), api.feedbackHistory()]), 15000);
  return (
    <div className="space-y-6">
      <PageHeader title="Machine Learning Model" subtitle="The classifier the API is serving, and the feedback loop that retrains it" />
      <Loader state={data} onOpenSettings={() => go("settings")}>
        {([m, feedback, runs]) => (
          <>
            <div className="grid lg:grid-cols-2 gap-6">
              <div className="glass rounded-xl p-6 border border-red-500/20">
                <div className="flex items-center justify-between mb-5">
                  <div>
                    <p className="text-xs text-neutral-500 mb-1">Current model</p>
                    <h2 style={DISPLAY_FONT} className="text-xl font-700 text-white">{m.architecture}</h2>
                    <p className="text-sm text-neutral-500 mt-0.5">served as “{m.model_type}”</p>
                  </div>
                  <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${m.loaded ? "bg-emerald-500/10 border-emerald-500/20" : "bg-red-500/10 border-red-500/20"}`}>
                    <span className={`w-2 h-2 rounded-full ${m.loaded ? "bg-emerald-400 animate-pulse" : "bg-red-400"}`} />
                    <span className={`text-xs font-medium ${m.loaded ? "text-emerald-400" : "text-red-400"}`}>{m.loaded ? "Active" : "Not loaded"}</span>
                  </div>
                </div>

                {m.metrics ? (
                  <>
                    <div className="grid grid-cols-2 gap-3 mb-2">
                      {[
                        { label: "Accuracy", value: pct(m.metrics.accuracy, 2) },
                        { label: "Precision", value: pct(m.metrics.precision, 2) },
                        { label: "Recall", value: pct(m.metrics.recall, 2) },
                        { label: "F1 Score", value: pct(m.metrics.f1, 2) },
                      ].map((x) => (
                        <div key={x.label} className="bg-white/3 rounded-lg p-3">
                          <p className="text-xs text-neutral-500 mb-0.5">{x.label}</p>
                          <p style={DISPLAY_FONT} className="text-lg font-700 gradient-text">{x.value}</p>
                        </div>
                      ))}
                    </div>
                    <p className="text-xs text-neutral-600 mb-5 leading-relaxed">
                      Measured on {m.metrics.test_samples.toLocaleString()} held-out emails from the training corpus
                      (ROC AUC {m.metrics.auc.toFixed(4)}). Real inbox mail looks different from that corpus, and there
                      the model's raw label flags much more legitimate mail.
                    </p>
                  </>
                ) : (
                  <div className="mb-5 p-3 rounded-lg bg-yellow-500/10 border border-yellow-500/20">
                    <p className="text-xs text-yellow-400 font-medium">No test metrics for this model file</p>
                    <p className="text-xs text-neutral-400 mt-0.5 leading-relaxed">
                      Metrics are recorded when a model is trained and only shown for the exact file they were
                      measured on. This file has none; training it again will record them.
                    </p>
                  </div>
                )}

                <div className="space-y-2 text-sm border-t border-white/5 pt-4">
                  {[
                    { label: "Model file last changed", value: m.file_modified_at ? `${formatDateTime(m.file_modified_at)} (${timeAgo(m.file_modified_at)})` : "no model file" },
                    { label: "Training corpus", value: m.dataset.total === null ? m.dataset.file : `${m.dataset.total.toLocaleString()} emails` },
                    { label: "Model file", value: m.fingerprint ?? "—" },
                  ].map((r) => (
                    <div key={r.label} className="flex justify-between gap-4">
                      <span className="text-neutral-500">{r.label}</span>
                      <span className="text-neutral-300 text-right">{r.value}</span>
                    </div>
                  ))}
                </div>
              </div>

              <Panel title="Feedback Loop">
                <RetrainControl feedback={feedback} onStarted={data.reload} />
              </Panel>
            </div>

            <div className="glass rounded-xl overflow-hidden">
              <div className="p-4 border-b border-white/5">
                <h3 className="text-sm font-semibold text-white">Retrain history</h3>
              </div>
              {runs.length === 0 ? (
                <EmptyState icon={RefreshCw} title="No retrains yet" hint="Corrections submitted from Analyze Email or n8n accumulate until a retrain is started." />
              ) : (
                <div className="divide-y divide-white/3">
                  {[...runs].reverse().map((r, i) => (
                    <div key={r.timestamp + i} className="flex items-center gap-4 p-4">
                      <span className={`text-xs font-medium px-2 py-0.5 rounded border ${r.status === "success" ? "text-emerald-400 bg-emerald-500/10 border-emerald-500/20" : r.status === "rejected" ? "text-yellow-400 bg-yellow-500/10 border-yellow-500/20" : "text-red-400 bg-red-500/10 border-red-500/20"}`}>{r.status}</span>
                      <div className="flex-1 min-w-0">
                        <p className="text-sm text-neutral-300">
                          {r.status === "success" && r.metrics
                            ? `Accuracy ${pct(r.metrics.accuracy, 2)} · F1 ${r.metrics.f1.toFixed(4)} · ${r.samples_used} new corrections`
                            : r.error ?? r.reason ?? "No details recorded"}
                        </p>
                        <p className="text-xs text-neutral-600">
                          {formatDateTime(r.timestamp)} · {r.model_type}{r.elapsed_sec ? ` · ${Math.round(r.elapsed_sec)}s` : ""}{r.dataset_size ? ` · ${r.dataset_size.toLocaleString()} emails` : ""}
                        </p>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </Loader>
    </div>
  );
}

// ─── API monitoring ──────────────────────────────────────────────────────────

function APIPage({ go }: { go: Go }) {
  const data = useLoad(() => Promise.all([api.stats(30, 12), api.keys(), api.health()]), 10000);
  return (
    <div className="space-y-6">
      <PageHeader title="API Monitoring" subtitle="Request metrics and access keys. Refreshes every 10 seconds." />
      <Loader state={data} onOpenSettings={() => go("settings")}>
        {([s, keys, health]) => {
          const today = s.daily[s.daily.length - 1]?.total ?? 0;
          const metrics = [
            { label: "Status", value: health.status === "ok" ? "Online" : "Model not loaded", good: health.status === "ok" },
            { label: "Requests today", value: today.toLocaleString(), good: true },
            { label: "Avg response", value: s.avg_response_ms === null ? "—" : `${s.avg_response_ms} ms`, good: true },
            { label: "95th percentile", value: s.p95_response_ms === null ? "—" : `${s.p95_response_ms} ms`, good: true },
          ];
          const keyRows = Object.entries(keys);
          return (
            <>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                {metrics.map((x) => (
                  <div key={x.label} className="glass rounded-xl p-4">
                    <p className="text-xs text-neutral-500 mb-1">{x.label}</p>
                    <p style={DISPLAY_FONT} className={`text-2xl font-700 ${x.good ? "text-emerald-400" : "text-red-400"}`}>{x.value}</p>
                  </div>
                ))}
              </div>

              <Panel title="Classifications per Day">
                <ResponsiveContainer width="100%" height={180}>
                  <AreaChart data={s.daily.map((d) => ({ day: shortDate(d.date), count: d.total }))}>
                    <defs>
                      <linearGradient id="gApi" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#fb923c" stopOpacity={0.3} />
                        <stop offset="95%" stopColor="#fb923c" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                    <XAxis dataKey="day" tick={AXIS_TICK} axisLine={false} tickLine={false} interval={4} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={35} allowDecimals={false} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Area type="monotone" dataKey="count" name="classifications" stroke="#fb923c" fill="url(#gApi)" strokeWidth={2} />
                  </AreaChart>
                </ResponsiveContainer>
              </Panel>

              <div className="glass rounded-xl overflow-hidden">
                <div className="p-4 flex items-center justify-between border-b border-white/5">
                  <h3 className="text-sm font-semibold text-white">API Keys</h3>
                  <span className="text-xs text-neutral-600">managed with generate_key.py</span>
                </div>
                {keyRows.length === 0 ? (
                  <div className="p-4">
                    <p className="text-sm text-yellow-400">No API keys exist yet. The site uses your sign-in, but n8n and the browser extension need a key.</p>
                    <p className="text-xs text-neutral-500 mt-1">Create one with <code>python generate_key.py --name n8n</code>.</p>
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead>
                        <tr className="border-b border-white/5">
                          {["Key", "Name", "Created", "Requests", "Status"].map((h) => (
                            <th key={h} className="px-4 py-3 text-left text-xs text-neutral-600 font-medium">{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {keyRows.map(([masked, k]) => (
                          <tr key={masked} className="border-b border-white/3">
                            <td className="px-4 py-3 font-mono text-xs text-neutral-500">{masked}</td>
                            <td className="px-4 py-3 text-neutral-300">{k.name}</td>
                            <td className="px-4 py-3 text-xs text-neutral-500 whitespace-nowrap">{k.created ? formatDateTime(k.created) : "—"}</td>
                            <td className="px-4 py-3 font-mono text-xs text-neutral-300">{k.requests.toLocaleString()}</td>
                            <td className="px-4 py-3"><StatusBadge status={k.active ? "Active" : "Revoked"} /></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="glass rounded-xl overflow-hidden">
                <div className="p-4 flex items-center justify-between border-b border-white/5">
                  <h3 className="text-sm font-semibold text-white">Latest Classifications</h3>
                  <span className="flex items-center gap-1.5 text-xs text-emerald-400">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    Live
                  </span>
                </div>
                {s.recent.length === 0 ? (
                  <EmptyState icon={Activity} title="Nothing classified yet" />
                ) : (
                  <div className="font-mono text-xs">
                    {s.recent.map((l, i) => (
                      <div key={l.ts + i} className="flex items-center gap-4 px-4 py-2.5 border-b border-white/3 hover:bg-white/2">
                        <span className="text-neutral-600 whitespace-nowrap w-16">{timeAgo(l.ts)}</span>
                        <span className={`w-10 ${l.label === "SPAM" ? "text-red-400" : "text-emerald-400"}`}>{l.label === "SPAM" ? "SPAM" : "SAFE"}</span>
                        <span className="text-neutral-300 flex-1 truncate">{l.email_id || "(no email id)"}</span>
                        <span className="text-neutral-500 whitespace-nowrap">{pct(l.spam_prob)}</span>
                        <span className="text-neutral-600 whitespace-nowrap w-16 text-right">{l.response_ms} ms</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          );
        }}
      </Loader>
    </div>
  );
}

// ─── Logs and notifications ──────────────────────────────────────────────────

function LogsPage() {
  const [filter, setFilter] = useState("all");
  const logs = useLoad(() => api.logs(filter === "all" ? undefined : filter.toUpperCase()), 15000, filter);
  const levelColors: Record<string, string> = { INFO: "text-neutral-400", WARN: "text-yellow-400", ERROR: "text-red-400" };
  return (
    <div className="space-y-5">
      <PageHeader title="System Logs" subtitle="Sign-ins, account changes, scan failures, retrains and server errors. No email text." />
      <div className="flex gap-2">
        {["all", "info", "warn", "error"].map((f) => (
          <button key={f} onClick={() => setFilter(f)} className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize transition-all ${filter === f ? "gradient-bg text-white" : "border border-white/10 text-neutral-400 hover:text-white"}`}>
            {f}
          </button>
        ))}
      </div>
      <Loader state={logs}>
        {(rows) =>
          rows.length === 0 ? (
            <EmptyState icon={ScrollText} title="Nothing logged yet." />
          ) : (
            <div className="glass rounded-xl overflow-hidden font-mono text-xs">
              {rows.map((l, i) => (
                <div key={i} className="flex items-start gap-4 px-4 py-3 border-b border-white/3">
                  <span className="text-neutral-600 whitespace-nowrap">{formatDateTime(l.ts)}</span>
                  <span className={`w-10 shrink-0 font-700 ${levelColors[l.level]}`}>{l.level}</span>
                  <span className="text-rose-400 whitespace-nowrap">[{l.source}]</span>
                  <span className="text-neutral-300 break-all">{l.message}</span>
                </div>
              ))}
            </div>
          )
        }
      </Loader>
    </div>
  );
}

const notificationsSeen = createStore<string>("cyberastryx.adminNotificationsSeen", "");

function AdminNotificationsPage() {
  const items = useLoad(() => api.notifications(), 15000);
  const seen = notificationsSeen.use();
  const dotColors: Record<string, string> = { success: "bg-emerald-400", danger: "bg-red-400", warning: "bg-yellow-400", info: "bg-neutral-400" };
  const newest = items.data?.[0]?.ts ?? "";
  return (
    <div className="space-y-5">
      <PageHeader
        title="Notifications"
        subtitle="Problems, finished retrains, and when a retrain falls due."
        action={
          newest > seen ? (
            <button onClick={() => notificationsSeen.set(newest)} className="px-4 py-2 rounded-xl border border-white/10 text-sm text-neutral-300 hover:bg-white/5">
              Mark all read
            </button>
          ) : undefined
        }
      />
      <Loader state={items}>
        {(rows) =>
          rows.length === 0 ? (
            <EmptyState icon={Bell} title="Nothing needs your attention." />
          ) : (
            <div className="space-y-2">
              {rows.map((n, i) => {
                const read = n.ts <= seen;
                return (
                  <div key={i} className={`glass rounded-xl p-4 flex gap-4 ${!read ? "border-l-2 border-l-red-500" : ""}`}>
                    <div className={`w-2.5 h-2.5 rounded-full mt-1 shrink-0 ${dotColors[n.type]}`} />
                    <div className="flex-1 min-w-0">
                      <p className={`text-sm font-medium ${read ? "text-neutral-400" : "text-white"}`}>{n.title}</p>
                      <p className="text-xs text-neutral-500 mt-0.5 break-words">{n.body}</p>
                    </div>
                    <span className="text-xs text-neutral-600 whitespace-nowrap">{timeAgo(n.ts)}</span>
                  </div>
                );
              })}
            </div>
          )
        }
      </Loader>
    </div>
  );
}

// ─── Settings and docs ───────────────────────────────────────────────────────

function AdminSettingsPage() {
  return (
    <div className="space-y-6">
      <h1 style={DISPLAY_FONT} className="text-2xl font-700 text-white">Admin Settings</h1>
      <ConnectionSettings />
      <div className="glass rounded-xl p-5">
        <h3 className="text-sm font-semibold text-neutral-400 mb-3">Managed on the server</h3>
        <ul className="space-y-2 text-sm text-neutral-400">
          {[
            ["Website accounts", "Users page, or python manage_users.py add | list | passwd | role | disable"],
            ["Self sign-up", "python api_server.py --open-signup   (off by default)"],
            ["API keys", "python generate_key.py --name <label>   ·   --list   ·   --revoke <key>"],
            ["Model served", "python api_server.py --model baseline | transformer"],
            ["Training corpus and hyperparameters", "spam_detection/src/config.py"],
            ["Spam thresholds used by Gmail automation", "the “If” node in the n8n workflow"],
          ].map(([what, where]) => (
            <li key={what} className="flex flex-col sm:flex-row sm:justify-between gap-1 border-b border-white/5 pb-2">
              <span className="text-white">{what}</span>
              <code className="text-xs text-neutral-500">{where}</code>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

const ENDPOINTS: { method: string; path: string; desc: string }[] = [
  { method: "GET", path: "/health", desc: "Is the server up and the model loaded" },
  { method: "POST", path: "/v1/classify", desc: "Classify one email. Optional threshold, email_id, explain" },
  { method: "POST", path: "/v1/classify-batch", desc: "Classify up to 256 texts in one call" },
  { method: "POST", path: "/v1/check-link", desc: "Phishing signals for a URL" },
  { method: "POST", path: "/v1/check-image", desc: "Spam signals and OCR for an image URL" },
  { method: "GET", path: "/v1/stats", desc: "Prediction-log summary behind these dashboards" },
  { method: "GET", path: "/v1/model", desc: "Served model, corpus and test metrics" },
  { method: "GET", path: "/v1/keys", desc: "API keys, masked, with request counts (admin)" },
  { method: "POST", path: "/auth/login · /auth/logout", desc: "Website sign-in; returns a session token" },
  { method: "GET", path: "/auth/me · /auth/config", desc: "The signed-in account; whether sign-up is open" },
  { method: "POST", path: "/auth/register · /auth/password", desc: "Self sign-up (if open); change your password" },
  { method: "GET", path: "/admin/users", desc: "Website accounts; POST, PATCH, DELETE to manage (admin)" },
  { method: "GET", path: "/v1/inbox/scan · /v1/inbox/status", desc: "Scan the signed-in account's inbox through n8n" },
  { method: "POST", path: "/feedback", desc: "Submit a correction for retraining" },
  { method: "POST", path: "/feedback/retrain", desc: "Start a retrain in the background (admin)" },
  { method: "GET", path: "/feedback/stats · /feedback/history", desc: "Corrections received and past retrains" },
  { method: "POST", path: "/v1/chat/completions", desc: "OpenAI-compatible wrapper around classify" },
];

function DocsPage() {
  const { apiUrl } = settings.use();
  const guides = [
    { title: "Run everything", file: "README.md", desc: "The API, n8n and this site" },
    { title: "n8n setup", file: "spam_detection/N8N_INTEGRATION.md", desc: "Import, credentials, publish, troubleshooting" },
    { title: "Production guide", file: "spam_detection/PRODUCTION_GUIDE.md", desc: "Feedback loop, monitoring, other models" },
    { title: "Browser extension", file: "extension/GUIDE.md", desc: "Badges on Gmail rows" },
  ];
  return (
    <div className="space-y-6">
      <PageHeader
        title="Documentation"
        action={
          <a href={apiUrl + "/docs"} target="_blank" rel="noreferrer" className="flex items-center gap-2 px-4 py-2 rounded-xl gradient-bg text-white text-sm font-semibold whitespace-nowrap">
            <ExternalLink size={14} /> Interactive API docs
          </a>
        }
      />

      <div className="glass rounded-xl overflow-hidden">
        <div className="p-4 border-b border-white/5 flex items-center gap-2">
          <Globe size={14} className="text-neutral-500" />
          <h3 className="text-sm font-semibold text-white">API endpoints</h3>
          <span className="text-xs text-neutral-600 ml-auto font-mono">{apiUrl}</span>
        </div>
        <div className="font-mono text-xs">
          {ENDPOINTS.map((e) => (
            <div key={e.path} className="flex items-center gap-4 px-4 py-2.5 border-b border-white/3">
              <span className={`w-10 font-700 ${e.method === "POST" ? "text-red-400" : "text-emerald-400"}`}>{e.method}</span>
              <span className="text-neutral-300 w-72 shrink-0 truncate">{e.path}</span>
              <span className="text-neutral-500 font-sans truncate">{e.desc}</span>
            </div>
          ))}
        </div>
        <p className="p-4 text-xs text-neutral-600">
          Every endpoint except /health needs <code>Authorization: Bearer &lt;key&gt;</code> once a key exists.
        </p>
      </div>

      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {guides.map((g) => (
          <div key={g.file} className="glass rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-1">{g.title}</h3>
            <p className="text-xs text-neutral-500 mb-3">{g.desc}</p>
            <code className="text-xs text-red-400 break-all">{g.file}</code>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── Admin Dashboard Shell ────────────────────────────────────────────────────

export default function AdminDashboard({ onNavigate }: AdminDashboardProps) {
  const [page, setPage] = useState<AdminPage>("overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const who = session.use();
  const cfg = settings.use();
  const health = useLoad(() => api.health(), 15000, cfg.apiUrl);
  const name = who?.user.name ?? "Admin";

  async function handleSignOut() {
    await signOut();
    onNavigate("landing");
  }

  const PAGE_COMPONENTS: Record<AdminPage, ReactNode> = {
    overview: <OverviewPage go={setPage} />,
    users: <UsersPage />,
    predictions: <PredictionsPage go={setPage} />,
    analytics: <AnalyticsPage go={setPage} />,
    dataset: <DatasetPage go={setPage} />,
    "ml-model": <MLModelPage go={setPage} />,
    api: <APIPage go={setPage} />,
    logs: <LogsPage />,
    notifications: <AdminNotificationsPage />,
    docs: <DocsPage />,
    settings: <AdminSettingsPage />,
  };

  // A failed check outranks the last good answer, so "online" cannot outlive the API.
  const checking = !health.error && !health.data;
  const up = !health.error && health.data?.status === "ok";
  const status = health.error ? "API offline" : checking ? "Checking API…" : up ? "API online, model loaded" : "API up, model not loaded";

  return (
    <div className="h-screen flex bg-[#050505] overflow-hidden">
      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-60 flex flex-col border-r border-white/5 transition-transform duration-300 ${sidebarOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"}`}
        style={{ background: "rgba(15,23,42,0.8)", backdropFilter: "blur(20px)" }}
      >
        <div className="p-5 flex items-center gap-2.5 border-b border-white/5">
          <div className="w-8 h-8 rounded-lg bg-black ring-1 ring-red-500/30 overflow-hidden shrink-0"><img src={logo} alt="Cyberastryx" className="w-full h-full object-cover scale-[1.6] object-[50%_58%]" /></div>
          <div>
            <span style={DISPLAY_FONT} className="text-base font-700 text-white">
              Cyber<span className="gradient-text">astryx</span>
            </span>
            <p className="text-[10px] text-rose-400 font-medium mt-px">Admin Console</p>
          </div>
        </div>

        <nav className="flex-1 overflow-y-auto p-3 space-y-0.5">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => { setPage(id); setSidebarOpen(false); }}
              aria-current={page === id ? "page" : undefined}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition-all ${page === id ? "bg-gradient-to-r from-rose-600 to-red-600 text-white font-medium" : "text-neutral-400 hover:text-white hover:bg-white/5"}`}
            >
              <Icon size={16} className="shrink-0" />
              <span className="flex-1 text-left">{label}</span>
            </button>
          ))}
        </nav>

        <div className="p-3 border-t border-white/5 space-y-1">
          <div className="flex items-center gap-3 px-3 py-2">
            <div className="w-7 h-7 rounded-full bg-gradient-to-br from-rose-500 to-red-600 flex items-center justify-center text-xs font-700 text-white shrink-0">
              {initials(name)}
            </div>
            <div className="min-w-0">
              <p className="text-xs font-medium text-white truncate">{name}</p>
              <p className="text-[10px] text-rose-400">Admin console</p>
            </div>
          </div>
          {/* An admin's own Gmail and scans live on the personal dashboard. */}
          <button onClick={() => onNavigate("user-dashboard")} className="w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm text-neutral-400 hover:text-white hover:bg-white/5 transition-all">
            <Inbox size={15} />
            My inbox
          </button>
          <button onClick={handleSignOut} className="w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm text-neutral-500 hover:text-red-400 hover:bg-red-500/5 transition-all">
            <LogOut size={15} />
            Sign out
          </button>
        </div>
      </aside>

      {sidebarOpen && <div className="fixed inset-0 z-30 bg-black/50 lg:hidden" onClick={() => setSidebarOpen(false)} />}

      <div className="flex-1 flex flex-col overflow-hidden">
        <header className="flex items-center gap-4 px-6 py-4 border-b border-white/5 shrink-0" style={{ background: "rgba(15,23,42,0.6)", backdropFilter: "blur(12px)" }}>
          <button aria-label="Open menu" className="lg:hidden text-neutral-400" onClick={() => setSidebarOpen(true)}>
            <Menu size={20} />
          </button>
          <div className="flex-1" />
          <button
            onClick={() => setPage(up ? "api" : "settings")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${up ? "bg-emerald-500/10 border-emerald-500/20" : checking ? "bg-yellow-500/10 border-yellow-500/20" : "bg-red-500/10 border-red-500/20"}`}
          >
            <Server size={12} className={up ? "text-emerald-400" : checking ? "text-yellow-400" : "text-red-400"} />
            <span className={`text-xs ${up ? "text-emerald-400" : checking ? "text-yellow-400" : "text-red-400"}`}>{status}</span>
          </button>
          <div className="w-8 h-8 rounded-full bg-gradient-to-br from-rose-500 to-red-600 flex items-center justify-center text-xs font-700 text-white">
            {initials(name)}
          </div>
        </header>

        <main className="flex-1 overflow-y-auto p-6">{PAGE_COMPONENTS[page]}</main>
      </div>
    </div>
  );
}
