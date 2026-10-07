import logo from "../../imports/logo.jpeg";
import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  LayoutDashboard, Search, Upload, History, BarChart2, FileText, Bell,
  User, Settings, LogOut, Shield, Mail, AlertTriangle, CheckCircle,
  Clock, ChevronRight, Download, Share2, X, Menu, Zap, Target, Activity,
  SortDesc, SortAsc, ChevronLeft, Inbox, Link2, Image as ImageIcon, Timer,
  ThumbsUp, ThumbsDown, Trash2, PlugZap,
} from "lucide-react";
import {
  PieChart, Pie, Cell, LineChart, Line, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer, Legend, AreaChart, Area,
} from "recharts";
import {
  api, scanInbox, isN8nUp, errorMessage,
  type Classification, type CheckResult, type ScannedEmail, type Stats,
} from "../../lib/api";
import { history, toCsv, download, timeAgo, formatDateTime, pct, type HistoryEntry } from "../../lib/history";
import { settings, session, initials, DEFAULT_SETTINGS } from "../../lib/settings";
import { createStore } from "../../lib/store";
import {
  verdictOf, normaliseVerdict, riskLevel, VERDICT_STYLE, MIN_CONFIDENCE, MIN_SPAM_PROB, type Verdict,
} from "../../lib/verdict";
import {
  AXIS_TICK, DISPLAY_FONT, TOOLTIP_STYLE, EmptyState, ErrorPanel, Loader, PageHeader, RiskBadge,
  Spinner, StatCard, VerdictBadge, shortDate, useLoad, type Stat,
} from "../shared/ui";

interface UserDashboardProps {
  onNavigate: (page: string) => void;
}

type Page =
  | "overview" | "analyzer" | "inbox" | "history" | "analytics"
  | "reports" | "notifications" | "profile" | "settings";

type Go = (page: Page) => void;

const NAV_ITEMS: { id: Page; label: string; icon: typeof Search }[] = [
  { id: "overview", label: "Dashboard", icon: LayoutDashboard },
  { id: "analyzer", label: "Analyze Email", icon: Search },
  { id: "inbox", label: "Inbox Scanner", icon: Inbox },
  { id: "history", label: "Prediction History", icon: History },
  { id: "analytics", label: "Analytics", icon: BarChart2 },
  { id: "reports", label: "Reports", icon: FileText },
  { id: "notifications", label: "Alerts", icon: Bell },
  { id: "profile", label: "Profile", icon: User },
  { id: "settings", label: "Settings", icon: Settings },
];

// When the alerts page was last opened; alerts newer than this count as unread.
const alertsSeen = createStore<string>("cyberastryx.alertsSeen", "");

function isFlagged(e: HistoryEntry) {
  return e.verdict === "Spam" || e.verdict === "Suspicious";
}

function useUnreadAlerts(): number {
  const entries = history.use();
  const seen = alertsSeen.use();
  return entries.filter((e) => isFlagged(e) && e.ts > seen).length;
}

// ─── Overview ────────────────────────────────────────────────────────────────

function overviewCards(s: Stats): Stat[] {
  const week = s.daily.slice(-7).reduce((sum, d) => sum + d.total, 0);
  const last = s.last_prediction;
  return [
    { label: "Total Analyzed", value: s.total.toLocaleString(), delta: `last ${s.period_days} days`, icon: Mail, color: "red" },
    { label: "Flagged as Spam", value: s.spam.toLocaleString(), delta: s.total ? `${pct(s.spam_rate)} of analyzed` : "nothing analyzed yet", icon: AlertTriangle, color: "red" },
    { label: "Passed as Safe", value: s.ham.toLocaleString(), delta: s.total ? `${pct(s.ham / s.total)} of analyzed` : "nothing analyzed yet", icon: CheckCircle, color: "emerald" },
    { label: "Avg Confidence", value: pct(s.avg_confidence), delta: "in the model's own label", icon: Zap, color: "orange" },
    { label: "Avg Response", value: s.avg_response_ms === null ? "—" : `${s.avg_response_ms} ms`, delta: s.p95_response_ms === null ? "model inference" : `95% under ${s.p95_response_ms} ms`, icon: Timer, color: "rose" },
    { label: "Checked Accuracy", value: pct(s.accuracy), delta: s.labelled ? `on ${s.labelled} emails with feedback` : "no feedback given yet", icon: Target, color: "orange" },
    { label: "Last Analysis", value: last ? timeAgo(last.ts) : "—", delta: last ? `${last.label === "SPAM" ? "Spam" : "Safe"} — ${pct(last.confidence)}` : "nothing analyzed yet", icon: Clock, color: "slate" },
    { label: "This Week", value: week.toLocaleString(), delta: "emails in the last 7 days", icon: Activity, color: "rose" },
  ];
}

function OverviewPage({ go }: { go: Go }) {
  const stats = useLoad(() => api.stats(30, 1), 30000);
  const entries = history.use();
  const who = session.use();

  return (
    <div className="space-y-6">
      <PageHeader
        title="Dashboard"
        subtitle={`Welcome back${who ? ", " + who.name.split(" ")[0] : ""}. Here's your protection summary.`}
      />

      <Loader state={stats} onOpenSettings={() => go("settings")}>
        {(s) => {
          const pie = [
            { name: "Spam", value: s.spam, color: VERDICT_STYLE.Spam.fill },
            { name: "Safe", value: s.ham, color: VERDICT_STYLE.Safe.fill },
          ];
          const week = s.daily.slice(-7).map((d) => ({ day: shortDate(d.date), spam: d.spam, safe: d.ham }));
          return (
            <>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                {overviewCards(s).map((c) => (
                  <StatCard key={c.label} {...c} />
                ))}
              </div>
              <p className="text-xs text-neutral-600 -mt-3">
                Counts come from the API's prediction log, so they include everything that called the model: this
                site, the n8n workflow and the browser extension. Labels here are the model's raw output.
              </p>

              <div className="grid lg:grid-cols-3 gap-5">
                <div className="glass rounded-xl p-5">
                  <h3 className="text-sm font-semibold text-white mb-4">Spam vs Safe</h3>
                  {s.total === 0 ? (
                    <EmptyState icon={Mail} title="No predictions yet" hint="Analyze an email or scan your inbox." />
                  ) : (
                    <ResponsiveContainer width="100%" height={180}>
                      <PieChart>
                        <Pie data={pie} cx="50%" cy="50%" innerRadius={50} outerRadius={80} paddingAngle={3} dataKey="value">
                          {pie.map((entry) => (
                            <Cell key={entry.name} fill={entry.color} />
                          ))}
                        </Pie>
                        <Tooltip contentStyle={TOOLTIP_STYLE} />
                        <Legend iconSize={8} wrapperStyle={{ fontSize: "11px", color: "#94a3b8" }} />
                      </PieChart>
                    </ResponsiveContainer>
                  )}
                </div>

                <div className="glass rounded-xl p-5 lg:col-span-2">
                  <h3 className="text-sm font-semibold text-white mb-4">Detection Trend — last 7 days</h3>
                  <ResponsiveContainer width="100%" height={180}>
                    <AreaChart data={week}>
                      <defs>
                        <linearGradient id="gSpam" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#ef4444" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#ef4444" stopOpacity={0} />
                        </linearGradient>
                        <linearGradient id="gSafe" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#10b981" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                      <XAxis dataKey="day" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                      <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={30} allowDecimals={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Area type="monotone" dataKey="safe" stroke="#10b981" fill="url(#gSafe)" strokeWidth={2} />
                      <Area type="monotone" dataKey="spam" stroke="#ef4444" fill="url(#gSpam)" strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          );
        }}
      </Loader>

      <div className="glass rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-semibold text-white">Recent Analyses</h3>
          <button onClick={() => go("history")} className="text-xs text-red-400 hover:text-red-300 flex items-center gap-1">
            View all <ChevronRight size={12} />
          </button>
        </div>
        {entries.length === 0 ? (
          <EmptyState icon={History} title="Nothing analyzed from this browser yet" hint="Emails you analyze or scan here are listed with their subject lines." />
        ) : (
          <div className="space-y-2">
            {entries.slice(0, 5).map((row) => (
              <div key={row.id} className="flex items-center gap-4 p-3 rounded-lg hover:bg-white/3 transition-colors">
                <span className="text-xs text-neutral-600 w-16 shrink-0">{timeAgo(row.ts)}</span>
                <p className="flex-1 text-sm text-neutral-300 truncate">{row.subject}</p>
                <VerdictBadge verdict={row.verdict} />
                <span className="text-xs font-mono text-neutral-500 hidden sm:block w-16 text-right whitespace-nowrap">risk {row.risk}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

// ─── Analyzer ────────────────────────────────────────────────────────────────

/** A .eml file is headers, a blank line, then the body. Keep what the model is trained to read. */
function textFromFile(name: string, content: string): string {
  if (!/\.eml$/i.test(name)) return content;
  const split = content.search(/\r?\n\r?\n/);
  if (split === -1) return content;
  const headers = content.slice(0, split).replace(/\r?\n[ \t]+/g, " ");
  const header = (field: string) => (headers.match(new RegExp("^" + field + ":\\s*(.*)$", "im"))?.[1] ?? "").trim();
  const body = content.slice(split).trim();
  return `Subject: ${header("Subject")} From: ${header("From")} ${body}`;
}

function firstLine(text: string): string {
  const subject = text.match(/^\s*Subject:\s*(.+?)(?:\s+From:|\r?\n|$)/i)?.[1];
  const line = (subject ?? text.trim().split(/\r?\n/)[0] ?? "").trim();
  return line.length > 90 ? line.slice(0, 90) + "…" : line || "(no text)";
}

const RECOMMENDATION: Record<Verdict, string> = {
  Spam: "Treat as spam: do not click links or reply. The Gmail pipeline would archive this automatically.",
  Suspicious: "Read with care. The model leans spam but not strongly enough for the pipeline to act, and it often over-flags legitimate mail in this range.",
  Safe: "Nothing here looks like spam to the model.",
};

function explain(r: Classification, verdict: Verdict): string {
  const p = pct(r.spam_prob);
  if (verdict === "Spam") {
    return `The model puts the probability of spam at ${p}. That clears both bars the Gmail pipeline requires before it archives anything: confidence of at least ${MIN_CONFIDENCE * 100}% and a spam probability of at least ${MIN_SPAM_PROB * 100}%.`;
  }
  if (verdict === "Suspicious") {
    return `The model's own label is spam, at ${p}. That is below the ${MIN_SPAM_PROB * 100}% bar the Gmail pipeline acts on, so this email would be left in the inbox.`;
  }
  return `The model puts the probability of spam at ${p}, so its label is not-spam.`;
}

function EmailResult({ text, emailId, result }: { text: string; emailId: string; result: Classification }) {
  const verdict = verdictOf(result);
  const style = VERDICT_STYLE[verdict];
  const risk = Math.round(result.spam_prob * 100);
  const sig = result.signals;
  const [feedback, setFeedback] = useState<{ state: "idle" | "sending" | "done" | "error"; note?: string }>({ state: "idle" });
  const [copied, setCopied] = useState(false);

  const keywords = sig
    ? [
        ...sig.spam_keywords.map((k) => ({ k, kind: "spam" })),
        ...sig.urgency_keywords.map((k) => ({ k, kind: "urgency" })),
        ...sig.phishing_keywords.map((k) => ({ k, kind: "phishing" })),
      ]
    : [];

  const summary =
    `Cyberastryx analysis\n` +
    `Verdict: ${verdict}\nSpam probability: ${pct(result.spam_prob)}\nModel label: ${result.label} (confidence ${pct(result.confidence)})\n` +
    `Risk score: ${risk}/100\n` +
    (keywords.length ? `Phrases found: ${keywords.map((x) => x.k).join(", ")}\n` : "") +
    (sig ? `Links in text: ${sig.url_count}\n` : "") +
    `\n${explain(result, verdict)}\n\n${RECOMMENDATION[verdict]}\n`;

  async function send(wasRight: boolean) {
    setFeedback({ state: "sending" });
    const opposite = result.label === "SPAM" ? "HAM" : "SPAM";
    try {
      const res = await api.sendFeedback(text, wasRight ? result.label : opposite, result.label, emailId, result.confidence);
      setFeedback({
        state: "done",
        note: res.retrain_due
          ? "Recorded. Enough corrections have built up to retrain the model (Admin → ML Model)."
          : "Recorded. Corrections like this are what the model is retrained on.",
      });
    } catch (err) {
      setFeedback({ state: "error", note: errorMessage(err) });
    }
  }

  async function share() {
    try {
      await navigator.clipboard.writeText(summary);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      download("cyberastryx-analysis.txt", summary);
    }
  }

  return (
    <div className="glass rounded-xl p-5 space-y-4">
      <div className="flex items-center justify-between">
        <span className={`text-2xl font-800 ${style.text}`} style={DISPLAY_FONT}>
          {verdict.toUpperCase()}
        </span>
        <div className="text-right">
          <p className="font-mono text-lg font-600 text-white">{pct(result.confidence)}</p>
          <p className="text-xs text-neutral-500">confidence in “{result.label === "SPAM" ? "spam" : "not spam"}”</p>
        </div>
      </div>

      <div>
        <div className="flex justify-between text-xs text-neutral-500 mb-1.5">
          <span>Risk score (spam probability)</span>
          <span className="font-mono">{risk}/100</span>
        </div>
        <div className="h-2 bg-white/5 rounded-full overflow-hidden">
          <div
            className={`h-full rounded-full transition-all duration-700 ${risk >= 85 ? "bg-red-500" : risk >= 50 ? "bg-yellow-500" : "bg-emerald-500"}`}
            style={{ width: `${risk}%` }}
          />
        </div>
      </div>

      {keywords.length > 0 && (
        <div>
          <p className="text-xs text-neutral-500 mb-2">Phrases found in the text</p>
          <div className="flex flex-wrap gap-2">
            {keywords.map(({ k, kind }) => (
              <span key={kind + k} title={kind + " phrase"} className="px-2 py-0.5 rounded bg-red-500/10 border border-red-500/20 text-red-400 text-xs font-mono">
                {k}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="p-3 rounded-lg bg-white/3 border border-white/5">
        <p className="text-xs text-neutral-500 mb-1.5 font-medium">Why this verdict</p>
        <p className="text-xs text-neutral-300 leading-relaxed">{explain(result, verdict)}</p>
        {sig && (
          <p className="text-xs text-neutral-500 leading-relaxed mt-2">
            {keywords.length} listed phrase{keywords.length === 1 ? "" : "s"} and {sig.url_count} link
            {sig.url_count === 1 ? "" : "s"} were found. They are shown for context: the model scores the whole
            text, not this list.
          </p>
        )}
      </div>

      <div className={`p-3 rounded-lg border ${style.badge}`}>
        <p className="text-xs font-medium mb-0.5 text-white">Recommendation</p>
        <p className={`text-xs ${style.text}`}>{RECOMMENDATION[verdict]}</p>
      </div>

      <div className="p-3 rounded-lg bg-white/3 border border-white/5">
        {feedback.state === "done" || feedback.state === "error" ? (
          <p className={`text-xs ${feedback.state === "error" ? "text-red-400" : "text-emerald-400"}`}>{feedback.note}</p>
        ) : (
          <div className="flex items-center justify-between gap-3">
            <p className="text-xs text-neutral-400">Did the model label this correctly?</p>
            <div className="flex gap-2">
              <button disabled={feedback.state === "sending"} onClick={() => send(true)} className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-white/10 text-xs text-neutral-300 hover:bg-white/5 disabled:opacity-40">
                <ThumbsUp size={12} /> Yes
              </button>
              <button disabled={feedback.state === "sending"} onClick={() => send(false)} className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-white/10 text-xs text-neutral-300 hover:bg-white/5 disabled:opacity-40">
                <ThumbsDown size={12} /> No, it's {result.label === "SPAM" ? "not spam" : "spam"}
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between text-xs text-neutral-600">
        <span className="font-mono">
          {result.inference_ms === undefined ? "" : `Model time: ${result.inference_ms} ms`}
        </span>
        <div className="flex gap-3">
          <button onClick={() => download("cyberastryx-analysis.txt", summary)} className="flex items-center gap-1 hover:text-neutral-400 transition-colors">
            <Download size={12} /> Report
          </button>
          <button onClick={share} className="flex items-center gap-1 hover:text-neutral-400 transition-colors">
            <Share2 size={12} /> {copied ? "Copied" : "Copy summary"}
          </button>
        </div>
      </div>
    </div>
  );
}

function CheckResultCard({ result }: { result: CheckResult }) {
  const verdict = normaliseVerdict(result.verdict);
  if (verdict === "Unknown") {
    return <ErrorPanel error={new Error("Could not check this" + (result.error ? ": " + result.error : "."))} />;
  }
  const style = VERDICT_STYLE[verdict];
  const signals = [...result.signals].sort((a, b) => b.weight - a.weight);
  return (
    <div className="glass rounded-xl p-5 space-y-4">
      <div className="flex items-center justify-between">
        <span className={`text-2xl font-800 ${style.text}`} style={DISPLAY_FONT}>
          {result.verdict.toUpperCase()}
        </span>
        <div className="text-right">
          <p className="font-mono text-lg font-600 text-white">{result.risk_score}/100</p>
          <p className="text-xs text-neutral-500">risk score</p>
        </div>
      </div>
      <div className="h-2 bg-white/5 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-700 ${result.risk_score >= 60 ? "bg-red-500" : result.risk_score >= 30 ? "bg-yellow-500" : "bg-emerald-500"}`}
          style={{ width: `${Math.min(100, result.risk_score)}%` }}
        />
      </div>
      {signals.length === 0 ? (
        <p className="text-xs text-neutral-500">No risk signals were triggered.</p>
      ) : (
        <ul className="space-y-1.5">
          {signals.map((s, i) => (
            <li key={i} className="flex justify-between gap-4 text-xs border-b border-white/5 pb-1.5">
              <span className="text-neutral-300">{s.description}</span>
              <span className="font-mono text-red-400 shrink-0">+{s.weight}</span>
            </li>
          ))}
        </ul>
      )}
      {result.ocr_text && (
        <div className="p-3 rounded-lg bg-white/3 border border-white/5">
          <p className="text-xs text-neutral-500 mb-1.5 font-medium">Text read from the image</p>
          <p className="text-xs text-neutral-300 leading-relaxed break-words">{result.ocr_text.slice(0, 600)}</p>
        </div>
      )}
      {result.error && <p className="text-xs text-yellow-400">Partial result: {result.error}</p>}
    </div>
  );
}

type AnalyzerTab = "email" | "link" | "image";

function AnalyzerPage({ go }: { go: Go }) {
  const [tab, setTab] = useState<AnalyzerTab>("email");
  const [emailText, setEmailText] = useState("");
  const [url, setUrl] = useState("");
  const [dragging, setDragging] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [emailResult, setEmailResult] = useState<{ text: string; emailId: string; result: Classification } | null>(null);
  const [checkResult, setCheckResult] = useState<CheckResult | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  function reset() {
    setError(null);
    setEmailResult(null);
    setCheckResult(null);
  }

  function readFile(f: File | undefined) {
    if (!f) return;
    const reader = new FileReader();
    reader.onload = (ev) => setEmailText(textFromFile(f.name, String(ev.target?.result ?? "")));
    reader.readAsText(f);
  }

  async function analyze() {
    reset();
    setAnalyzing(true);
    try {
      if (tab === "email") {
        const text = emailText.trim();
        const emailId = "web-" + Date.now().toString(36);
        const result = await api.classify(text, emailId);
        setEmailResult({ text, emailId, result });
        history.add([{
          source: "Manual", subject: firstLine(text), from: "", verdict: verdictOf(result),
          risk: Math.round(result.spam_prob * 100), confidence: Math.round(result.confidence * 1000) / 10,
          ms: result.inference_ms ?? null,
        }]);
      } else {
        const target = url.trim();
        const started = performance.now();
        const result = tab === "link" ? await api.checkLink(target) : await api.checkImage(target);
        setCheckResult(result);
        history.add([{
          source: tab === "link" ? "Link" : "Image", subject: target, from: "", verdict: normaliseVerdict(result.verdict),
          risk: Math.min(100, Math.round(result.risk_score)), confidence: null, ms: Math.round(performance.now() - started),
        }]);
      }
    } catch (err) {
      setError(err);
    }
    setAnalyzing(false);
  }

  const hasInput = tab === "email" ? emailText.trim() !== "" : url.trim() !== "";
  const tabs: { id: AnalyzerTab; label: string; icon: typeof Mail }[] = [
    { id: "email", label: "Email text", icon: Mail },
    { id: "link", label: "Link", icon: Link2 },
    { id: "image", label: "Image", icon: ImageIcon },
  ];

  return (
    <div className="space-y-6">
      <PageHeader title="Analyze Email" subtitle="Run an email, a link or an image through the Cyberastryx model and checkers." />

      <div className="flex bg-white/5 rounded-xl p-1 w-fit">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => { setTab(id); setUrl(""); reset(); }}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${tab === id ? "bg-white/10 text-white" : "text-neutral-500 hover:text-neutral-300"}`}
          >
            <Icon size={14} /> {label}
          </button>
        ))}
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        <div className="space-y-4">
          {tab === "email" ? (
            <div
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); readFile(e.dataTransfer.files[0]); }}
              className={`glass rounded-xl border-2 border-dashed transition-colors ${dragging ? "border-red-500/50 bg-red-500/5" : "border-white/10"}`}
            >
              <textarea
                aria-label="Email content"
                placeholder="Paste email content here — or drag & drop a .txt / .eml file..."
                value={emailText}
                onChange={(e) => setEmailText(e.target.value)}
                className="w-full bg-transparent p-4 text-sm text-neutral-300 placeholder:text-neutral-600 focus:outline-none resize-none min-h-[220px]"
              />
              {dragging && <div className="p-4 text-center text-sm text-red-400 border-t border-white/5">Drop file here</div>}
            </div>
          ) : (
            <div className="glass rounded-xl p-4">
              <label htmlFor="check-url" className="block text-xs text-neutral-500 mb-2">
                {tab === "link" ? "Link to check" : "Address of an image to scan"}
              </label>
              <input
                id="check-url"
                type="url"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter" && hasInput && !analyzing) analyze(); }}
                placeholder={tab === "link" ? "https://suspicious-site.com/login" : "https://example.com/image.jpg"}
                className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors text-sm"
              />
              <p className="text-xs text-neutral-600 mt-2">
                {tab === "link"
                  ? "The API fetches the page and looks for phishing signals such as brand impersonation and risky domains."
                  : "The API downloads the image, reads any text in it and checks for spam imagery."}
              </p>
            </div>
          )}

          <div className="flex gap-3">
            {tab === "email" && (
              <>
                <button onClick={() => fileRef.current?.click()} className="flex items-center gap-2 px-4 py-2.5 rounded-xl border border-white/10 text-sm text-neutral-300 hover:bg-white/5 transition-all">
                  <Upload size={14} /> Upload file
                </button>
                <input ref={fileRef} type="file" accept=".txt,.eml" className="hidden" onChange={(e) => { readFile(e.target.files?.[0]); e.target.value = ""; }} />
              </>
            )}
            <button
              onClick={analyze}
              disabled={!hasInput || analyzing}
              className="flex-1 flex items-center justify-center gap-2 py-2.5 rounded-xl gradient-bg text-white text-sm font-semibold hover:opacity-90 disabled:opacity-40 transition-all"
            >
              {analyzing ? <><Spinner /> Analyzing...</> : <><Zap size={14} /> {tab === "email" ? "Analyze" : tab === "link" ? "Check link" : "Scan image"}</>}
            </button>
          </div>

          {tab === "email" && emailText && (
            <button onClick={() => { setEmailText(""); reset(); }} className="text-xs text-neutral-500 hover:text-neutral-300 flex items-center gap-1">
              <X size={12} /> Clear
            </button>
          )}
        </div>

        <div>
          {error !== null && <ErrorPanel error={error} onRetry={analyze} onOpenSettings={() => go("settings")} />}
          {error === null && !emailResult && !checkResult && (
            <div className="glass rounded-xl h-full min-h-[220px] flex items-center justify-center">
              <EmptyState icon={Search} title="Analysis results will appear here." hint={tab === "email" ? "Paste email text and click Analyze" : "Enter an address and run the check"} />
            </div>
          )}
          {emailResult && <EmailResult key={emailResult.emailId} {...emailResult} />}
          {checkResult && <CheckResultCard result={checkResult} />}
        </div>
      </div>
    </div>
  );
}

// ─── Inbox scanner ───────────────────────────────────────────────────────────

/** Gmail snippets arrive HTML-escaped ("don&#39;t"). */
function decodeEntities(text: string): string {
  const el = document.createElement("textarea");
  el.innerHTML = text;
  return el.value;
}

// Kept outside the component so the last scan survives switching pages.
let lastScan: { emails: ScannedEmail[]; at: string; filter: string } | null = null;

function scanSummary(emails: ScannedEmail[]): string {
  const count = (v: string) => emails.filter((e) => normaliseVerdict(e.verdict) === v).length;
  const spam = count("Spam");
  const suspicious = count("Suspicious");
  const safe = count("Safe");
  const n = emails.length;
  if (spam) return `${spam} spam${suspicious ? ` and ${suspicious} suspicious` : ""} out of ${n} emails`;
  if (suspicious) return `${suspicious} suspicious out of ${n} emails — worth a look`;
  if (safe === n) return `All ${n} emails look clean`;
  return `${n - safe} of ${n} emails could not be classified`;
}

function InboxPage({ go }: { go: Go }) {
  const [limit, setLimit] = useState(10);
  const [filter, setFilter] = useState("INBOX");
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [scan, setScan] = useState(lastScan);
  const [services, setServices] = useState<{ n8n: boolean; api: boolean } | null>(null);
  const cfg = settings.use();

  // Cheap reachability checks only; neither of these runs the workflow.
  useEffect(() => {
    let cancelled = false;
    Promise.all([isN8nUp(), api.health().then((h) => h.status === "ok", () => false)]).then(
      ([n8n, apiOk]) => !cancelled && setServices({ n8n, api: apiOk }),
    );
    return () => {
      cancelled = true;
    };
  }, [cfg.webhookUrl, cfg.apiUrl, scan]);

  async function run() {
    setScanning(true);
    setError(null);
    try {
      const emails = await scanInbox(limit, filter);
      lastScan = { emails, at: new Date().toISOString(), filter };
      setScan(lastScan);
      history.add(
        emails.map((e) => ({
          source: "Inbox" as const,
          subject: decodeEntities(e.subject || "(no subject)"),
          from: e.from || "",
          verdict: normaliseVerdict(e.verdict),
          risk: Math.round(e.risk ?? 0),
          confidence: e.confidence === undefined ? null : Math.round(e.confidence * 1000) / 10,
          ms: null,
        })),
      );
    } catch (err) {
      setError(err);
    }
    setScanning(false);
  }

  const selectClass = "w-full bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-red-500";

  return (
    <div className="space-y-6">
      <PageHeader title="Inbox Scanner" subtitle="Pulls your real Gmail messages through n8n and runs each one through the model." />

      <div className="grid lg:grid-cols-[280px_1fr] gap-6 items-start">
        <div className="glass rounded-xl p-5 space-y-4">
          <div className="space-y-1.5">
            {[
              { name: "n8n", up: services?.n8n },
              { name: "Cyberastryx API", up: services?.api },
            ].map((s) => (
              <div key={s.name} className="flex items-center gap-2 text-xs">
                <span className={`w-2 h-2 rounded-full ${s.up === undefined ? "bg-yellow-400" : s.up ? "bg-emerald-400" : "bg-red-400"}`} />
                <span className="text-neutral-400">{s.name}</span>
                <span className="text-neutral-600 ml-auto">{s.up === undefined ? "checking…" : s.up ? "running" : "not reachable"}</span>
              </div>
            ))}
          </div>

          <div>
            <label htmlFor="scan-limit" className="block text-xs text-neutral-500 mb-1.5">Emails to fetch</label>
            <select id="scan-limit" value={limit} onChange={(e) => setLimit(Number(e.target.value))} className={selectClass}>
              {[5, 10, 20, 50].map((n) => (
                <option key={n} value={n} className="bg-neutral-900">{n} emails</option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="scan-filter" className="block text-xs text-neutral-500 mb-1.5">Filter</label>
            <select id="scan-filter" value={filter} onChange={(e) => setFilter(e.target.value)} className={selectClass}>
              <option value="INBOX" className="bg-neutral-900">All inbox</option>
              <option value="UNREAD" className="bg-neutral-900">Unread only</option>
              <option value="SPAM" className="bg-neutral-900">Spam folder</option>
            </select>
          </div>

          <button onClick={run} disabled={scanning} className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl gradient-bg text-white text-sm font-semibold hover:opacity-90 disabled:opacity-40 transition-all">
            {scanning ? <><Spinner /> Scanning…</> : <><Search size={14} /> Scan inbox</>}
          </button>
          <p className="text-xs text-neutral-600 leading-relaxed">
            A scan only reads: it never labels, moves or archives mail. Ten emails take about 15 seconds.
          </p>
        </div>

        <div className="space-y-3">
          {error !== null && <ErrorPanel error={error} onRetry={run} onOpenSettings={() => go("settings")} />}
          {scanning && (
            <div className="space-y-2">
              {[0, 1, 2, 3].map((i) => (
                <div key={i} className="glass rounded-xl h-[72px] animate-pulse" />
              ))}
            </div>
          )}
          {!scanning && error === null && !scan && (
            <div className="glass rounded-xl">
              <EmptyState icon={Inbox} title="Your scanned emails will appear here." hint="Each email is classified as Spam, Suspicious or Safe." />
            </div>
          )}
          {!scanning && scan && (
            <>
              <div className="flex items-center justify-between">
                <p className="text-sm text-neutral-300">{scan.emails.length ? scanSummary(scan.emails) : "No emails matched that filter."}</p>
                <span className="text-xs text-neutral-600">scanned {timeAgo(scan.at)}</span>
              </div>
              {scan.emails.map((e, i) => {
                const verdict = normaliseVerdict(e.verdict);
                return (
                  <div key={e.id || i} className="glass rounded-xl p-4 flex gap-4 border-l-2" style={{ borderLeftColor: VERDICT_STYLE[verdict].fill }}>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium text-white truncate">{decodeEntities(e.subject || "(no subject)")}</p>
                      <p className="text-xs text-neutral-500 truncate">{e.from}</p>
                      {e.snippet && <p className="text-xs text-neutral-600 mt-1 line-clamp-2">{decodeEntities(e.snippet)}</p>}
                    </div>
                    <div className="text-right shrink-0">
                      <VerdictBadge verdict={verdict} />
                      <p className="text-[11px] font-mono text-neutral-500 mt-1">risk {Math.round(e.risk ?? 0)}%</p>
                      {e.date && <p className="text-[11px] text-neutral-600">{new Date(e.date).toLocaleDateString(undefined, { month: "short", day: "numeric" })}</p>}
                    </div>
                  </div>
                );
              })}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

// ─── History ─────────────────────────────────────────────────────────────────

function HistoryPage() {
  const entries = history.use();
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [newestFirst, setNewestFirst] = useState(true);
  const [page, setPage] = useState(1);
  const PER_PAGE = 10;

  const needle = search.toLowerCase();
  const filtered = entries.filter((r) => {
    const matchSearch = r.subject.toLowerCase().includes(needle) || r.from.toLowerCase().includes(needle) || r.id.toLowerCase().includes(needle);
    const matchFilter = filter === "all" || r.verdict.toLowerCase() === filter;
    return matchSearch && matchFilter;
  });
  const ordered = newestFirst ? filtered : [...filtered].reverse();
  const totalPages = Math.max(1, Math.ceil(ordered.length / PER_PAGE));
  const current = Math.min(page, totalPages);
  const paged = ordered.slice((current - 1) * PER_PAGE, current * PER_PAGE);

  return (
    <div className="space-y-5">
      <PageHeader
        title="Prediction History"
        subtitle="Everything analyzed or scanned from this browser. Kept on this device only."
        action={
          entries.length > 0 ? (
            <button onClick={() => { if (window.confirm("Remove all history from this browser?")) history.clear(); }} className="flex items-center gap-2 px-3 py-2 rounded-lg border border-white/10 text-sm text-neutral-400 hover:text-red-400">
              <Trash2 size={14} /> Clear
            </button>
          ) : undefined
        }
      />

      <div className="glass rounded-xl overflow-hidden">
        <div className="p-4 flex flex-col sm:flex-row gap-3 border-b border-white/5">
          <div className="relative flex-1">
            <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-neutral-500" />
            <input
              aria-label="Search history"
              value={search}
              onChange={(e) => { setSearch(e.target.value); setPage(1); }}
              placeholder="Search by subject, sender or ID..."
              className="w-full pl-9 pr-4 py-2 bg-white/5 border border-white/10 rounded-lg text-sm text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors"
            />
          </div>
          <div className="flex gap-2 flex-wrap">
            {["all", "safe", "suspicious", "spam"].map((f) => (
              <button
                key={f}
                onClick={() => { setFilter(f); setPage(1); }}
                className={`px-3 py-2 rounded-lg text-xs font-medium capitalize transition-all ${filter === f ? "gradient-bg text-white" : "border border-white/10 text-neutral-400 hover:text-white"}`}
              >
                {f}
              </button>
            ))}
          </div>
          <button onClick={() => setNewestFirst(!newestFirst)} className="flex items-center gap-2 px-3 py-2 rounded-lg border border-white/10 text-sm text-neutral-400 hover:text-white whitespace-nowrap">
            {newestFirst ? <SortDesc size={14} /> : <SortAsc size={14} />}
            {newestFirst ? "Newest" : "Oldest"}
          </button>
        </div>

        {paged.length === 0 ? (
          <EmptyState icon={History} title={entries.length ? "Nothing matches that search." : "No history yet."} hint={entries.length ? undefined : "Analyze an email or scan your inbox to start one."} />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-white/5">
                  {["Date", "Source", "Subject", "Verdict", "Confidence", "Risk", "Time"].map((h) => (
                    <th key={h} className="px-4 py-3 text-left text-xs text-neutral-600 font-medium whitespace-nowrap">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {paged.map((row) => (
                  <tr key={row.id} className="border-b border-white/3 hover:bg-white/2 transition-colors">
                    <td className="px-4 py-3 text-xs text-neutral-500 whitespace-nowrap">{formatDateTime(row.ts)}</td>
                    <td className="px-4 py-3 text-xs text-neutral-500 whitespace-nowrap">{row.source}</td>
                    <td className="px-4 py-3 text-neutral-300 max-w-[280px]">
                      <p className="truncate">{row.subject}</p>
                      {row.from && <p className="truncate text-xs text-neutral-600">{row.from}</p>}
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap"><VerdictBadge verdict={row.verdict} /></td>
                    <td className="px-4 py-3 font-mono text-xs text-neutral-300 whitespace-nowrap">{row.confidence === null ? "—" : row.confidence + "%"}</td>
                    <td className="px-4 py-3 whitespace-nowrap"><RiskBadge risk={riskLevel(row.risk)} /> <span className="text-xs font-mono text-neutral-600">{row.risk}</span></td>
                    <td className="px-4 py-3 font-mono text-xs text-neutral-500 whitespace-nowrap">{row.ms === null ? "—" : row.ms + " ms"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="p-4 flex items-center justify-between border-t border-white/5">
          <p className="text-xs text-neutral-600">{filtered.length} result{filtered.length === 1 ? "" : "s"}</p>
          <div className="flex items-center gap-2">
            <button aria-label="Previous page" disabled={current === 1} onClick={() => setPage(current - 1)} className="p-1.5 rounded border border-white/10 text-neutral-400 disabled:opacity-30 hover:text-white transition-colors">
              <ChevronLeft size={14} />
            </button>
            <span className="text-xs text-neutral-400 px-2">{current} / {totalPages}</span>
            <button aria-label="Next page" disabled={current >= totalPages} onClick={() => setPage(current + 1)} className="p-1.5 rounded border border-white/10 text-neutral-400 disabled:opacity-30 hover:text-white transition-colors">
              <ChevronRight size={14} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── Analytics ───────────────────────────────────────────────────────────────

function AnalyticsPage({ go }: { go: Go }) {
  const stats = useLoad(() => api.stats(30, 0), 60000);
  return (
    <div className="space-y-6">
      <PageHeader title="Analytics" subtitle="From the API's prediction log, last 30 days." />
      <Loader state={stats} onOpenSettings={() => go("settings")}>
        {(s) => {
          const daily = s.daily.map((d) => ({ day: shortDate(d.date), safe: d.ham, spam: d.spam }));
          return (
            <div className="grid lg:grid-cols-2 gap-5">
              <div className="glass rounded-xl p-5">
                <h3 className="text-sm font-semibold text-white mb-4">Daily Volume</h3>
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={daily}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                    <XAxis dataKey="day" tick={AXIS_TICK} axisLine={false} tickLine={false} interval={4} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={40} allowDecimals={false} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                    <Bar dataKey="safe" stackId="a" fill="#10b981" />
                    <Bar dataKey="spam" stackId="a" fill="#f0524f" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="glass rounded-xl p-5">
                <h3 className="text-sm font-semibold text-white mb-4">Confidence Distribution</h3>
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={[...s.confidence_distribution].reverse()} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" horizontal={false} />
                    <XAxis type="number" tick={AXIS_TICK} axisLine={false} tickLine={false} allowDecimals={false} />
                    <YAxis dataKey="range" type="category" tick={AXIS_TICK} axisLine={false} tickLine={false} width={60} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                    <Bar dataKey="count" fill="#be123c" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="glass rounded-xl p-5 lg:col-span-2">
                <h3 className="text-sm font-semibold text-white mb-4">Detection Breakdown — last 7 days</h3>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={daily.slice(-7)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(163,163,163,0.06)" />
                    <XAxis dataKey="day" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={30} allowDecimals={false} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend iconSize={8} wrapperStyle={{ fontSize: "11px", color: "#94a3b8" }} />
                    <Line type="monotone" dataKey="safe" stroke="#10b981" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="spam" stroke="#ef4444" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          );
        }}
      </Loader>
    </div>
  );
}

// ─── Reports ─────────────────────────────────────────────────────────────────

function ReportsPage() {
  const entries = history.use();
  const [note, setNote] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState("");
  const stamp = new Date().toISOString().slice(0, 10);

  async function run(id: string, job: () => Promise<string> | string) {
    setBusy(id);
    setNote(null);
    try {
      setNote({ ok: true, text: await job() });
    } catch (err) {
      setNote({ ok: false, text: errorMessage(err) });
    }
    setBusy("");
  }

  function summary(days: number) {
    return async () => {
      const s = await api.stats(days, 0);
      download(`cyberastryx-summary-${days}d-${stamp}.json`, JSON.stringify(s, null, 2), "application/json");
      return `Saved the ${days}-day summary (${s.total} predictions).`;
    };
  }

  const reports = [
    {
      id: "history", name: "History export", type: "CSV", desc: `${entries.length} analyses from this browser`,
      job: () => {
        if (!entries.length) throw new Error("There is no history to export yet.");
        download(`cyberastryx-history-${stamp}.csv`, toCsv(entries as unknown as Record<string, unknown>[], ["ts", "source", "subject", "from", "verdict", "risk", "confidence", "ms"]), "text/csv");
        return `Saved ${entries.length} history rows.`;
      },
    },
    {
      id: "log", name: "Prediction log", type: "CSV", desc: "Latest 500 predictions from the API",
      job: async () => {
        const s = await api.stats(365, 500);
        if (!s.recent.length) throw new Error("The API has not logged any predictions yet.");
        download(`cyberastryx-predictions-${stamp}.csv`, toCsv(s.recent as unknown as Record<string, unknown>[], ["ts", "email_id", "label", "spam_prob", "confidence", "response_ms", "text_len", "model_type", "correct_label"]), "text/csv");
        return `Saved ${s.recent.length} predictions.`;
      },
    },
    { id: "week", name: "Weekly summary", type: "JSON", desc: "Totals and daily series, 7 days", job: summary(7) },
    { id: "month", name: "Monthly summary", type: "JSON", desc: "Totals and daily series, 30 days", job: summary(30) },
  ];

  return (
    <div className="space-y-6">
      <PageHeader title="Reports" subtitle="Download your data. Files are generated in the browser from live figures." />

      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {reports.map((r) => (
          <button key={r.id} disabled={busy !== ""} onClick={() => run(r.id, r.job)} className="glass rounded-xl p-5 text-left hover:bg-white/5 transition-colors group disabled:opacity-60">
            <div className="flex items-start justify-between mb-3">
              <div className="w-10 h-10 rounded-lg gradient-bg flex items-center justify-center group-hover:scale-105 transition-transform">
                {busy === r.id ? <Spinner /> : <FileText size={18} className="text-white" />}
              </div>
              <span className={`px-2 py-0.5 rounded text-[10px] font-700 border ${r.type === "CSV" ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" : "bg-red-500/10 text-red-400 border-red-500/20"}`}>{r.type}</span>
            </div>
            <p className="text-sm font-semibold text-white mb-1">{r.name}</p>
            <p className="text-xs text-neutral-500">{r.desc}</p>
          </button>
        ))}
      </div>

      {note && (
        <p role="status" className={`text-sm ${note.ok ? "text-emerald-400" : "text-red-400"}`}>{note.text}</p>
      )}
    </div>
  );
}

// ─── Alerts ──────────────────────────────────────────────────────────────────

function AlertsPage() {
  const entries = history.use();
  const seenBefore = useRef(alertsSeen.get()).current;
  const flagged = entries.filter(isFlagged);

  // Opening the page is what marks alerts as read.
  useEffect(() => {
    alertsSeen.set(new Date().toISOString());
  }, [entries.length]);

  return (
    <div className="space-y-5">
      <PageHeader title="Alerts" subtitle="Emails, links and images this browser has seen flagged as spam or suspicious." />
      {flagged.length === 0 ? (
        <div className="glass rounded-xl">
          <EmptyState icon={Bell} title="No alerts." hint="Anything flagged in an analysis or an inbox scan shows up here." />
        </div>
      ) : (
        <div className="space-y-2">
          {flagged.slice(0, 100).map((n) => {
            const unread = n.ts > seenBefore;
            return (
              <div key={n.id} className={`glass rounded-xl p-4 flex gap-4 ${unread ? "border-l-2 border-l-red-500" : ""}`}>
                <div className="w-2 h-2 rounded-full mt-1.5 shrink-0" style={{ backgroundColor: VERDICT_STYLE[n.verdict].fill }} />
                <div className="flex-1 min-w-0">
                  <p className={`text-sm font-medium truncate ${unread ? "text-white" : "text-neutral-400"}`}>{n.subject}</p>
                  <p className="text-xs text-neutral-500 mt-0.5 truncate">
                    {n.verdict} · risk {n.risk}/100 · {n.source.toLowerCase()}{n.from ? " · " + n.from : ""}
                  </p>
                </div>
                <span className="text-xs text-neutral-600 whitespace-nowrap">{timeAgo(n.ts)}</span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ─── Profile ─────────────────────────────────────────────────────────────────

function ProfilePage() {
  const who = session.use();
  const entries = history.use();
  const name = who?.name ?? "Local user";
  const flagged = entries.filter(isFlagged).length;

  return (
    <div className="space-y-6">
      <h1 style={DISPLAY_FONT} className="text-2xl font-700 text-white">Profile</h1>
      <div className="grid lg:grid-cols-3 gap-6">
        <div className="glass rounded-xl p-6 text-center">
          <div className="w-20 h-20 rounded-full gradient-bg flex items-center justify-center mx-auto mb-4 text-2xl font-800 text-white" style={DISPLAY_FONT}>
            {initials(name)}
          </div>
          <h2 className="font-semibold text-white mb-0.5">{name}</h2>
          <p className="text-sm text-neutral-500 mb-4 break-all">{who?.email || "No email entered"}</p>
          <span className="px-3 py-1 rounded-full text-xs font-medium bg-red-500/10 border border-red-500/20 text-red-400">Local session</span>
          <div className="mt-5 grid grid-cols-2 gap-3 text-center">
            {[{ v: entries.length.toLocaleString(), l: "Analyses" }, { v: flagged.toLocaleString(), l: "Flagged" }].map((s) => (
              <div key={s.l} className="bg-white/3 rounded-lg p-3">
                <p style={DISPLAY_FONT} className="text-lg font-700 gradient-text">{s.v}</p>
                <p className="text-xs text-neutral-500">{s.l}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-2 space-y-4">
          <div className="glass rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-4">Session details</h3>
            <div className="space-y-3">
              {[
                { label: "Name", value: name },
                { label: "Email", value: who?.email || "—" },
                { label: "Using this browser since", value: who ? formatDateTime(who.since) : "—" },
                { label: "Analyses from this browser", value: entries.length.toLocaleString() },
              ].map((f) => (
                <div key={f.label} className="flex items-center justify-between gap-4 py-2 border-b border-white/5">
                  <span className="text-sm text-neutral-500">{f.label}</span>
                  <span className="text-sm text-white text-right break-all">{f.value}</span>
                </div>
              ))}
            </div>
            <p className="text-xs text-neutral-600 mt-4 leading-relaxed">
              Accounts are not connected to a server yet. This is the name and email you signed in with, remembered
              in this browser, together with what this browser has analyzed.
            </p>
          </div>

          <div className="glass rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-4">Recent activity</h3>
            {entries.length === 0 ? (
              <p className="text-sm text-neutral-500">Nothing yet.</p>
            ) : (
              <div className="space-y-2">
                {entries.slice(0, 5).map((r) => (
                  <div key={r.id} className="flex items-center gap-3 text-sm">
                    <VerdictBadge verdict={r.verdict} />
                    <span className="text-neutral-400 truncate flex-1">{r.subject}</span>
                    <span className="text-xs text-neutral-600 whitespace-nowrap">{timeAgo(r.ts)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── Settings ────────────────────────────────────────────────────────────────

export function ConnectionSettings() {
  const saved = settings.use();
  const [form, setForm] = useState(saved);
  const [test, setTest] = useState<{ state: "idle" | "running" | "done"; lines: { ok: boolean; text: string }[] }>({ state: "idle", lines: [] });
  const dirty = form.apiUrl !== saved.apiUrl || form.apiKey !== saved.apiKey || form.webhookUrl !== saved.webhookUrl;

  async function saveAndTest() {
    settings.set(form);
    setForm(settings.get());
    setTest({ state: "running", lines: [] });
    const lines: { ok: boolean; text: string }[] = [];
    try {
      const h = await api.health();
      lines.push(h.status === "ok"
        ? { ok: true, text: `API reachable, serving the ${h.model_type} model.` }
        : { ok: false, text: "API reachable, but its model has not loaded." });
      try {
        await api.stats(1, 0);
        lines.push({ ok: true, text: "API key accepted." });
      } catch (err) {
        lines.push({ ok: false, text: errorMessage(err) });
      }
    } catch (err) {
      lines.push({ ok: false, text: errorMessage(err) });
    }
    lines.push((await isN8nUp())
      ? { ok: true, text: "n8n reachable. (Whether the workflow is published shows when you scan.)" }
      : { ok: false, text: "n8n not reachable at that webhook address." });
    setTest({ state: "done", lines });
  }

  const input = "w-full px-3 py-2 bg-white/5 border border-white/10 rounded-lg text-sm text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors font-mono";
  const fields: { id: keyof typeof form; label: string; hint: string; type: string; placeholder: string }[] = [
    { id: "apiUrl", label: "API address", hint: "Where spam_detection/api_server.py is running.", type: "url", placeholder: DEFAULT_SETTINGS.apiUrl },
    { id: "apiKey", label: "API key", hint: "From generate_key.py. Kept in this browser only.", type: "password", placeholder: "sk-spam-..." },
    { id: "webhookUrl", label: "n8n scan webhook", hint: "The production /webhook/ address, not /webhook-test/.", type: "url", placeholder: DEFAULT_SETTINGS.webhookUrl },
  ];

  return (
    <div className="glass rounded-xl overflow-hidden">
      <div className="px-5 py-3 border-b border-white/5 flex items-center gap-2">
        <PlugZap size={14} className="text-neutral-500" />
        <h3 className="text-sm font-semibold text-neutral-400">Connection</h3>
      </div>
      <div className="p-5 space-y-4">
        {fields.map((f) => (
          <div key={f.id}>
            <label htmlFor={"cfg-" + f.id} className="block text-sm font-medium text-white">{f.label}</label>
            <p className="text-xs text-neutral-500 mt-0.5 mb-1.5">{f.hint}</p>
            <input
              id={"cfg-" + f.id}
              type={f.type}
              autoComplete="off"
              spellCheck={false}
              value={form[f.id]}
              placeholder={f.placeholder}
              onChange={(e) => setForm({ ...form, [f.id]: e.target.value })}
              className={input}
            />
          </div>
        ))}
        <div className="flex items-center gap-3 pt-1">
          <button onClick={saveAndTest} disabled={test.state === "running"} className="flex items-center gap-2 px-4 py-2 rounded-xl gradient-bg text-white text-sm font-semibold hover:opacity-90 disabled:opacity-40">
            {test.state === "running" ? <Spinner size={14} /> : <PlugZap size={14} />}
            {dirty ? "Save & test" : "Test connection"}
          </button>
          {dirty && <span className="text-xs text-yellow-400">Unsaved changes</span>}
        </div>
        {test.lines.length > 0 && (
          <ul className="space-y-1" role="status">
            {test.lines.map((l, i) => (
              <li key={i} className={`text-xs flex gap-2 ${l.ok ? "text-emerald-400" : "text-red-400"}`}>
                <span>{l.ok ? "✓" : "✕"}</span> {l.text}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

function SettingsPage({ onSignOut }: { onSignOut: () => void }) {
  const entries = history.use();
  const rows: { label: string; desc: string; control: ReactNode }[] = [
    {
      label: "Analysis history",
      desc: `${entries.length} entries stored in this browser`,
      control: (
        <button disabled={!entries.length} onClick={() => { if (window.confirm("Remove all history from this browser?")) history.clear(); }} className="px-4 py-1.5 rounded-lg border border-red-500/30 text-sm text-red-400 hover:bg-red-500/10 transition-all disabled:opacity-40">
          Clear
        </button>
      ),
    },
    {
      label: "Sign out",
      desc: "Ends this browser's session. Settings and history stay.",
      control: (
        <button onClick={onSignOut} className="px-4 py-1.5 rounded-lg border border-white/10 text-sm text-neutral-300 hover:bg-white/5 transition-all">
          Sign out
        </button>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <h1 style={DISPLAY_FONT} className="text-2xl font-700 text-white">Settings</h1>
      <ConnectionSettings />
      <div className="glass rounded-xl overflow-hidden">
        <div className="px-5 py-3 border-b border-white/5">
          <h3 className="text-sm font-semibold text-neutral-400">This browser</h3>
        </div>
        <div className="divide-y divide-white/3">
          {rows.map((item) => (
            <div key={item.label} className="flex items-center justify-between gap-4 p-5">
              <div>
                <p className="text-sm font-medium text-white">{item.label}</p>
                <p className="text-xs text-neutral-500 mt-0.5">{item.desc}</p>
              </div>
              {item.control}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

// ─── Main dashboard shell ─────────────────────────────────────────────────────

export default function UserDashboard({ onNavigate }: UserDashboardProps) {
  const [page, setPage] = useState<Page>("overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const who = session.use();
  const unread = useUnreadAlerts();
  const cfg = settings.use();
  const health = useLoad(() => api.health(), 15000, cfg.apiUrl);
  const name = who?.name ?? "Local user";

  function signOut() {
    session.end();
    onNavigate("landing");
  }

  const PAGE_COMPONENTS: Record<Page, ReactNode> = {
    overview: <OverviewPage go={setPage} />,
    analyzer: <AnalyzerPage go={setPage} />,
    inbox: <InboxPage go={setPage} />,
    history: <HistoryPage />,
    analytics: <AnalyticsPage go={setPage} />,
    reports: <ReportsPage />,
    notifications: <AlertsPage />,
    profile: <ProfilePage />,
    settings: <SettingsPage onSignOut={signOut} />,
  };

  // A failed check outranks the last good answer, so "online" cannot outlive the API.
  const apiState = health.error ? "offline" : health.data ? (health.data.status === "ok" ? "online" : "loading") : "checking";

  return (
    <div className="h-screen flex bg-[#050505] overflow-hidden">
      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-60 flex flex-col glass border-r border-white/5 transition-transform duration-300 ${sidebarOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"}`}
      >
        <div className="p-5 flex items-center gap-2.5 border-b border-white/5">
          <div className="w-8 h-8 rounded-lg bg-black ring-1 ring-red-500/30 overflow-hidden shrink-0"><img src={logo} alt="Cyberastryx" className="w-full h-full object-cover scale-[1.6] object-[50%_58%]" /></div>
          <span style={DISPLAY_FONT} className="text-base font-700">
            Cyber<span className="gradient-text">astryx</span>
          </span>
        </div>

        <nav className="flex-1 overflow-y-auto p-3 space-y-0.5">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => { setPage(id); setSidebarOpen(false); }}
              aria-current={page === id ? "page" : undefined}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition-all ${page === id ? "gradient-bg text-white font-medium" : "text-neutral-400 hover:text-white hover:bg-white/5"}`}
            >
              <Icon size={16} className="shrink-0" />
              <span className="flex-1 text-left">{label}</span>
              {id === "notifications" && unread > 0 && (
                <span className="min-w-5 h-5 px-1 rounded-full bg-red-500 text-white text-[10px] flex items-center justify-center">
                  {unread > 99 ? "99+" : unread}
                </span>
              )}
            </button>
          ))}
        </nav>

        <div className="p-3 border-t border-white/5 space-y-1">
          <div className="flex items-center gap-3 px-3 py-2 rounded-lg">
            <div className="w-7 h-7 rounded-full gradient-bg flex items-center justify-center text-xs font-700 text-white shrink-0">
              {initials(name)}
            </div>
            <div className="flex-1 min-w-0">
              <p className="text-xs font-medium text-white truncate">{name}</p>
              <p className="text-[10px] text-neutral-600 truncate">{who?.email || "Local session"}</p>
            </div>
          </div>
          <button onClick={signOut} className="w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm text-neutral-500 hover:text-red-400 hover:bg-red-500/5 transition-all">
            <LogOut size={15} />
            Sign out
          </button>
        </div>
      </aside>

      {sidebarOpen && <div className="fixed inset-0 z-30 bg-black/50 lg:hidden" onClick={() => setSidebarOpen(false)} />}

      <div className="flex-1 flex flex-col overflow-hidden">
        <header className="flex items-center gap-4 px-6 py-4 border-b border-white/5 glass shrink-0">
          <button aria-label="Open menu" className="lg:hidden text-neutral-400" onClick={() => setSidebarOpen(true)}>
            <Menu size={20} />
          </button>
          <div className="flex-1" />
          <button
            onClick={() => setPage("settings")}
            title="Connection settings"
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs ${apiState === "online" ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400" : apiState === "offline" ? "bg-red-500/10 border-red-500/20 text-red-400" : "bg-yellow-500/10 border-yellow-500/20 text-yellow-400"}`}
          >
            <Shield size={12} />
            {apiState === "online" ? "API online" : apiState === "offline" ? "API offline" : apiState === "loading" ? "Model loading" : "Checking API…"}
          </button>
          <button aria-label="Alerts" onClick={() => setPage("notifications")} className="relative p-2 rounded-lg hover:bg-white/5 transition-colors">
            <Bell size={18} className="text-neutral-400" />
            {unread > 0 && <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-red-500" />}
          </button>
          <button aria-label="Profile" onClick={() => setPage("profile")} className="w-8 h-8 rounded-full gradient-bg flex items-center justify-center text-xs font-700 text-white">
            {initials(name)}
          </button>
        </header>

        <main className="flex-1 overflow-y-auto p-6">{PAGE_COMPONENTS[page]}</main>
      </div>
    </div>
  );
}
