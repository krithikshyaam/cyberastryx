import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { AlertTriangle, FlaskConical, RefreshCw, type LucideIcon } from "lucide-react";
import { ApiError, errorMessage } from "../../lib/api";
import { VERDICT_STYLE, type Risk, type Verdict } from "../../lib/verdict";

export const DISPLAY_FONT = { fontFamily: "Outfit, sans-serif" };

export const TOOLTIP_STYLE = {
  backgroundColor: "rgba(15,23,42,0.95)",
  border: "1px solid rgba(163,163,163,0.1)",
  borderRadius: "8px",
  color: "#f1f5f9",
  fontSize: "12px",
};

export const AXIS_TICK = { fill: "#737373", fontSize: 11 };

// ── Data loading ─────────────────────────────────────────────────────────────

export interface Loaded<T> {
  data: T | null;
  error: ApiError | Error | null;
  loading: boolean;
  reload: () => void;
}

/**
 * Load on mount and on reload(); optionally keep refreshing in the background.
 * A change of `key` starts over, for loads that depend on something outside
 * the component such as the connection settings.
 */
export function useLoad<T>(load: () => Promise<T>, refreshMs?: number, key = ""): Loaded<T> {
  const [state, setState] = useState<{ data: T | null; error: Error | null; loading: boolean }>({
    data: null,
    error: null,
    loading: true,
  });
  const loadRef = useRef(load);
  loadRef.current = load;

  const run = useCallback((quiet: boolean) => {
    let cancelled = false;
    if (!quiet) setState((s) => ({ ...s, loading: true }));
    loadRef.current().then(
      (data) => !cancelled && setState({ data, error: null, loading: false }),
      // A failed background refresh keeps the last good data on screen.
      (error: Error) => !cancelled && setState((s) => ({ data: quiet ? s.data : null, error, loading: false })),
    );
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const cancel = run(false);
    if (!refreshMs) return cancel;
    const timer = setInterval(() => run(true), refreshMs);
    return () => {
      cancel();
      clearInterval(timer);
    };
  }, [run, refreshMs, key]);

  return { ...state, reload: () => run(false) };
}

// ── Layout pieces ────────────────────────────────────────────────────────────

export function PageHeader({ title, subtitle, action }: { title: string; subtitle?: string; action?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div>
        <h1 style={DISPLAY_FONT} className="text-2xl font-700 text-white mb-1">
          {title}
        </h1>
        {subtitle && <p className="text-sm text-neutral-500">{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}

const CARD_COLORS: Record<string, string> = {
  red: "text-red-400 bg-red-500/10 border-red-500/20",
  emerald: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
  orange: "text-orange-400 bg-orange-500/10 border-orange-500/20",
  rose: "text-rose-400 bg-rose-500/10 border-rose-500/20",
  yellow: "text-yellow-400 bg-yellow-500/10 border-yellow-500/20",
  slate: "text-neutral-400 bg-neutral-500/10 border-neutral-500/20",
};

export interface Stat {
  label: string;
  value: string;
  delta: string;
  icon: LucideIcon;
  color: keyof typeof CARD_COLORS;
}

export function StatCard({ label, value, delta, icon: Icon, color }: Stat) {
  return (
    <div className="glass rounded-xl p-4 hover:bg-white/5 transition-colors">
      <div className="flex items-start justify-between mb-3">
        <p className="text-xs text-neutral-500">{label}</p>
        <div className={`w-8 h-8 rounded-lg border flex items-center justify-center ${CARD_COLORS[color]}`}>
          <Icon size={14} />
        </div>
      </div>
      <p style={DISPLAY_FONT} className="text-2xl font-700 text-white mb-0.5 truncate">
        {value}
      </p>
      <p className="text-xs text-neutral-500 truncate">{delta}</p>
    </div>
  );
}

export function VerdictBadge({ verdict }: { verdict: Verdict | "Unknown" }) {
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-700 ${VERDICT_STYLE[verdict].badge}`}>
      {verdict}
    </span>
  );
}

/** Raw model label, as stored in the API's prediction log. */
export function LabelBadge({ label }: { label: string }) {
  return <VerdictBadge verdict={label === "SPAM" ? "Spam" : label === "HAM" ? "Safe" : "Unknown"} />;
}

const RISK_COLOR: Record<Risk, string> = {
  Low: "text-emerald-400",
  Medium: "text-yellow-400",
  High: "text-orange-400",
  Critical: "text-red-400",
};

export function RiskBadge({ risk }: { risk: Risk }) {
  return <span className={`text-xs font-medium ${RISK_COLOR[risk]}`}>{risk}</span>;
}

export function Spinner({ size = 16 }: { size?: number }) {
  return (
    <div
      className="border-2 border-white/30 border-t-white rounded-full animate-spin shrink-0"
      style={{ width: size, height: size }}
    />
  );
}

export function EmptyState({ icon: Icon, title, hint }: { icon: LucideIcon; title: string; hint?: string }) {
  return (
    <div className="flex flex-col items-center justify-center text-center p-8">
      <div className="w-14 h-14 rounded-full bg-white/3 flex items-center justify-center mb-3">
        <Icon size={22} className="text-neutral-600" />
      </div>
      <p className="text-neutral-500 text-sm">{title}</p>
      {hint && <p className="text-neutral-600 text-xs mt-1 max-w-sm">{hint}</p>}
    </div>
  );
}

/** What went wrong and, where the cause is a setting, a way to go and fix it. */
export function ErrorPanel({
  error,
  onRetry,
  onOpenSettings,
}: {
  error: unknown;
  onRetry?: () => void;
  onOpenSettings?: () => void;
}) {
  const kind = error instanceof ApiError ? error.kind : "http";
  const fixableInSettings = kind === "unauthorized" || kind === "unreachable";
  return (
    <div className="rounded-xl border border-red-500/25 bg-red-500/8 p-4 flex gap-3" role="alert">
      <AlertTriangle size={16} className="text-red-400 shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <p className="text-sm text-red-300 break-words">{errorMessage(error)}</p>
        <div className="flex gap-4 mt-2">
          {onRetry && (
            <button onClick={onRetry} className="text-xs text-red-400 hover:text-red-300 flex items-center gap-1">
              <RefreshCw size={11} /> Try again
            </button>
          )}
          {onOpenSettings && fixableInSettings && (
            <button onClick={onOpenSettings} className="text-xs text-red-400 hover:text-red-300">
              Open connection settings
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/** Wrap a page section that depends on one API call. */
export function Loader<T>({
  state,
  onOpenSettings,
  children,
}: {
  state: Loaded<T>;
  onOpenSettings?: () => void;
  children: (data: T) => ReactNode;
}) {
  if (state.data !== null) return <>{children(state.data)}</>;
  if (state.loading) {
    return (
      <div className="glass rounded-xl p-10 flex items-center justify-center gap-3 text-sm text-neutral-500">
        <Spinner /> Loading…
      </div>
    );
  }
  return <ErrorPanel error={state.error} onRetry={state.reload} onOpenSettings={onOpenSettings} />;
}

/**
 * Marks a screen whose contents are illustrative. These screens come from the
 * design but have no backend behind them, so nothing on them is real.
 */
export function SampleDataBanner({ what }: { what: string }) {
  return (
    <div className="rounded-xl border border-yellow-500/25 bg-yellow-500/8 p-3.5 flex gap-3">
      <FlaskConical size={16} className="text-yellow-400 shrink-0 mt-0.5" />
      <p className="text-xs text-yellow-200/90 leading-relaxed">
        <span className="font-semibold text-yellow-300">Sample data.</span> {what}
      </p>
    </div>
  );
}

export function Toggle({ val, onChange, label }: { val: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      role="switch"
      aria-checked={val}
      aria-label={label}
      onClick={() => onChange(!val)}
      style={{ width: "40px", height: "22px" }}
      className={`relative rounded-full transition-colors shrink-0 ${val ? "gradient-bg" : "bg-white/10"}`}
    >
      <span
        className="absolute rounded-full bg-white shadow transition-all"
        style={{ width: "18px", height: "18px", top: "2px", left: val ? "20px" : "2px" }}
      />
    </button>
  );
}

/** Day-of-month tick for the daily series ("2026-10-07" → "Oct 7"). */
export function shortDate(iso: string): string {
  const d = new Date(iso + "T00:00:00");
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
