import logo from "../../imports/logo.jpeg";
import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { Eye, EyeOff, ArrowLeft, Mail, Lock, User, AlertCircle, Info } from "lucide-react";
import { api, errorMessage, signOut } from "../../lib/api";
import { session } from "../../lib/settings";
import { Spinner } from "../shared/ui";

interface AuthPageProps {
  mode: "login" | "register";
  initialRole?: "user" | "admin";
  onNavigate: (page: string) => void;
}

type AuthConfig = { has_users: boolean; signup_open: boolean };

const INPUT =
  "w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors text-sm";

export default function AuthPage({ mode, initialRole = "user", onNavigate }: AuthPageProps) {
  const [view, setView] = useState<"login" | "register" | "forgot">(mode);
  const [showPw, setShowPw] = useState(false);
  const [rememberMe, setRememberMe] = useState(false);
  const [form, setForm] = useState({ name: "", email: "", password: "", confirm: "" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  // null while loading; "unreachable" when the API does not answer.
  const [config, setConfig] = useState<AuthConfig | "unreachable" | null>(null);

  useEffect(() => {
    api.authConfig().then(setConfig).catch(() => setConfig("unreachable"));
  }, []);

  const isLogin = view === "login";
  const isForgot = view === "forgot";
  const noAccounts = config !== null && config !== "unreachable" && !config.has_users;
  const signupClosed = config !== null && config !== "unreachable" && !config.signup_open;
  const mismatch = !isLogin && form.confirm !== "" && form.password !== form.confirm;

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (mismatch) return;
    setBusy(true);
    setError("");
    try {
      const { token, user } = isLogin
        ? await api.login(form.email, form.password, rememberMe)
        : await api.register(form.name, form.email, form.password);
      // Signing in as someone else: end the old session on the server too.
      if (session.get()) await signOut();
      session.start(token, user);
      onNavigate(user.role === "admin" ? "admin-dashboard" : "user-dashboard");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  function switchView(next: "login" | "register" | "forgot") {
    setView(next);
    setError("");
  }

  return (
    <div className="min-h-screen bg-[#050505] flex">
      {/* Left panel */}
      <div className="hidden lg:flex lg:w-1/2 relative flex-col items-center justify-center p-12 overflow-hidden">
        <div className="absolute inset-0">
          <div className="absolute top-0 left-0 w-full h-full bg-gradient-to-br from-red-900/30 via-rose-900/20 to-orange-900/20" />
          <div className="absolute top-1/4 left-1/4 w-64 h-64 rounded-full bg-red-500/10 blur-[60px]" />
          <div className="absolute bottom-1/4 right-1/4 w-64 h-64 rounded-full bg-rose-500/10 blur-[60px]" />
        </div>

        <div className="relative z-10 text-center max-w-sm">
          <div className="w-20 h-20 rounded-2xl bg-black overflow-hidden ring-1 ring-red-500/30 mx-auto mb-8 glow-blue">
            <img src={logo} alt="Cyberastryx" className="w-full h-full object-cover" />
          </div>
          <h2 style={{ fontFamily: "Outfit, sans-serif" }} className="text-3xl font-700 text-white mb-4">
            AI-Powered Email Protection
          </h2>
          <p className="text-neutral-400 leading-relaxed mb-8">
            Cyberastryx scores every email with a locally trained model, giving you a verdict, a risk score and the reasoning behind it.
          </p>

          {/* Mini stat cards */}
          <div className="grid grid-cols-2 gap-3">
            {[
              { val: "99.5%", label: "Test accuracy" },
              { val: "0.9996", label: "ROC AUC" },
              { val: "58.8K", label: "Training emails" },
              { val: "Local", label: "Runs on your machine" },
            ].map((s) => (
              <div key={s.label} className="glass rounded-xl p-3 text-center">
                <div style={{ fontFamily: "Outfit, sans-serif" }} className="text-xl font-700 gradient-text">
                  {s.val}
                </div>
                <div className="text-xs text-neutral-500 mt-0.5">{s.label}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Right panel */}
      <div className="flex-1 flex flex-col items-center justify-center px-6 py-12 relative">
        {/* Back */}
        <button
          onClick={() => onNavigate("landing")}
          className="absolute top-6 left-6 flex items-center gap-2 text-sm text-neutral-400 hover:text-white transition-colors"
        >
          <ArrowLeft size={16} />
          Back to home
        </button>

        <div className="w-full max-w-[400px]">
          {/* Logo small */}
          <div className="flex items-center justify-center gap-2 mb-8 lg:hidden">
            <div className="w-8 h-8 rounded-lg bg-black ring-1 ring-red-500/30 overflow-hidden shrink-0"><img src={logo} alt="Cyberastryx" className="w-full h-full object-cover scale-[1.6] object-[50%_58%]" /></div>
            <span style={{ fontFamily: "Outfit, sans-serif" }} className="text-lg font-700">
              Cyber<span className="gradient-text">astryx</span>
            </span>
          </div>

          {isForgot ? (
            <div>
              <div className="text-center mb-8">
                <h1 style={{ fontFamily: "Outfit, sans-serif" }} className="text-2xl font-700 text-white mb-2">
                  Reset your password
                </h1>
              </div>
              <Notice>
                Cyberastryx does not send email, so there is no reset link. Ask an admin to set a new password for
                you in <strong>Admin → Users</strong>, or, on the machine running the API, run{" "}
                <code className="font-mono">python manage_users.py passwd your@email</code>.
              </Notice>
              <button onClick={() => switchView("login")} className="w-full text-sm text-neutral-400 hover:text-white transition-colors">
                Back to sign in
              </button>
            </div>
          ) : (
            <div>
              <div className="text-center mb-6">
                <h1 style={{ fontFamily: "Outfit, sans-serif" }} className="text-2xl font-700 text-white mb-1.5">
                  {isLogin ? (initialRole === "admin" ? "Admin sign in" : "Welcome back") : "Create your account"}
                </h1>
                <p className="text-sm text-neutral-400">
                  {isLogin
                    ? initialRole === "admin"
                      ? "Sign in with an account that has admin rights"
                      : "Sign in to your Cyberastryx account"
                    : "Start protecting your inbox today"}
                </p>
              </div>

              {config === "unreachable" && (
                <Notice>
                  Cannot reach the Cyberastryx API. Start it with <code className="font-mono">python api_server.py</code>,
                  then reload this page.
                </Notice>
              )}
              {noAccounts && (
                <Notice>
                  No accounts exist yet. Create the first admin on the machine running the API:
                  <code className="block font-mono mt-1.5">python manage_users.py add you@example.com --admin</code>
                </Notice>
              )}
              {!isLogin && signupClosed && !noAccounts && (
                <Notice>Sign-up is closed on this server. Ask an admin to create your account.</Notice>
              )}

              <form onSubmit={handleSubmit} className="space-y-4">
                {!isLogin && (
                  <div>
                    <label htmlFor="auth-name" className="block text-sm text-neutral-400 mb-1.5">Full name</label>
                    <div className="relative">
                      <User size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                      <input
                        id="auth-name"
                        type="text"
                        autoComplete="name"
                        placeholder="Anya Patel"
                        value={form.name}
                        onChange={(e) => setForm({ ...form, name: e.target.value })}
                        className={INPUT}
                      />
                    </div>
                  </div>
                )}

                <div>
                  <label htmlFor="auth-email" className="block text-sm text-neutral-400 mb-1.5">Email address</label>
                  <div className="relative">
                    <Mail size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                    <input
                      id="auth-email"
                      type="email"
                      required
                      autoComplete="email"
                      placeholder="you@example.com"
                      value={form.email}
                      onChange={(e) => setForm({ ...form, email: e.target.value })}
                      className={INPUT}
                    />
                  </div>
                </div>

                <div>
                  <label htmlFor="auth-password" className="block text-sm text-neutral-400 mb-1.5">Password</label>
                  <div className="relative">
                    <Lock size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                    <input
                      id="auth-password"
                      type={showPw ? "text" : "password"}
                      required
                      minLength={isLogin ? undefined : 8}
                      autoComplete={isLogin ? "current-password" : "new-password"}
                      placeholder="••••••••"
                      value={form.password}
                      onChange={(e) => setForm({ ...form, password: e.target.value })}
                      className={INPUT.replace("pr-4", "pr-12")}
                    />
                    <button
                      type="button"
                      aria-label={showPw ? "Hide password" : "Show password"}
                      onClick={() => setShowPw(!showPw)}
                      className="absolute right-3.5 top-1/2 -translate-y-1/2 text-neutral-500 hover:text-neutral-300"
                    >
                      {showPw ? <EyeOff size={16} /> : <Eye size={16} />}
                    </button>
                  </div>
                  {!isLogin && <p className="text-xs text-neutral-600 mt-1.5">At least 8 characters.</p>}
                </div>

                {!isLogin && (
                  <div>
                    <label htmlFor="auth-confirm" className="block text-sm text-neutral-400 mb-1.5">Confirm password</label>
                    <div className="relative">
                      <Lock size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                      <input
                        id="auth-confirm"
                        type="password"
                        required
                        autoComplete="new-password"
                        placeholder="••••••••"
                        value={form.confirm}
                        onChange={(e) => setForm({ ...form, confirm: e.target.value })}
                        className={INPUT}
                      />
                    </div>
                    {mismatch && (
                      <p className="flex items-center gap-1 text-xs text-red-400 mt-1.5">
                        <AlertCircle size={12} /> Passwords don't match
                      </p>
                    )}
                  </div>
                )}

                {isLogin && (
                  <div className="flex items-center justify-between">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={rememberMe}
                        onChange={(e) => setRememberMe(e.target.checked)}
                        className="w-4 h-4 rounded border-white/20 bg-white/5 accent-red-500"
                      />
                      <span className="text-sm text-neutral-400">Keep me signed in for 30 days</span>
                    </label>
                    <button
                      type="button"
                      onClick={() => switchView("forgot")}
                      className="text-sm text-red-400 hover:text-red-300 transition-colors"
                    >
                      Forgot password?
                    </button>
                  </div>
                )}

                {error && (
                  <p role="alert" className="flex items-start gap-1.5 text-sm text-red-400">
                    <AlertCircle size={14} className="shrink-0 mt-0.5" /> {error}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={busy || mismatch || (!isLogin && (signupClosed || noAccounts))}
                  className="w-full py-3 rounded-xl gradient-bg text-white font-semibold hover:opacity-90 transition-opacity disabled:opacity-40 flex items-center justify-center gap-2"
                >
                  {busy && <Spinner size={16} />}
                  {isLogin ? "Sign in" : "Create account"}
                </button>
              </form>

              <p className="text-center text-sm text-neutral-400 mt-5">
                {isLogin ? "Don't have an account?" : "Already have an account?"}{" "}
                <button
                  onClick={() => switchView(isLogin ? "register" : "login")}
                  className="text-red-400 hover:text-red-300 transition-colors font-medium"
                >
                  {isLogin ? "Sign up" : "Sign in"}
                </button>
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="flex gap-2.5 p-3 mb-4 rounded-xl border border-yellow-500/25 bg-yellow-500/8 text-left">
      <Info size={14} className="text-yellow-400 shrink-0 mt-0.5" />
      <p className="text-xs text-yellow-200/90 leading-relaxed">{children}</p>
    </div>
  );
}
