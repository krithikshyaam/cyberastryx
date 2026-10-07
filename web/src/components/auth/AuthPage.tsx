import logo from "../../imports/logo.jpeg";
import { useState, type FormEvent } from "react";
import { Eye, EyeOff, ArrowLeft, Mail, Lock, User, AlertCircle, Info } from "lucide-react";
import { session } from "../../lib/settings";

interface AuthPageProps {
  mode: "login" | "register";
  initialRole?: "user" | "admin";
  onNavigate: (page: string) => void;
}

export default function AuthPage({ mode, initialRole = "user", onNavigate }: AuthPageProps) {
  const [view, setView] = useState<"login" | "register" | "forgot">(mode);
  const [role, setRole] = useState<"user" | "admin">(initialRole);
  const [showPw, setShowPw] = useState(false);
  const [rememberMe, setRememberMe] = useState(false);
  const [form, setForm] = useState({ name: "", email: "", password: "", confirm: "" });
  const [step, setStep] = useState<"form" | "2fa">("form");
  const [twoFaCode, setTwoFaCode] = useState(["", "", "", "", "", ""]);
  const [resetNote, setResetNote] = useState(false);

  const isLogin = view === "login";
  const isForgot = view === "forgot";

  // There is no account backend: nothing is checked against a server, and no
  // password is stored or sent anywhere. Signing in only records the name and
  // email typed here, in this browser, so the dashboard can show them.
  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (isLogin) {
      setStep("2fa");
    } else {
      if (form.password !== form.confirm) return;
      session.start(form.name, form.email, "user");
      onNavigate("user-dashboard");
    }
  }

  function handle2fa(e: FormEvent) {
    e.preventDefault();
    session.start(form.name, form.email, role);
    onNavigate(role === "admin" ? "admin-dashboard" : "user-dashboard");
  }

  function handleTwoFaInput(i: number, val: string) {
    if (val.length > 1) return;
    const next = [...twoFaCode];
    next[i] = val;
    setTwoFaCode(next);
    if (val && i < 5) {
      const el = document.getElementById(`otp-${i + 1}`);
      el?.focus();
    }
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

          {/* OTP 2FA screen */}
          {step === "2fa" ? (
            <div>
              <div className="text-center mb-8">
                <div className="w-14 h-14 rounded-2xl bg-red-500/10 border border-red-500/20 flex items-center justify-center mx-auto mb-4">
                  <Lock size={24} className="text-red-400" />
                </div>
                <h1 style={{ fontFamily: "Outfit, sans-serif" }} className="text-2xl font-700 text-white mb-2">
                  Two-factor authentication
                </h1>
                <p className="text-sm text-neutral-400">Enter the 6-digit code from your authenticator app</p>
              </div>

              <DemoNote>Two-factor sign-in is a design preview. Any code, or none, continues.</DemoNote>

              <form onSubmit={handle2fa}>
                <div className="flex gap-2 justify-center mb-6">
                  {twoFaCode.map((digit, i) => (
                    <input
                      key={i}
                      id={`otp-${i}`}
                      type="text"
                      inputMode="numeric"
                      maxLength={1}
                      value={digit}
                      onChange={(e) => handleTwoFaInput(i, e.target.value)}
                      className="w-11 h-12 text-center text-lg font-mono font-semibold bg-white/5 border border-white/10 rounded-lg text-white focus:outline-none focus:border-red-500 transition-colors"
                    />
                  ))}
                </div>

                <button
                  type="submit"
                  className="w-full py-3 rounded-xl gradient-bg text-white font-semibold hover:opacity-90 transition-opacity mb-4"
                >
                  Verify & continue
                </button>
                <button
                  type="button"
                  onClick={() => setStep("form")}
                  className="w-full text-sm text-neutral-400 hover:text-white transition-colors"
                >
                  Back
                </button>
              </form>
            </div>
          ) : isForgot ? (
            <div>
              <div className="text-center mb-8">
                <h1 style={{ fontFamily: "Outfit, sans-serif" }} className="text-2xl font-700 text-white mb-2">
                  Reset your password
                </h1>
                <p className="text-sm text-neutral-400">Enter your email and we'll send a reset link</p>
              </div>
              <div className="mb-4">
                <label className="block text-sm text-neutral-400 mb-1.5">Email address</label>
                <div className="relative">
                  <Mail size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                  <input
                    type="email"
                    placeholder="you@example.com"
                    className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors text-sm"
                  />
                </div>
              </div>
              <button onClick={() => setResetNote(true)} className="w-full py-3 rounded-xl gradient-bg text-white font-semibold hover:opacity-90 transition-opacity mb-4">
                Send reset link
              </button>
              {resetNote && (
                <DemoNote>No email was sent. Accounts are not connected to a server yet, so there is no password to reset.</DemoNote>
              )}
              <button onClick={() => setView("login")} className="w-full text-sm text-neutral-400 hover:text-white transition-colors">
                Back to sign in
              </button>
            </div>
          ) : (
            <div>
              <div className="text-center mb-6">
                <h1 style={{ fontFamily: "Outfit, sans-serif" }} className="text-2xl font-700 text-white mb-1.5">
                  {isLogin ? (role === "admin" ? "Admin sign in" : "Welcome back") : "Create your account"}
                </h1>
                <p className="text-sm text-neutral-400">
                  {isLogin
                    ? role === "admin"
                      ? "Use your provided admin credentials to continue"
                      : "Sign in to your Cyberastryx account"
                    : "Start protecting your inbox today"}
                </p>
              </div>

              {/* Role toggle */}
              {isLogin && (
                <div className="flex bg-white/5 rounded-xl p-1 mb-5">
                  <button
                    onClick={() => setRole("user")}
                    className={`flex-1 py-2 rounded-lg text-sm font-medium transition-all ${
                      role === "user" ? "bg-white/10 text-white" : "text-neutral-500"
                    }`}
                  >
                    User
                  </button>
                  <button
                    onClick={() => setRole("admin")}
                    className={`flex-1 py-2 rounded-lg text-sm font-medium transition-all ${
                      role === "admin" ? "bg-white/10 text-white" : "text-neutral-500"
                    }`}
                  >
                    Admin
                  </button>
                </div>
              )}

              {role !== "admin" && (
                <>
                  {/* Google */}
                  <button type="button" disabled title="Google sign-in is not connected yet" className="w-full flex items-center justify-center gap-2.5 py-3 rounded-xl border border-white/10 text-neutral-500 text-sm font-medium mb-4 cursor-not-allowed opacity-60">
                    <GoogleIcon />
                    Continue with Google
                  </button>

                  <div className="flex items-center gap-3 mb-4">
                    <div className="flex-1 h-px bg-white/8" />
                    <span className="text-xs text-neutral-600">or</span>
                    <div className="flex-1 h-px bg-white/8" />
                  </div>
                </>
              )}

              <DemoNote>
                Demo sign-in: accounts are not connected to a server yet. Any details work, and nothing you type
                here leaves this browser.
              </DemoNote>

              <form onSubmit={handleSubmit} className="space-y-4">
                {!isLogin && (
                  <div>
                    <label className="block text-sm text-neutral-400 mb-1.5">Full name</label>
                    <div className="relative">
                      <User size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                      <input
                        type="text"
                        placeholder="Anya Patel"
                        value={form.name}
                        onChange={(e) => setForm({ ...form, name: e.target.value })}
                        className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors text-sm"
                      />
                    </div>
                  </div>
                )}

                <div>
                  <label className="block text-sm text-neutral-400 mb-1.5">Email address</label>
                  <div className="relative">
                    <Mail size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                    <input
                      type="email"
                      placeholder={role === "admin" ? "admin@cyberastryx.io" : "you@example.com"}
                      value={form.email}
                      onChange={(e) => setForm({ ...form, email: e.target.value })}
                      className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors text-sm"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-sm text-neutral-400 mb-1.5">Password</label>
                  <div className="relative">
                    <Lock size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                    <input
                      type={showPw ? "text" : "password"}
                      placeholder="••••••••"
                      value={form.password}
                      onChange={(e) => setForm({ ...form, password: e.target.value })}
                      className="w-full pl-10 pr-12 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors text-sm"
                    />
                    <button
                      type="button"
                      onClick={() => setShowPw(!showPw)}
                      className="absolute right-3.5 top-1/2 -translate-y-1/2 text-neutral-500 hover:text-neutral-300"
                    >
                      {showPw ? <EyeOff size={16} /> : <Eye size={16} />}
                    </button>
                  </div>
                </div>

                {!isLogin && (
                  <div>
                    <label className="block text-sm text-neutral-400 mb-1.5">Confirm password</label>
                    <div className="relative">
                      <Lock size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-neutral-500" />
                      <input
                        type="password"
                        placeholder="••••••••"
                        value={form.confirm}
                        onChange={(e) => setForm({ ...form, confirm: e.target.value })}
                        className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-neutral-600 focus:outline-none focus:border-red-500 transition-colors text-sm"
                      />
                    </div>
                    {form.confirm && form.password !== form.confirm && (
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
                      <span className="text-sm text-neutral-400">Remember me</span>
                    </label>
                    <button
                      type="button"
                      onClick={() => setView("forgot")}
                      className="text-sm text-red-400 hover:text-red-300 transition-colors"
                    >
                      Forgot password?
                    </button>
                  </div>
                )}

                <button
                  type="submit"
                  className="w-full py-3 rounded-xl gradient-bg text-white font-semibold hover:opacity-90 transition-opacity"
                >
                  {isLogin ? "Sign in" : "Create account"}
                </button>
              </form>

              {role !== "admin" && (
                <p className="text-center text-sm text-neutral-400 mt-5">
                  {isLogin ? "Don't have an account?" : "Already have an account?"}{" "}
                  <button
                    onClick={() => setView(isLogin ? "register" : "login")}
                    className="text-red-400 hover:text-red-300 transition-colors font-medium"
                  >
                    {isLogin ? "Sign up" : "Sign in"}
                  </button>
                </p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function DemoNote({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex gap-2.5 p-3 mb-4 rounded-xl border border-yellow-500/25 bg-yellow-500/8 text-left">
      <Info size={14} className="text-yellow-400 shrink-0 mt-0.5" />
      <p className="text-xs text-yellow-200/90 leading-relaxed">{children}</p>
    </div>
  );
}

function GoogleIcon() {
  return (
    <svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" fill="#4285F4"/><path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/><path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l3.66-2.84z" fill="#FBBC05"/><path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/></svg>
  );
}
