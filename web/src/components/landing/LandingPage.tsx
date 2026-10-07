import logo from "../../imports/logo.jpeg";
import { useState, useEffect } from "react";
import {
  Zap,
  Brain,
  BarChart3,
  Lock,
  CheckCircle,
  ArrowRight,
  Menu,
  X,
  ChevronDown,
  Globe,
  AlertTriangle,
  Mail,
} from "lucide-react";

interface LandingPageProps {
  onNavigate: (page: string) => void;
}

// Each link scrolls to the section with the matching id.
const NAV_LINKS = ["Features", "Pricing", "FAQ"];

function scrollToSection(name: string) {
  document.getElementById(name.toLowerCase())?.scrollIntoView({ behavior: "smooth" });
}

const STATS = [
  // Measured on the model's 8,831-email held-out test split.
  { value: "99.5%", label: "Test Accuracy" },
  { value: "0.9996", label: "ROC AUC" },
  { value: "58.8K", label: "Training Emails" },
  { value: "Local", label: "Runs on Your Machine" },
];

const FEATURES = [
  {
    icon: Brain,
    title: "BiLSTM Deep Learning Model",
    desc: "Trained on 58,868 real emails. Scores 99.5% on its held-out test set, with fine-tuned BERT as a second stage.",
    color: "from-red-500/20 to-red-600/10",
    border: "border-red-500/20",
  },
  {
    icon: Zap,
    title: "Real-Time Detection",
    desc: "Each email is scored in a fraction of a second, with a confidence, a risk score and the reasoning behind the verdict.",
    color: "from-rose-500/20 to-rose-600/10",
    border: "border-rose-500/20",
  },
  {
    icon: BarChart3,
    title: "Advanced Analytics",
    desc: "Trend lines, confidence distributions and model dashboards, drawn from the live prediction log.",
    color: "from-orange-500/20 to-orange-600/10",
    border: "border-orange-500/20",
  },
  {
    icon: Lock,
    title: "Gmail Automation",
    desc: "An n8n workflow archives spam as it arrives and scans your inbox on demand. Your mail never leaves your machine.",
    color: "from-emerald-500/20 to-emerald-600/10",
    border: "border-emerald-500/20",
  },
  {
    icon: Globe,
    title: "REST API Access",
    desc: "A FastAPI service with API-key auth, interactive OpenAPI docs and an OpenAI-compatible endpoint.",
    color: "from-orange-500/20 to-orange-600/10",
    border: "border-orange-500/20",
  },
  {
    icon: AlertTriangle,
    title: "Link & Image Checks",
    desc: "Checks URLs for brand impersonation and risky domains, and reads the text hidden inside images.",
    color: "from-red-500/20 to-red-600/10",
    border: "border-red-500/20",
  },
];

const PLANS = [
  {
    name: "Starter",
    price: "$0",
    period: "forever",
    desc: "For individuals and small teams",
    features: ["500 analyses/month", "Email paste & upload", "7-day history", "Basic analytics", "Community support"],
    cta: "Get started",
    highlight: false,
  },
  {
    name: "Pro",
    price: "$29",
    period: "/month",
    desc: "For growing teams that need more",
    features: ["Unlimited analyses", "API access (10k req/mo)", "90-day history", "Advanced analytics", "PDF/CSV reports", "Priority support", "Custom integrations"],
    cta: "Start free trial",
    highlight: true,
  },
  {
    name: "Enterprise",
    price: "Custom",
    period: "",
    desc: "For large organizations",
    features: ["Unlimited everything", "Dedicated model", "Custom retention", "SSO / SAML", "SLA 99.99%", "Dedicated CSM", "On-prem option"],
    cta: "Contact sales",
    highlight: false,
  },
];

const FAQS = [
  { q: "How accurate is the detection?", a: "99.5% on the 8,831-email held-out test split of its training corpus (F1 0.9955, ROC AUC 0.9996). Real inbox mail is harder: there the model's raw label over-flags legitimate email, so Gmail automation only acts on a much stricter rule and shows the rest as Suspicious." },
  { q: "Can I use my own email data for training?", a: "Yes. Corrections you submit are added to the corpus, and the model can be retrained on them from the admin console. You can also point training at your own dataset." },
  { q: "Is there an API?", a: "Yes. A REST API with interactive OpenAPI docs, API-key authentication and a monitoring dashboard." },
  { q: "How is my data handled?", a: "Everything runs on your own machine. The prediction log records scores and timings but never the text of an email." },
];

export default function LandingPage({ onNavigate }: LandingPageProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [activeEmailCard, setActiveEmailCard] = useState(0);
  const [openFaq, setOpenFaq] = useState<number | null>(null);
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const handle = () => setScrolled(window.scrollY > 40);
    window.addEventListener("scroll", handle);
    return () => window.removeEventListener("scroll", handle);
  }, []);

  useEffect(() => {
    const id = setInterval(() => setActiveEmailCard((p) => (p + 1) % 3), 2800);
    return () => clearInterval(id);
  }, []);

  const floatingEmails = [
    { label: "SPAM", from: "promo@deal-alert.net", subject: "🎁 You've been selected!", conf: "99.2%", color: "text-red-400 bg-red-500/10 border-red-500/20" },
    { label: "SAFE", from: "hr@techcorp.com", subject: "Q4 performance review", conf: "97.8%", color: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20" },
    { label: "SUSPICIOUS", from: "security@paypa1.com", subject: "Account suspended - verify now", conf: "94.1%", color: "text-yellow-400 bg-yellow-500/10 border-yellow-500/20" },
  ];

  return (
    <div className="min-h-screen bg-[#050505] text-[#f8fafc] overflow-x-hidden">
      {/* Ambient background */}
      <div className="fixed inset-0 pointer-events-none">
        <div className="absolute top-[-20%] left-[-10%] w-[700px] h-[700px] rounded-full bg-red-600/8 blur-[120px]" />
        <div className="absolute top-[10%] right-[-10%] w-[600px] h-[600px] rounded-full bg-rose-600/8 blur-[120px]" />
        <div className="absolute bottom-[20%] left-[30%] w-[500px] h-[500px] rounded-full bg-orange-600/6 blur-[100px]" />
      </div>

      {/* Nav */}
      <nav
        className={`fixed top-0 left-0 right-0 z-50 transition-all duration-300 ${
          scrolled ? "glass border-b border-white/5 py-3" : "py-5"
        }`}
      >
        <div className="max-w-7xl mx-auto px-6 flex items-center justify-between">
          <button onClick={() => onNavigate("landing")} className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-black ring-1 ring-red-500/30 overflow-hidden shrink-0"><img src={logo} alt="" className="w-full h-full object-cover scale-[1.6] object-[50%_58%]" /></div>
            <span style={{ fontFamily: "Outfit, sans-serif" }} className="text-lg font-700 tracking-tight">
              Cyber<span className="gradient-text">astryx</span>
            </span>
          </button>

          <div className="hidden md:flex items-center gap-8">
            {NAV_LINKS.map((l) => (
              <button key={l} onClick={() => scrollToSection(l)} className="text-sm text-neutral-400 hover:text-white transition-colors">
                {l}
              </button>
            ))}
            <button
              onClick={() => onNavigate("admin-login")}
              className="text-sm text-neutral-400 hover:text-white transition-colors"
            >
              Admin Login
            </button>
          </div>

          <div className="hidden md:flex items-center gap-3">
            <button
              onClick={() => onNavigate("login")}
              className="px-4 py-2 text-sm text-neutral-300 hover:text-white transition-colors"
            >
              Sign in
            </button>
            <button
              onClick={() => onNavigate("register")}
              className="px-4 py-2 text-sm font-medium rounded-lg gradient-bg text-white hover:opacity-90 transition-opacity"
            >
              Get started
            </button>
          </div>

          <button className="md:hidden text-neutral-400" onClick={() => setMenuOpen(!menuOpen)}>
            {menuOpen ? <X size={22} /> : <Menu size={22} />}
          </button>
        </div>

        {menuOpen && (
          <div className="md:hidden glass border-t border-white/5 px-6 py-4 flex flex-col gap-4">
            {NAV_LINKS.map((l) => (
              <button key={l} onClick={() => { setMenuOpen(false); scrollToSection(l); }} className="text-sm text-neutral-400 hover:text-white text-left transition-colors">
                {l}
              </button>
            ))}
            <button
              onClick={() => {
                setMenuOpen(false);
                onNavigate("admin-login");
              }}
              className="text-sm text-neutral-400 hover:text-white text-left transition-colors"
            >
              Admin Login
            </button>
            <div className="flex gap-3 pt-2 border-t border-white/5">
              <button onClick={() => onNavigate("login")} className="flex-1 py-2 text-sm border border-white/10 rounded-lg text-neutral-300">
                Sign in
              </button>
              <button onClick={() => onNavigate("register")} className="flex-1 py-2 text-sm rounded-lg gradient-bg text-white font-medium">
                Get started
              </button>
            </div>
          </div>
        )}
      </nav>

      {/* Hero */}
      <section className="relative min-h-screen flex items-center pt-24 pb-16">
        <div className="max-w-7xl mx-auto px-6 grid lg:grid-cols-2 gap-16 items-center">
          {/* Left */}
          <div>
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-red-500/30 bg-red-500/10 text-red-400 text-xs font-medium mb-6">
              <span className="w-1.5 h-1.5 rounded-full bg-red-400 animate-pulse" />
              AI-Powered Email Security
            </div>

            <h1 style={{ fontFamily: "Outfit, sans-serif" }} className="text-5xl lg:text-6xl font-800 leading-[1.08] tracking-tight mb-6">
              Protect Your Inbox<br />
              <span className="gradient-text">with AI</span>
            </h1>

            <p className="text-lg text-neutral-400 leading-relaxed mb-8 max-w-[480px]">
              Cyberastryx uses a BiLSTM deep-learning model to detect spam in your Gmail inbox, scoring{" "}
              <span className="text-white font-medium">99.5% on its held-out test set</span> and running entirely on your own machine.
            </p>

            <div className="flex flex-wrap gap-3 mb-12">
              <button
                onClick={() => onNavigate("register")}
                className="flex items-center gap-2 px-6 py-3 rounded-xl gradient-bg text-white font-semibold hover:opacity-90 transition-opacity glow-blue"
              >
                Start free — no card needed
                <ArrowRight size={16} />
              </button>
              <button
                onClick={() => onNavigate("login")}
                className="flex items-center gap-2 px-6 py-3 rounded-xl border border-white/10 text-neutral-300 hover:border-white/20 hover:text-white transition-all"
              >
                Live demo
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              {STATS.map((s) => (
                <div key={s.label} className="text-center">
                  <div style={{ fontFamily: "Outfit, sans-serif" }} className="text-2xl font-700 gradient-text">
                    {s.value}
                  </div>
                  <div className="text-xs text-neutral-500 mt-0.5">{s.label}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Right — animated visualization */}
          <div className="relative flex items-center justify-center">
            {/* Shield */}
            <div className="relative w-64 h-64 flex items-center justify-center">
              <div className="absolute inset-0 rounded-full border border-red-500/20 animate-ping" style={{ animationDuration: "3s" }} />
              <div className="absolute inset-4 h-full rounded-full border border-rose-500/15 animate-ping" style={{ animationDuration: "4s", animationDelay: "1s" }} />
              <div className="w-40 h-40 rounded-full bg-black overflow-hidden ring-1 ring-red-500/40 glow-blue">
                <img src={logo} alt="Cyberastryx" className="w-full h-[140px] object-cover" />
              </div>
            </div>

            {/* Floating email cards */}
            {floatingEmails.map((email, i) => (
              <div
                key={i}
                className={`absolute glass rounded-xl p-3 w-56 transition-all duration-700 ${
                  i === activeEmailCard ? "opacity-100 scale-100" : "opacity-0 scale-95"
                } ${i === 0 ? "top-4 right-0" : i === 1 ? "bottom-4 right-4" : "top-1/2 -left-4 -translate-y-1/2"}`}
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className={`text-[10px] font-700 px-2 py-0.5 rounded border ${email.color}`}>{email.label}</span>
                  <span className="text-[10px] font-mono text-neutral-500">{email.conf}</span>
                </div>
                <div className="flex items-center gap-2">
                  <Mail size={12} className="text-neutral-500 shrink-0" />
                  <div className="min-w-0">
                    <p className="text-[11px] text-neutral-400 truncate">{email.from}</p>
                    <p className="text-[11px] text-white truncate font-medium">{email.subject}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Features */}
      <section id="features" className="py-24 relative scroll-mt-16">
        <div className="max-w-7xl mx-auto px-6">
          <div className="text-center mb-16">
            <h2 style={{ fontFamily: "Outfit, sans-serif" }} className="text-4xl font-700 mb-4">
              Everything you need to stop threats
            </h2>
            <p className="text-neutral-400 max-w-xl mx-auto">
              From real-time classification to enterprise analytics — Cyberastryx covers your entire email threat surface.
            </p>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
            {FEATURES.map((f) => {
              const Icon = f.icon;
              return (
                <div
                  key={f.title}
                  className={`p-6 rounded-2xl bg-gradient-to-br ${f.color} border ${f.border} hover:scale-[1.02] transition-transform cursor-default`}
                >
                  <div className="w-10 h-10 rounded-lg bg-white/5 flex items-center justify-center mb-4">
                    <Icon size={20} className="text-white" />
                  </div>
                  <h3 className="font-semibold text-white mb-2">{f.title}</h3>
                  <p className="text-sm text-neutral-400 leading-relaxed">{f.desc}</p>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Pricing */}
      <section id="pricing" className="py-24 relative scroll-mt-16">
        <div className="max-w-7xl mx-auto px-6">
          <div className="text-center mb-16">
            <h2 style={{ fontFamily: "Outfit, sans-serif" }} className="text-4xl font-700 mb-4">
              Simple, transparent pricing
            </h2>
            <p className="text-neutral-400">Start free. Scale as you grow. No hidden fees.</p>
          </div>

          <div className="grid md:grid-cols-3 gap-6 max-w-5xl mx-auto">
            {PLANS.map((plan) => (
              <div
                key={plan.name}
                className={`relative p-7 rounded-2xl flex flex-col ${
                  plan.highlight
                    ? "gradient-bg glow-blue"
                    : "glass"
                }`}
              >
                {plan.highlight && (
                  <div className="absolute -top-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded-full bg-white text-black text-[11px] font-700">
                    Most popular
                  </div>
                )}
                <div className="mb-6">
                  <p className="text-sm font-medium text-neutral-300 mb-1">{plan.name}</p>
                  <div className="flex items-end gap-1 mb-1">
                    <span style={{ fontFamily: "Outfit, sans-serif" }} className="text-4xl font-800 text-white">
                      {plan.price}
                    </span>
                    <span className="text-neutral-400 mb-1">{plan.period}</span>
                  </div>
                  <p className="text-sm text-neutral-400">{plan.desc}</p>
                </div>

                <ul className="space-y-2.5 flex-1 mb-7">
                  {plan.features.map((f) => (
                    <li key={f} className="flex items-center gap-2.5 text-sm text-neutral-300">
                      <CheckCircle size={14} className={plan.highlight ? "text-white/80" : "text-red-400"} />
                      {f}
                    </li>
                  ))}
                </ul>

                <button
                  onClick={() => onNavigate("register")}
                  className={`w-full py-3 rounded-xl text-sm font-semibold transition-all ${
                    plan.highlight
                      ? "bg-white text-black hover:bg-white/90"
                      : "border border-white/10 text-white hover:bg-white/5"
                  }`}
                >
                  {plan.cta}
                </button>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* FAQ */}
      <section id="faq" className="py-24 relative scroll-mt-16">
        <div className="max-w-3xl mx-auto px-6">
          <h2 style={{ fontFamily: "Outfit, sans-serif" }} className="text-4xl font-700 text-center mb-12">
            Frequently asked questions
          </h2>
          <div className="space-y-3">
            {FAQS.map((faq, i) => (
              <div key={i} className="glass rounded-xl overflow-hidden">
                <button
                  className="w-full flex items-center justify-between p-5 text-left"
                  onClick={() => setOpenFaq(openFaq === i ? null : i)}
                >
                  <span className="font-medium text-white">{faq.q}</span>
                  <ChevronDown
                    size={16}
                    className={`text-neutral-400 transition-transform shrink-0 ml-4 ${openFaq === i ? "rotate-180" : ""}`}
                  />
                </button>
                {openFaq === i && (
                  <div className="px-5 pb-5 text-sm text-neutral-400 leading-relaxed">{faq.a}</div>
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="py-24 relative">
        <div className="max-w-3xl mx-auto px-6 text-center">
          <div className="glass-bright rounded-3xl p-12 border border-red-500/20">
            <h2 style={{ fontFamily: "Outfit, sans-serif" }} className="text-4xl font-700 mb-4">
              Start protecting your inbox today
            </h2>
            <p className="text-neutral-400 mb-8">
              Connect your Gmail, run the model locally, and see every verdict with the reasoning behind it.
            </p>
            <div className="flex flex-col sm:flex-row gap-3 justify-center">
              <button
                onClick={() => onNavigate("register")}
                className="px-8 py-3.5 rounded-xl gradient-bg text-white font-semibold hover:opacity-90 transition-opacity glow-blue"
              >
                Get started free
              </button>
              <button
                onClick={() => onNavigate("login")}
                className="px-8 py-3.5 rounded-xl border border-white/10 text-neutral-300 hover:text-white hover:border-white/20 transition-all"
              >
                Sign in to dashboard
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-white/5 py-12">
        <div className="max-w-7xl mx-auto px-6">
          <div className="flex flex-col md:flex-row items-center justify-between gap-6">
            <div className="flex items-center gap-2.5">
              <div className="w-7 h-7 rounded-lg bg-black ring-1 ring-red-500/30 overflow-hidden shrink-0"><img src={logo} alt="Cyberastryx" className="w-[200px] h-full object-cover scale-[1.6] object-[50%_58%]" /></div>
              <span style={{ fontFamily: "Outfit, sans-serif" }} className="font-700">
                Cyber<span className="gradient-text">astryx</span>
              </span>
            </div>
            <p className="text-xs text-neutral-600">© 2025 Cyberastryx. AI-powered email security.</p>
            <div className="flex gap-6 text-xs text-neutral-500">
              {["Privacy", "Terms", "Security", "Status"].map((l) => (
                <button key={l} className="hover:text-white transition-colors">
                  {l}
                </button>
              ))}
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
