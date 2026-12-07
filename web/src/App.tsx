import { useEffect, useState } from "react";
import LandingPage from "./components/landing/LandingPage";
import AuthPage from "./components/auth/AuthPage";
import UserDashboard from "./components/user/UserDashboard";
import AdminDashboard from "./components/admin/AdminDashboard";
import { api } from "./lib/api";
import { session } from "./lib/settings";

type Page = "landing" | "login" | "admin-login" | "register" | "user-dashboard" | "admin-dashboard";

function startPage(): Page {
  const current = session.get();
  if (!current) return "landing";
  // Back from Google's Gmail sign-in: the Inbox Scanner shows how it went.
  if (new URLSearchParams(window.location.search).has("gmail")) return "user-dashboard";
  return current.user.role === "admin" ? "admin-dashboard" : "user-dashboard";
}

export default function App() {
  const [page, setPage] = useState<Page>(startPage);
  const current = session.use();

  // Refresh the saved account from the API: a role change or a deactivation
  // made by an admin since the last visit takes effect here. A 401 ends the
  // session inside the request; an unreachable API keeps it until it answers.
  useEffect(() => {
    if (session.get()) api.me().then(session.setUser).catch(() => {});
  }, []);

  function navigate(dest: string) {
    setPage(dest as Page);
  }

  if (page === "landing") return <LandingPage onNavigate={navigate} />;
  if (page === "login") return <AuthPage mode="login" onNavigate={navigate} />;
  if (page === "admin-login") return <AuthPage mode="login" initialRole="admin" onNavigate={navigate} />;
  if (page === "register") return <AuthPage mode="register" onNavigate={navigate} />;

  // The dashboards need a signed-in account. The API enforces what each role
  // may do; this only decides which console to show.
  if (!current) return <AuthPage mode="login" onNavigate={navigate} />;
  if (page === "admin-dashboard" && current.user.role === "admin") return <AdminDashboard onNavigate={navigate} />;
  return <UserDashboard onNavigate={navigate} />;
}
