import { useState } from "react";
import LandingPage from "./components/landing/LandingPage";
import AuthPage from "./components/auth/AuthPage";
import UserDashboard from "./components/user/UserDashboard";
import AdminDashboard from "./components/admin/AdminDashboard";
import { session } from "./lib/settings";

type Page = "landing" | "login" | "admin-login" | "register" | "user-dashboard" | "admin-dashboard";

function startPage(): Page {
  const current = session.get();
  if (!current) return "landing";
  return current.role === "admin" ? "admin-dashboard" : "user-dashboard";
}

export default function App() {
  const [page, setPage] = useState<Page>(startPage);

  function navigate(dest: string) {
    setPage(dest as Page);
  }

  if (page === "landing") return <LandingPage onNavigate={navigate} />;
  if (page === "login") return <AuthPage mode="login" onNavigate={navigate} />;
  if (page === "admin-login") return <AuthPage mode="login" initialRole="admin" onNavigate={navigate} />;
  if (page === "register") return <AuthPage mode="register" onNavigate={navigate} />;
  if (page === "user-dashboard") return <UserDashboard onNavigate={navigate} />;
  if (page === "admin-dashboard") return <AdminDashboard onNavigate={navigate} />;

  return <LandingPage onNavigate={navigate} />;
}
