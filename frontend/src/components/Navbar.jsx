import { NavLink } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";

const links = [
  { to: "/chat", label: "Chat" },
  { to: "/search", label: "Search" },
  { to: "/upload", label: "Upload" },
  { to: "/documents", label: "Documents" },
];

export default function Navbar() {
  const { username, logout } = useAuth();
  return (
    <header className="navbar">
      <span className="navbar-brand">Production RAG</span>
      <nav className="navbar-links">
        {links.map(({ to, label }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
          >
            {label}
          </NavLink>
        ))}
      </nav>
      <div className="navbar-user">
        {username && <span className="navbar-username">{username}</span>}
        <button type="button" className="btn btn-secondary" onClick={logout}>
          Log out
        </button>
      </div>
    </header>
  );
}
