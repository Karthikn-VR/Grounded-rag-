import { createContext, useCallback, useContext, useMemo, useState } from "react";
import { login as apiLogin } from "../api/auth";

const AuthContext = createContext(null);

const TOKEN_KEY = "token";
const USERNAME_KEY = "username";

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY));
  const [username, setUsername] = useState(() => localStorage.getItem(USERNAME_KEY));

  const login = useCallback(async (name, password) => {
    const result = await apiLogin(name, password);
    localStorage.setItem(TOKEN_KEY, result.access_token);
    localStorage.setItem(USERNAME_KEY, result.username);
    setToken(result.access_token);
    setUsername(result.username);
    return result;
  }, []);

  const logout = useCallback(() => {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USERNAME_KEY);
    setToken(null);
    setUsername(null);
  }, []);

  const value = useMemo(
    () => ({ token, username, login, logout }),
    [token, username, login, logout]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used within an AuthProvider");
  return ctx;
}
