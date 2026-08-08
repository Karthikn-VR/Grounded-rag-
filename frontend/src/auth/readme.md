# src/auth — client-side authentication state

React context that holds the logged-in user's token + username and exposes
`login` / `logout`, plus the `useAuth()` hook. It is the single source of truth
for "am I logged in" on the client.

## Files

### `AuthContext.jsx` — `AuthProvider` + `useAuth`
- **Use:** `AuthProvider` wraps the app, reads the persisted token/username from
  `localStorage`, and provides `{ token, username, login, logout }` to any
  consumer via `useAuth()`.
- **Why it's here:** navigation gating (`ProtectedRoute`, `Navbar`), the Login
  page, and the API layer all need shared auth state; Context is the idiomatic
  React answer without adding a state library.
- **If missing:** `useAuth()` has nowhere to resolve — `ProtectedRoute`,
  `Navbar`, and `Login` all crash, and the whole SPA is unusable.
- **What it contributes:** the auth boundary on the client: token lifecycle
  (login persists it, logout clears it) and the reactive "logged in?" signal
  that drives routing.
- **How it works:** `createContext` + a provider component that keeps
  `{token, username}` in state seeded from `localStorage`; `login()` calls the
  auth API then persists + sets state; `logout()` clears both. `useAuth()`
  throws if used outside the provider.
