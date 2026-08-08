# src — the SPA source

React application code, organised by concern:

- `api/` — axios client + endpoint modules + SSE reader
- `auth/` — auth context (token state, login/logout)
- `components/` — shared UI (navbar, protected route, citations)
- `pages/` — route pages (Login, Chat, Search, Upload, Documents)
- `App.jsx` — route table; `main.jsx` — mount; `index.css` — global styles

The layering rule: **pages** compose **components** and call **api** modules;
**api** is the only place axios/SSE live; auth state flows through
`AuthContext`.

## Files

### `main.jsx` — React entrypoint
- **Use:** mounts `<App />` into `#root` with React's `StrictMode`.
- **Why it's here:** the bootstrap every React app needs.
- **If missing:** nothing renders.
- **What it contributes:** the render root.
- **How it works:** `createRoot(...).render(<StrictMode><App /></StrictMode>)`.

### `App.jsx` — route table + shell
- **Use:** wraps everything in `AuthProvider`; renders the `Navbar` (when
  logged in) and the `Routes` table: `/login`, and `/chat`, `/search`,
  `/upload`, `/documents` each wrapped in `ProtectedRoute`; `/` and `*`
  redirect to `/chat`.
- **Why it's here:** navigation and the auth gate are app-level concerns.
- **If missing:** there are no routes — no page is reachable.
- **What it contributes:** the client-side navigation + route protection.
- **How it works:** `react-router-dom` `<Routes>`; `ProtectedRoute` bounces to
  `/login` when there's no token.

### `index.css` — global styles
- **Use:** the hand-rolled stylesheet (layout, cards, chat bubbles, tables,
  forms, responsive basics).
- **Why it's here:** a functional UI needs consistent styling without pulling in
  a UI framework.
- **If missing:** the app renders unstyled.
- **What it contributes:** the entire visual layer.
- **How it works:** plain CSS, class-driven, imported once in `main.jsx`.
