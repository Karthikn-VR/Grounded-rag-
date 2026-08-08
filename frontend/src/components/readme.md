# src/components — shared UI components

Reusable, page-independent UI pieces. None of them know about routing details
beyond what's passed in — they render, gate, and navigate.

## Files

### `Navbar.jsx` — `Navbar`
- **Use:** the top navigation bar (brand + links to Chat / Search / Upload /
  Documents + logout), shown only when logged in.
- **Why it's here:** consistent navigation across pages.
- **If missing:** no way to move between pages or log out.
- **What it contributes:** the app shell's navigation + logout affordance.
- **How it works:** uses `useAuth()` for the logout handler and
  `NavLink`/`Link` for routes; hidden by `App.jsx` unless a token exists.

### `ProtectedRoute.jsx` — `ProtectedRoute`
- **Use:** route guard: if there's no token, redirect to `/login`; otherwise
  render the children.
- **Why it's here:** client-side mirror of the backend's `get_current_user`
  dependency — a belt-and-suspenders guard on top of the API's 401s.
- **If missing:** protected pages render without a token and every API call
  401s (still redirected, but with a broken flash of UI).
- **What it contributes:** the client-side auth gate.
- **How it works:** `useAuth()` + `<Navigate to="/login" replace />` when
  `token` is falsy.

### `Citations.jsx` — `Citations`
- **Use:** renders the citation list of a chat answer — each citation shows its
  source (`name, p.N, §Section`), a snippet, and its `[n]` index.
- **Why it's here:** grounding/verifiability is the whole point of RAG; the UI
  must surface sources next to the answer.
- **If missing:** answers appear with no evidence attached — the core RAG value
  is invisible to the user.
- **What it contributes:** the visual proof layer of every answer.
- **How it works:** maps the `citations` array from `RAGResponse` into cards;
  clickable/expandable per citation.
