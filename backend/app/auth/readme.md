# auth — JWT issuance/verification and the account service

Everything needed to authenticate users: password hashing + JWT primitives
live in `app/core/security.py`; the account/service logic lives here. The
separation is deliberate — `core/security.py` is pure stateless crypto,
`auth/service.py` is the stateful orchestration (seeding the user, constant-time
login, token lifecycle).

## Files

### `__init__.py` — package surface
- **Use:** re-exports `AuthService` as the package's public API.
- **Why it's here:** lets consumers import `from app.auth import AuthService`.
- **If missing:** imports break.
- **What it contributes:** a stable public surface.

### `service.py` — `AuthService`
- **Use:** the account service: seeds the admin user, `authenticate(username,
  password)`, `issue_token(username)`, and `get_current_user` support via
  `decode_token`.
- **Why it's here:** auth needs orchestration — create the `users` table row if
  absent, verify credentials, mint/parse tokens — and that logic must live
  outside both the crypto primitives and the route handler.
- **If missing:** the `/auth/token` route and the `get_current_user`
  dependency (which protects every non-health route) fail. The whole API is
  open.
- **What it contributes:** the security boundary of the product: only
  `AuthService.authenticate()` decides "is this login valid", and only it
  decides what a token grants.
- **How it works:** constructor takes `(settings, logger, *, database=None,
  iterations=None)` — DI-shaped, injectable for tests. `__init__` computes a
  **dummy PBKDF2 hash once** so that an unknown-username login burns the same
  time as a wrong-password login (timing side-channel defence), then seeds the
  `users` row if absent. `authenticate` runs `verify_password` against the
  stored hash; `issue_token` calls `core/security.create_token`. Accepts
  injectable `iterations` so tests run with 1000 instead of the production
  default.
