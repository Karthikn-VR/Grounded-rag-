# workflows — CI/CD pipelines

Two GitHub Actions workflows. The philosophy: **CI must be fast and not require
torch** (tests use fake models), and **deploy is manual and conservative**
(validate before building).

## Files

### `ci.yml` — continuous integration
- **Use:** runs on push/PR to `main` with three parallel jobs.
- **Why it's here:** every change must be lint-clean, tested, and buildable
  before it can be merged — this is the repo's quality gate.
- **If missing:** nothing checks a push/PR; regressions ship silently.
- **What it contributes:** the safety net for the whole codebase.
- **How it works:**
  - **backend-tests** — `setup-python`, `pip install -r requirements-dev.txt`
    (the *light* subset: no torch/ragas), then `ruff check app tests`, `pytest
    -q` (the full 297-test suite), and a `create_app()` boot check.
  - **frontend-build** — `setup-node`, `npm ci`, `npm run build` (proves the
    SPA compiles).
  - **rag-eval** — runs `tests/test_evaluation.py` (the 28 offline eval tests)
    to prove the evaluation suite is green independently.

### `deploy.yml` — manual deployment pipeline
- **Use:** manual trigger (`workflow_dispatch`) that validates compose config
  and builds the production backend image; real CD hooks slot in where the
  placeholder step is.
- **Why it's here:** deployment is a human decision — no auto-deploys. Keeping
  it manual matches the conservative portfolio posture.
- **If missing:** no defined path from "merged" to "running in production".
- **What it contributes:** the deployment runway: `docker compose config -q`
  (syntax validation) → `docker compose build backend` (builds the heavy image
  with torch) → a clearly-marked spot to add push/ssh/terraform CD.
- **How it works:** a single `deploy` job on a `workflow_dispatch` event using
  GitHub's compose/actions.
