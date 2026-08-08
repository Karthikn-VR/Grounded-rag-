# Deployment

## Docker Compose

`docker compose up --build` builds two images:

- **backend** — `python:3.14-slim`, installs the full `requirements.txt`
  (torch included — this image is heavy by design), runs uvicorn on `:8000`.
- **frontend** — multi-stage: Vite build on `node:20-alpine`, served by nginx
  with `/api/` proxied to `backend:8000`.

The backend exposes a `/api/v1/health` liveness probe; compose uses it as a
healthcheck and the frontend waits for `service_healthy`.

### Volumes

```yaml
- ./chroma_db:/app/chroma_db   # vector store persistence
- ./data:/app/data             # uploads, SQLite DB, evaluation reports
```

These directories are gitignored — data survives container rebuilds.

### Environment

Compose reads the repository-root `.env` (`env_file: .env`). Copy
`.env.example` and fill in real values, especially:

- `LLM_API_KEY` / `LLM_BASE_URL` — the OpenAI-compatible (OmniRouter) endpoint.
- `AUTH_USERNAME` / `AUTH_PASSWORD` — login for the frontend.
- `SECRET_KEY` — JWT signing key.

## CI/CD (`/.github/workflows`)

- **`ci.yml`** — on push/PR to `main`:
  - `backend-tests`: install `requirements-dev.txt` (light — skips torch), run
    `ruff check app tests`, run the full pytest suite, boot-check `create_app()`.
  - `frontend-build`: `npm ci` + `npm run build`.
  - `rag-eval`: run the offline evaluation suite (`tests/test_evaluation.py`).
- **`deploy.yml`** — manual (`workflow_dispatch`): validates compose config and
  builds the backend image; real CD hooks (push/ssh/terraform) slot in where the
  placeholder step is.

## Local production-like run

```bash
cp .env.example .env
docker compose up --build
curl http://localhost:8000/api/v1/health
```

## Git hygiene

- `pre-commit` runs ruff (strict) + whitespace/YAML/JSON checks on every commit.
  Install once: `pre-commit install`.
- `.env`, `data/`, `chroma_db/`, `.venv/`, `node_modules/`, `dist/` are
  gitignored. The only environment file committed is `.env.example`.
