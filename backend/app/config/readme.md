# config — settings, constants, structured logging

The configuration corner of the app. Everything is typed, described, and read
from `.env` via pydantic-settings — **no module ever reads `os.environ`
directly**. The `Settings` object is created once per process and injected
everywhere.

## Files

### `__init__.py` — package marker
Empty. Required for `app.config` to be importable.

### `settings.py` — `Settings` + `get_settings`
- **Use:** the single typed source of all configuration: API prefix, app
  environment, CORS, auth (secret key, username/password, PBKDF2 iterations,
  token TTL), database path, vector collection/distance, retrieval mode/top-k,
  BM25 params, rerank model/batch, context budget, LLM endpoint/model/key/
  temperature/retries, guardrail caps, upload limits, benchmark report dir.
- **Why it's here:** configuration is a cross-cutting concern every service
  depends on; centralising it (rather than scattering `os.getenv`) keeps it
  typed, documented, and testable.
- **If missing:** no service can construct; the app does not boot.
- **What it contributes:** the contract between `.env` and the code. Every
  phase's knobs land here with `Field(description=...)`, defaulting to values
  in `constants.py`.
- **How it works:** `pydantic-settings` `BaseSettings` — resolves fields from
  the repo-root `.env` (via `Path(__file__).resolve().parents[3]`), applies
  defaults, exposes `model_dump()` for logging config snapshots. `get_settings`
  is the cached accessor.

### `constants.py` — static constants
- **Use:** holds values that are not configuration: `APP_NAME`,
  `APP_DESCRIPTION`, `APP_VERSION`, defaults for every setting (`DEFAULT_TOP_K`,
  `DEFAULT_RRF_K`, `DEFAULT_HYBRID_CANDIDATES`, `SUPPORTED_EXTENSIONS`,
  `DEFAULT_BENCHMARK_REPORT_DIR`, …), and environment identifiers.
- **Why it's here:** keeps magic numbers out of code and out of settings;
  settings reference constants for their defaults so there is one source of truth.
- **If missing:** every setting default and every log/code reference breaks.
- **What it contributes:** named, documented defaults that make the config
  self-explanatory and tests deterministic.

### `logging.py` — `configure_logging`
- **Use:** sets up **structlog** (structured, key-value JSON-style logs) once
  per process.
- **Why it's here:** the build contract specifies structlog over stdlib
  `logging`; formatting/rendering decisions belong in one place.
- **If missing:** services call `structlog.get_logger(...)` against unconfigured
  defaults → unstructured, inconsistent output; the quiet-test fixture in
  `conftest.py` also breaks.
- **What it contributes:** machine-parseable, correlated logs (request
  lifecycle, phase boundaries, errors) that are the project's observability story.
- **How it works:** configures shared processors (timestamps, key-value
  renderer, level filtering from `settings.log_level`). Called from
  `create_app()` and from `tests/conftest.py`.
