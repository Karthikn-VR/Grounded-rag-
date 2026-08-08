# database — SQLite persistence (chat sessions + messages)

The only relational persistence in the project, and deliberately minimal. It
uses **stdlib `sqlite3`, no ORM** (no SQLAlchemy), holding one persistent
connection per `Database` instance. Its scope is narrow on purpose: it stores
**chat sessions and messages only** — document chunks live in the vector store,
which remains the source of truth for what is searchable.

## Files

### `__init__.py` — package surface
- **Use:** re-exports `Database`, `StoredMessage`, `StoredSession` and
  documents the split (SQLite for chat state, vector store for chunks).
- **Why it's here:** stable import surface + architectural note.
- **If missing:** `from app.database import Database` breaks.
- **What it contributes:** the public API of the persistence layer.

### `connection.py` — `Database`
- **Use:** owns the SQLite connection and schema; exposes per-table CRUD with
  dict rows.
- **Why it's here:** chat memory (and anything else needing relational state)
  must share one reliable connection. The stdlib choice keeps the dependency
  surface tiny and the code transparent.
- **If missing:** sessions and messages cannot be stored — multi-turn chat
  loses all state, and `ChatMemory`/`ChatService` fail to construct.
- **What it contributes:** a safe, single-connection data access layer. Key
  correctness properties are encoded here:
  - **One persistent connection** (opened lazily, `check_same_thread=False`) —
    SQLite `:memory:` is *per-connection*, so a fresh connect per op would be an
    empty DB every time.
  - **WAL + busy_timeout** for file-backed DBs (concurrent readers + writers).
  - Every public method wraps a transaction with `with conn:`.
- **How it works:** `Database(settings, logger, *, path=None)`; lazy connection,
  `init_schema()` runs the `CREATE TABLE IF NOT EXISTS` statements. FastAPI
  async routes run in a threadpool, so the design never assumes single-threaded
  access to the connection.

### `models.py` — schema + row types
- **Use:** the table definitions (sessions, messages), `now_utc()`, and the
  `StoredSession` / `StoredMessage` dataclasses.
- **Why it's here:** schema and row shapes belong in one place so `connection.py`
  and `chat/memory.py` don't each hardcode column lists.
- **If missing:** schema is undefined; inserts/queries lose their row contract.
- **What it contributes:** the typed shape of the persistence layer and a
  stable timestamp source (`now_utc`).
- **How it works:** pure definitions — SQL DDL constants + `@dataclass` row
  types constructed from query results.
