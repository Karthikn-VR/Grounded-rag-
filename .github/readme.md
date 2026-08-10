# ⚡ Production RAG Platform

> A production-grade, **framework-free** Retrieval-Augmented Generation (RAG) platform built with FastAPI, React (Vite), ChromaDB, and OmniRouter.

[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0%2B-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.3-61DAFB.svg?style=flat&logo=react)](https://react.dev)
[![Python](https://img.shields.io/badge/Python-3.11%2B%20%7C%203.14-3776AB.svg?style=flat&logo=python)](https://www.python.org)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ED.svg?style=flat&logo=docker)](https://www.docker.com)
[![Tests](https://img.shields.io/badge/Tests-297%20passing-brightgreen.svg?style=flat)](#-testing--quality-assurance)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Overview

**Production RAG** is a fully custom, end-to-end RAG architecture designed without heavy orchestration abstractions like LangChain or LlamaIndex. Every component—from document parsing and recursive chunking to hybrid Reciprocal Rank Fusion (RRF), cross-encoder reranking, SSE chat streaming, guardrails, and evaluation metrics—is hand-rolled and transparent.

### Why Framework-Free?
* **Zero Black-Box Abstractions**: Full control over token budgeting, context building, prompt construction, and vector search strategies.
* **Instant Boot & Ultra-Fast Testing**: Heavy ML dependencies (`torch`, `sentence-transformers`) are **lazily loaded**. The entire **297-test suite runs in seconds** on standard hardware without downloading massive model weights.
* **Production Preparedness**: Built with structured logging (`structlog`), standard PBKDF2 password hashing + JWT authentication, input/output guardrails, and comprehensive benchmark reporting.

---

## ✨ Features

### 📄 Ingestion & Processing
* **Multi-Format Document Parsing**: Native extraction support for PDF, Markdown (`.md`), Plain Text (`.txt`), and Word Documents (`.docx`).
* **Structure-Aware Recursive Chunking**: Intelligent chunking respecting paragraph boundaries, headers, and document page markers.
* **Background Pipeline**: Non-blocking document indexing with metadata preservation (file name, page number, section heading).

### 🔍 Retrieval & Reranking
* **Multi-Strategy Retrieval**:
  * **Semantic Search**: Dense vector retrieval powered by `BAAI/bge-small-en-v1.5` embeddings & ChromaDB vector store.
  * **Lexical Search**: BM25 keyword matching with customizable parameters ($k_1$, $b$).
  * **Hybrid Fusion**: Reciprocal Rank Fusion (RRF) combining dense semantic and sparse lexical scores seamlessly.
* **Cross-Encoder Reranking**: Final-stage document re-scoring using `BAAI/bge-reranker-base` to maximize context relevance.

### 💬 Chat, LLM & Guardrails
* **Context Budget Packing**: Automatic context length management fitting target token limits with sliding multi-turn history.
* **Streaming Responses**: Real-time Server-Sent Events (SSE) token streaming for responsive chat user experiences.
* **Inline Citations**: Automatic source attribution (`[1]`, `[2]`) mapped directly to document name, page, and section.
* **Dual-Tier Guardrails**: Input validation against prompt injection/jailbreak attempts, and output validation for content safety.
* **Persisted Chat Memory**: Multi-turn sessions persisted in SQLite database.

### 📊 Evaluation & Benchmarking
* **Deterministic Metrics Engine**: Code-level evaluation for *Context Precision*, *Context Recall*, *Faithfulness*, and *Answer Relevancy*.
* **RAGAS Integration**: Optional integration with RAGAS for deep LLM-as-a-judge evaluation.
* **Benchmark Generator**: Generates JSON & Markdown benchmark reports with execution timings and score distributions.

### 🛡️ Security & Operations
* **Auth**: Secure JWT bearer tokens using standard PBKDF2 password hashing (600,000 iterations).
* **Docker Ready**: Multi-stage Dockerfiles and `docker-compose.yml` for single-command stack setup.
* **CI/CD**: Automated GitHub Actions running backend tests, linting, frontend builds, and evaluation suites.

---

## 🏗️ Architecture

```
[ Upload Document ] 
       │
       ▼
 [ Ingestion Pipeline ] ──► Parser ──► Cleaner ──► Recursive Chunker ──► Vector Store (ChromaDB)
                                                                               │
[ User Query ]                                                                 │
       │                                                                       │
       ▼                                                                       ▼
[ Guardrails Check ] ──► [ Hybrid Retrieval: Semantic + BM25 ] ──► [ RRF Fusion & Rerank ]
       │                                                                       │
       └───────────────────────────── Context Window ◄─────────────────────────┘
                                           │
                                           ▼
                                [ LLM Generator ]
                                           │
                                           ▼
                             [ SSE Stream + Citations ]
```

---

## 🛠️ Tech Stack

| Domain | Technology | Description |
| :--- | :--- | :--- |
| **Backend** | Python 3.11+ / 3.14, FastAPI, Pydantic v2 | High-performance async API with Dependency Injection |
| **Frontend** | React 18, Vite, Axios, React Router v6 | Fast Single Page Application (SPA) |
| **Vector Database**| ChromaDB | Local / containerized vector storage with Cosine distance |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | Dense vector embedding model (384 dimensions) |
| **Reranker** | `BAAI/bge-reranker-base` | Cross-encoder relevance reranking model |
| **LLM Provider** | OmniRouter (OpenAI Compatible) | High-throughput LLM integration (default: `qwen3-coder`) |
| **Database** | SQLite, Standard Library `sqlite3` | Persisted chat history, document tracking |
| **Logging & Ops** | Structlog, Docker Compose, GitHub Actions | Structured JSON/Console logging, CI automation |

---

## 📁 Repository Structure

```
Production-Rag/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI router endpoints & DI container
│   │   ├── auth/           # JWT authentication service & password hashing
│   │   ├── chat/           # Chat service, memory, citations, & guardrails
│   │   ├── config/         # App settings (pydantic-settings) & logging
│   │   ├── core/           # Embeddings, LLM client, prompt templates, exception handlers
│   │   ├── database/       # SQLite connection manager & session store
│   │   ├── evaluation/     # Metrics calculator, RAGAS wrapper, benchmark suite
│   │   ├── ingestion/      # Multi-format loaders, clean, chunker & pipeline
│   │   ├── models/         # Pydantic domain schemas & request models
│   │   ├── retrieval/      # Semantic, BM25, Hybrid RRF, and Reranking engines
│   │   └── vectorstore/    # ChromaDB integration & abstract interfaces
│   └── tests/              # 297 unit & integration tests across all modules
├── frontend/               # React SPA UI (Auth, Chat, Search, Document Management)
├── docs/                   # In-depth architectural & operational documentation
│   ├── api.md
│   ├── architecture.md
│   ├── deployment.md
│   ├── evaluation.md
│   └── retrieval.md
├── docker-compose.yml      # Orchestration for containerized backend + frontend
├── .env.example            # Environment configuration template
└── README.md
```

---

## 🚀 Quickstart

### Option 1: Docker Compose (Recommended)

The easiest way to run the entire application stack is with Docker Compose:

1. **Clone the repository & copy configuration**:
   ```bash
   git clone https://github.com/Karthikn-VR/Grounded-rag-.git
   cd Grounded-rag-
   cp .env.example .env
   ```

2. **Configure your LLM credentials** in `.env`:
   ```env
   LLM_API_KEY=your_api_key_here
   LLM_BASE_URL=https://your-omnirouter-endpoint/v1
   ```

3. **Start the containers**:
   ```bash
   docker compose up --build
   ```

4. **Access the application**:
   * **Frontend UI**: [http://localhost:3000](http://localhost:3000)
   * **Backend API Docs**: [http://localhost:8000/api/v1/docs](http://localhost:8000/api/v1/docs)
   * **Default Credentials**: Username: `admin` | Password: `admin` (or custom values set in `.env`)

---

### Option 2: Local Development Setup

#### Backend Setup

1. **Navigate to the backend directory and create a virtual environment**:
   ```bash
   cd backend
   python -m venv .venv
   
   # Activate virtual environment
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   * **Lightweight / Development** (Runs tests & API without 2GB PyTorch download):
     ```bash
     pip install -r requirements-dev.txt
     ```
   * **Full Runtime** (Required for real local embedding generation and reranking):
     ```bash
     pip install -r requirements.txt
     ```

3. **Run the API server**:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

#### Frontend Setup

1. **Navigate to the frontend directory**:
   ```bash
   cd frontend
   npm install
   ```

2. **Start the development server**:
   ```bash
   npm run dev
   ```
   The development server runs at [http://localhost:5173](http://localhost:5173) and automatically proxies API calls `/api/v1/*` to the backend.

---

## ⚙️ Configuration Reference

All settings are managed via `.env` and loaded securely through `app/config/settings.py`. Key settings include:

| Category | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| **Server** | `APP_ENV` | `development` | Environment (`development` / `production`) |
| | `CORS_ORIGINS` | `http://localhost:3000,...` | Allowed CORS origins |
| **LLM** | `LLM_PROVIDER` | `omnirouter` | Provider engine |
| | `LLM_MODEL` | `qwen3-coder` | Target LLM model name |
| | `LLM_BASE_URL` | `https://.../v1` | OpenAI-compatible endpoint URL |
| **Embeddings**| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | HuggingFace embedding model |
| | `EMBEDDING_DIM` | `384` | Embedding dimensionality |
| **Retrieval** | `RETRIEVAL_MODE` | `semantic` | Strategy (`semantic` / `bm25` / `hybrid` / `rerank`) |
| | `RRF_K` | `60` | Constant k for Reciprocal Rank Fusion |
| | `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder reranker model |
| **Chunking** | `CHUNK_SIZE` | `512` | Token chunk limit |
| | `CHUNK_OVERLAP` | `100` | Token overlap between adjacent chunks |
| **Security** | `AUTH_USERNAME` | `admin` | Admin username |
| | `AUTH_PASSWORD` | `admin` | Admin password |

---

## 🧪 Testing & Quality Assurance

The codebase includes an extensive suite of **297 tests** covering all modules:

```bash
cd backend

# Run the complete test suite
pytest

# Run tests with coverage summary
pytest --cov=app tests/

# Run lint checks with Ruff
ruff check app tests
```

---

## 📈 Evaluation & Benchmarking

To measure retrieval accuracy and response generation quality, execute the offline evaluation runner:

```bash
cd backend
pytest tests/test_evaluation.py
```

Benchmark outputs are exported to `./data/evaluation/` including detailed breakdowns for Context Precision, Context Recall, Faithfulness, and Answer Relevancy.

---

## 📚 Deep-Dive Documentation

For detailed technical guides and component deep-dives, consult the [`docs/`](docs/) directory:

* 🏗️ **[Architecture Overview](docs/architecture.md)** — Dependency injection container, lazy loading design, module architecture.
* 🔌 **[API Specification](docs/api.md)** — Comprehensive REST API routes, schemas, and authentication flow.
* 🔎 **[Retrieval Mechanics](docs/retrieval.md)** — Deep dive into BM25, Chroma dense vector search, RRF fusion, and Cross-Encoder reranking.
* 📊 **[Evaluation Framework](docs/evaluation.md)** — Explanation of evaluation metrics formulas and benchmark harness.
* 🚀 **[Deployment & Production](docs/deployment.md)** — Production setup, Docker deployment, CI/CD pipeline, and monitoring.

---

## 📄 License

This project is open-source and released under the **[MIT License](LICENSE)**.

