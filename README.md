# Nirnay Speak

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Vite](https://img.shields.io/badge/React%2018%20%2B%20Vite-Frontend-61DAFB?logo=react&logoColor=111827)](https://react.dev/)
[![MongoDB 7](https://img.shields.io/badge/MongoDB-7-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](./docker-compose.yml)
[![Live Demo](https://img.shields.io/badge/Live%20App-Vercel-000000?logo=vercel&logoColor=white)](https://nirnay-speaks.vercel.app/)
[![API Docs](https://img.shields.io/badge/API%20Docs-Render-46E3B7?logo=render&logoColor=111827)](https://nirnay-speaks.onrender.com/docs)
[![Frontend Tests](https://img.shields.io/badge/Frontend%20Tests-16%2F16%20passing-22c55e)](#project-structure--testing)
[![Backend Suite](https://img.shields.io/badge/Backend%20Suite-69%20pytest%20tests-3b82f6)](#project-structure--testing)

Uncertainty-aware medical lab report interpretation and clinical safety RAG prototype built with **React + Vite**, **FastAPI**, **PyMuPDF + RapidOCR**, **FAISS**, and **MongoDB**.  
Designed around mandatory human-in-the-loop verification, curated evidence isolation, deterministic safety gates, and reproducible Stages 8A–8D benchmarking.

### Live Deployment

| Service | URL | Notes |
| :--- | :--- | :--- |
| **Live Web App (Vercel)** | https://nirnay-speaks.vercel.app/ | React 18 + Vite frontend with SPA rewrites (`frontend/vercel.json`) |
| **Live API & Swagger Docs (Render)** | https://nirnay-speaks.onrender.com/docs | Dockerized FastAPI backend backed by MongoDB Atlas |
| **Live Health Check** | https://nirnay-speaks.onrender.com/api/health | Service readiness & status probe |

> [!NOTE]
> The backend runs on Render's free tier and may take ~45–60 seconds to cold-start after 15 minutes of inactivity.

> [!IMPORTANT]
> **Research & Non-Clinical Disclaimer:** Nirnay Speak is an academic AI research prototype and **not a medical device**. It does not diagnose disease, prescribe treatment, or replace qualified clinical care. Do not upload real patient records.

---

## Screenshots & Visual Preview

### Workspace Home (`dashboard.png`)
Authenticated personal lab report workspace and quick-upload entry point with light/dark/system theme switching and saved report access.

![Nirnay Speak Workspace Home](docs/screenshots/dashboard.png)

### Human-in-the-Loop Extraction Review (`ocr.png`)
PyMuPDF / RapidOCR value extraction with preserved source transcripts, metadata filtering, ambiguity warnings, and mandatory user confirmation before clinical interpretation.

![Nirnay Speak Human-in-the-Loop Extraction Review](docs/screenshots/ocr.png)

### Report-Aware Interpretation & Chat (`reportChatbot.png`)
Safety-gated clinical explanation and interactive Q&A grounded in confirmed lab values and MedlinePlus citations, with explicit non-diagnostic guidance.

![Nirnay Speak Report-Aware Interpretation and Chat](docs/screenshots/reportChatbot.png)

---

## Architecture Overview

```mermaid
flowchart LR
    UI["React + Vite Client\n(frontend/, :5173)"] -->|"/api proxy + Bearer JWT"| API["Unified FastAPI API\n(backend/, :8000 / :8001 / :8002)"]
    API --> OCR["PyMuPDF + RapidOCR\n+ Human Confirmation Gate"]
    API --> RAG["FAISS Stage 6 MedlinePlus RAG\n(6 sources · 160 chunks)"]
    API --> LLM["Safety-Gated Groq LLM\n(openai/gpt-oss-120b)"]
    API --> DB["MongoDB 7 (mongo_data volume)\nusers · reports · interpretations\nsources · sourcechunks · claimevaluations"]
```

- **Strict Corpus Isolation:** Patient uploads (`backend/uploads/`) are isolated from curated NLM MedlinePlus medical references (`backend/knowledge_files/` and `backend/artifacts/rag_index/`).
- **Single-Service Backend:** All REST APIs, JWT auth, OCR, RAG, ML, LLM orchestration, and Stage 8A–8D evaluation logic run inside FastAPI (`backend/`).

---

## Core Capabilities

| Capability | Implementation Highlights |
| :--- | :--- |
| **Multi-modal Lab Report Ingestion** | Local `PyMuPDF` digital extraction with `RapidOCR (ONNX)` fallback, terminology normalization, preserved `originalValueText`, and a mandatory human value confirmation gate (`400 REPORT_VALUES_UNCONFIRMED` blocks unconfirmed AI interpretation). |
| **Grounded Medical RAG** | Heading-/sentence-aware chunking of 6 authoritative NLM MedlinePlus CBC pages indexed locally with `BAAI/bge-small-en-v1.5` + FAISS (`160` chunks), strictly isolated from raw patient uploads. |
| **Uncertainty & Safety-Gated LLM Reasoning** | Deterministic out-of-range flagging, abstention/uncertainty handling, untrusted-passage prompt framing, strict Pydantic JSON & citation-ID verification, claim-level auditing, staleness tracking (`labDataVersion`), and concurrency locking (`409 INTERPRETATION_IN_PROGRESS`). |
| **JWT Authentication & User-Scoped Workspaces** | Persistent MongoDB user accounts with Argon2 password hashing (`pwdlib`), `PyJWT` Bearer sessions, per-user report/interpretation scoping, and `user` / `researcher` / `admin` role guards. |
| **Reproducible Evaluation Suite** | Stages 5–8D pipeline with a 100-case synthetic benchmark (`A`–`P`), atomic claim-level auditing with human overrides, RAG-vs-No-RAG ablation, prompt-injection & secret-redaction checks, and JSON/CSV manifests. |

---

## Deployment & Quick Start

### Production Cloud Stack (Vercel + Render + MongoDB Atlas)

The live deployment runs as three managed services:
- **Frontend (`frontend/` on Vercel):** Root directory set to `frontend`, SPA rewrite via [frontend/vercel.json](./frontend/vercel.json), and `VITE_BACKEND_URL` pointing to `https://nirnay-speaks.onrender.com` (normalized automatically to `<origin>/api` in production builds).
- **Backend (`backend/` on Render Docker):** Built from [backend/Dockerfile](./backend/Dockerfile) with dynamic port binding (`${PORT:-8000}`), configured with `MONGODB_URI`, `JWT_SECRET_KEY`, `GROQ_API_KEY`, and `CORS_ORIGINS`.
- **Database (MongoDB Atlas):** Persistent cloud storage for `users`, `reports`, `interpretations`, `sources`, `sourcechunks`, and `claimevaluations`.

### Local Option A: Docker Compose (Recommended — 1 Command)

Starts `mongo` (`mongo:7` with persistent `mongo_data` volume), `backend` (`:8000`), and `frontend` (`:5173`):

```bash
git clone https://github.com/Ankityadav550/Nirnay-Speaks.git
cd Nirnay-Speaks

# Create backend/.env from template and set GROQ_API_KEY and a strong 64-char hex JWT_SECRET_KEY
cp backend/.env.example backend/.env
python -c "import secrets; print('JWT_SECRET_KEY=' + secrets.token_hex(32))"

# Build and start all services in detached mode
docker compose up --build -d
```

- **Frontend:** `http://localhost:5173`
- **Backend API Docs (Swagger):** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/api/health`

> [!TIP]
> To stop containers **without deleting registered users or saved reports**, run `docker compose down` (**do not** pass `-v`, which removes the `mongo_data` named volume).

### Local Option B: One-Click Windows Launcher (`.\start.ps1`)

Ensure MongoDB is running locally and `backend/.env` contains `GROQ_API_KEY` and `JWT_SECRET_KEY`, then run:

```powershell
.\start.ps1
```

`start.ps1` checks port `8000` (automatically falling back to `8001` → `8002` on Windows port conflicts), launches FastAPI with `--reload`, and starts Vite wired to the selected backend port via `VITE_BACKEND_URL`.

### Local Option C: Manual Local Development (2 Terminals)

**Terminal 1 — Backend (`backend/`):**
```bash
cd backend
pip install -r requirements.txt
# Copy .env.example to .env and set GROQ_API_KEY, JWT_SECRET_KEY, and MONGODB_URI
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Frontend (`frontend/`):**
```bash
cd frontend
npm install
npm run dev
```

*(If port `8000` is reserved on Windows, run FastAPI on `8001` and start Vite with `$env:VITE_BACKEND_URL="http://127.0.0.1:8001"; npm run dev`.)*

---

## Configuration & Environment Variables

Backend variables are loaded from [backend/.env.example](./backend/.env.example) → `backend/.env` (gitignored, mounted via `env_file: - ./backend/.env` in [docker-compose.yml](./docker-compose.yml)). Frontend proxy configuration is defined in [frontend/vite.config.js](./frontend/vite.config.js).

| Variable | Scope | Purpose | Default |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | Backend | Server-side Groq API key (never exposed to browser) | — (required for live LLM) |
| `JWT_SECRET_KEY` | Backend | Signing secret for JWT Bearer tokens (set a strong 64-char hex secret) | Process-ephemeral random if unset |
| `JWT_ALGORITHM` | Backend | JWT signing algorithm | `HS256` |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | Backend | Access token lifetime (minutes) | `60` |
| `MONGODB_URI` | Backend | MongoDB connection string (Atlas URI on Render or local MongoDB) | `mongodb://127.0.0.1:27017/nidaan_speaks` (`mongodb://mongo:27017/nidaan_speaks` in Docker) |
| `CORS_ORIGINS` / `CLIENT_ORIGIN` | Backend | Comma-separated allowed CORS origins (`CORS_ORIGINS` takes precedence if set; trailing slashes stripped) | `http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174` (`http://localhost:5173,http://127.0.0.1:5173` in Docker) |
| `LLM_PROVIDER` | Backend | Stage 7 LLM provider (`groq`, `openai`, `gemini`, `anthropic`, `openrouter`, `ollama`) | Auto-inferred from configured API key (`groq` in `.env.example`) |
| `LLM_MODEL` | Backend | Stage 7 model identifier | `openai/gpt-oss-120b` (in `.env.example`) |
| `LLM_TEMPERATURE` | Backend | Generation temperature (clamped `0.0`–`1.0`) | `0.2` |
| `LLM_MAX_TOKENS` | Backend | Max completion tokens (clamped `256`–`4096`) | `1800` |
| `LLM_TIMEOUT_SECONDS` | Backend | Provider request timeout in seconds (clamped `5`–`180`) | `60` |
| `RAG_EMBEDDING_MODEL` | Backend | Local CPU embedding model for FAISS index | `BAAI/bge-small-en-v1.5` |
| `RAG_RETRIEVAL_MODE` | Backend | Optional retrieval mode override (`vector`, `keyword`, or `hybrid`) | Requested mode locally; `keyword` (TF-IDF) automatically on Render (`RENDER=true`) to avoid 512 MB OOM |
| `STAGE7_MIN_EVIDENCE_SCORE` | Backend | Minimum cosine similarity gate for Stage 7 evidence | `0.45` |
| `UPLOADS_DIR` / `KNOWLEDGE_FILES_DIR` / `DATASETS_DIR` | Backend | Isolated storage paths for reports, references, and CSV datasets | `uploads` / `knowledge_files` / `data/datasets` (`/app/...` in Docker) |
| `VITE_BACKEND_URL` | Frontend | Backend origin URL (Vercel production API base; Vite `/api` dev proxy target locally) | `http://127.0.0.1:8000` (`http://backend:8000` in Docker) |

### Promoting a `researcher` or `admin` Account
Register via the UI (defaults to role `user`), then promote in MongoDB (Docker Compose):
```bash
docker compose exec mongo mongosh nidaan_speaks --eval 'db.users.updateOne({email: "you@example.com"}, {$set: {role: "admin"}})'
```

---

## Project Structure & Testing

```text
Nirnay-Speaks/
├── frontend/                                     # React 18 + Vite UI (Light/Dark/System theme, Auth, Research Lab)
│   ├── src/                                      # Pages, components, API client & UI helpers
│   └── tests/                                    # 7 Node unit test suites (16 tests)
├── backend/                                      # Unified FastAPI backend (Auth, OCR, RAG, LLM, ML, Evals)
│   ├── app/                                      # Routers, safety gates, MongoDB & FAISS layers
│   ├── data/datasets/                            # CBC, CKD, and Cleveland Heart CSV datasets
│   ├── knowledge_corpus/                         # 6 curated NLM MedlinePlus pages & eval queries
│   ├── artifacts/                                # Saved ML models & Stage 6 FAISS index (rag_index/)
│   ├── benchmarks/                               # stage8a_benchmark_v1.0.0.json (100 synthetic cases)
│   ├── results/                                  # Reproducible experiment JSON/CSV outputs
│   ├── tests/                                    # 14 pytest modules (69 test functions)
│   ├── .env.example                              # Backend environment template
│   └── README.md                                 # Backend service overview
├── docs/screenshots/                             # Real app screenshots (dashboard, ocr, reportChatbot)
│   ├── dashboard.png
│   ├── ocr.png
│   ├── reportChatbot.png
│   └── README.md
├── docker-compose.yml                            # mongo:7 (mongo_data) + backend + frontend
├── start.ps1                                     # One-click Windows PowerShell launcher
├── STAGE_8A_BENCHMARK_DESIGN.md
├── STAGE_8B_CLAIM_LEVEL_EVALUATION.md
├── STAGE_8D_ROBUSTNESS_VALIDATION_PLAN.md
└── STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md
```

### Run Test Suites

```bash
# Backend pytest suite (69 tests across 14 modules; uses mocked LLM providers)
cd backend
python -m pytest -v

# Frontend unit tests (verified: 16/16 passing) & production build
cd frontend
node --test tests/*.test.mjs
npm run build
```

*(Note: Stage 8D originally recorded `47/47` Python and `9/9` Frontend tests passing; additional auth, chat, unified API, and UI helper tests bring the current repository totals to `69` pytest functions and `16` verified Node tests.)*
