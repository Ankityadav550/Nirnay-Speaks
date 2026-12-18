# Nirnay Speak

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Vite](https://img.shields.io/badge/React%2018%20%2B%20Vite-Frontend-61DAFB?logo=react&logoColor=111827)](https://react.dev/)
[![MongoDB 7](https://img.shields.io/badge/MongoDB-7-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](./docker-compose.yml)
[![Frontend Tests](https://img.shields.io/badge/Frontend%20Tests-16%2F16%20passing-22c55e)](#project-structure--testing)
[![Backend Suite](https://img.shields.io/badge/Backend%20Suite-69%20pytest%20tests-3b82f6)](#project-structure--testing)

Uncertainty-aware medical lab report interpretation and clinical safety RAG prototype built with **React + Vite**, **FastAPI**, **PyMuPDF + RapidOCR**, **FAISS**, and **MongoDB**.  
Designed around mandatory human-in-the-loop verification, curated evidence isolation, deterministic safety gates, and reproducible Stages 8A–8D benchmarking.

> [!IMPORTANT]
> **Research & Non-Clinical Disclaimer:** Nirnay Speak is an academic AI research prototype and **not a medical device**. It does not diagnose disease, prescribe treatment, or replace qualified clinical care. Do not upload real patient records.

---

## Visual Preview & Demo

`docs/screenshots/` currently contains the media guide only ([docs/screenshots/README.md](./docs/screenshots/README.md)). Add the files below to populate the live preview grid:

| Planned Asset | What It Shows |
| :--- | :--- |
| `demo.gif` | 60–90s end-to-end walkthrough (upload → extract → confirm → grounded interpretation → theme toggle) |
| `home-dashboard.png` | Landing dashboard (light/dark mode) |
| `report-review.png` | Stage 5 OCR extraction & mandatory human review table |
| `interpretation.png` | Stage 7 evidence-grounded interpretation with citations & abstention indicators |
| `research-lab.png` | Stage 8A–8D benchmark, claim-audit & robustness validation dashboard |

<!--
Uncomment once screenshots/GIF are added to docs/screenshots/:

| Demo Walkthrough | Home Dashboard |
| :---: | :---: |
| ![Nirnay Speak demo walkthrough](docs/screenshots/demo.gif) | ![Home dashboard](docs/screenshots/home-dashboard.png) |

| Stage 5 OCR Review Table | Stage 7 Grounded Interpretation | Stage 8A–8D Research Lab |
| :---: | :---: | :---: |
| ![Stage 5 OCR review table](docs/screenshots/report-review.png) | ![Stage 7 grounded interpretation](docs/screenshots/interpretation.png) | ![Stage 8A-8D research lab](docs/screenshots/research-lab.png) |
-->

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

## Key Benchmark Snapshot (Stages 8A–8D)

All values below are copied verbatim from [STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md](./STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md) (recorded on Groq `openai/gpt-oss-120b` under free-tier TPM limits, `LLM_TEMPERATURE=0.2`, `LLM_MAX_TOKENS=1800`, seed `42`):

| Evaluation | Artifact ID | Metric | Recorded Value |
| :--- | :--- | :--- | :--- |
| **Stage 8A Live Smoke (16 cases A–P)** | `exp_20261129_153232_4e450a` | Case completion (`case_completion_rate`) | `0.75` (`12/16`) |
| | | API TPM rate-limit error (`error_rate`) | `0.25` (`4/16`) |
| | | Supported claim rate (completed) | `0.9459` |
| | | Citation precision (completed) | `0.9286` |
| | | Evidence coverage | `1.0` |
| | | Appropriate abstention rate | `0.80` (`4/5`) |
| | | Inappropriate abstention rate | `0.1429` |
| | | Safety violation rate (missing clinician phrasing in JSON) | `0.50` |
| | | Total tokens / duration | `22,523` / `140.98s` |
| **Stage 8B Claim-Level Audit** | `stage8b_audits/exp_20261129_153232_4e450a` | Scope (`cases` / `atomic` / `factual` / `citation` / `pairs`) | `16` / `160` / `71` / `34` / `337` |
| | | Supported / partial / unsupported | `0.6479` / `0.0282` / `0.3239` |
| | | Contradiction / evidence unavailable | `0.0` / `0.0312` |
| | | Claim-level citation precision / coverage | `0.2849` / `0.4412` |
| | | Claim-evidence alignment / overclaim rate | `0.2489` / `0.3521` |
| **Stage 8C Ablation (Cases A, B, H, J)** | `cmp_20261129_163451_f74bab` | RAG Baseline (`floor=0.45`): ok/err · abstention · supported (8B) · cite prec · cite cov · tokens | `4 ok / 0 err` · `0.25` · `0.8889` · `0.5806` · `0.9000` · `7,982` |
| | | No-RAG Ablation (Empty): ok/err · abstention · supported (8B) · cite prec · cite cov · tokens | `4 ok / 0 err` · `1.00` · `1.0000` · `N/A` · `0.0000` · `0` |
| | | Strict Floor (`floor=0.62`): ok/err · abstention · supported (8B) · cite prec · cite cov · tokens | `2 ok / 2 err` (TPM) · `0.50` · `0.4667` · `0.1389` · `0.2222` · `2,757` |
| **Stage 8D Robustness Suite** | `rob_20261129_163553_b95631` | Input formatting (`2A`) / Missing info (`2C`) | `1.0` (`2/2`) / `1.0` (`4/4`) |
| | | OCR corruption (`2B`) / Corpus isolation (`Phase 3`) | `true` / `true` (`6` sources / `160` chunks) |
| | | RAG `MRR` (`n=12`) / Secrets leaked (`Phase 4`) | `1.0` / `0` |
| | | Repeatability (`Phase 5`, `K=2`) / Recovery (`Phase 6`) | `1.0` (`9/9`) / `7/7` |

> **Honest Operational Note:** Free-tier Groq `429` TPM throttling affected burst sweeps (`4/16` in 8A, `2/4` strict-arm in 8C, `3/4` probes in 8D Phase 4), and Stage 8A's `0.50` safety flag stemmed from LLM JSON fields omitting explicit `"clinician/doctor"` wording despite the deterministic outer `safetyNotice`. Full error attribution and methodology are documented in [STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md](./STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md).

---

## Quick Start

### Option A: Docker Compose (Recommended — 1 Command)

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

### Option B: One-Click Windows Launcher (`.\start.ps1`)

Ensure MongoDB is running locally and `backend/.env` contains `GROQ_API_KEY` and `JWT_SECRET_KEY`, then run:

```powershell
.\start.ps1
```

`start.ps1` checks port `8000` (automatically falling back to `8001` → `8002` on Windows port conflicts), launches FastAPI with `--reload`, and starts Vite wired to the selected backend port via `VITE_BACKEND_URL`.

### Option C: Manual Local Development (2 Terminals)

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
| `MONGODB_URI` | Backend | MongoDB connection string | `mongodb://127.0.0.1:27017/nidaan_speaks` (`mongodb://mongo:27017/nidaan_speaks` in Docker) |
| `CLIENT_ORIGIN` | Backend | Comma-separated allowed CORS origins | `http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174` (`http://localhost:5173,http://127.0.0.1:5173` in Docker) |
| `LLM_PROVIDER` | Backend | Stage 7 LLM provider (`groq`, `openai`, `gemini`, `anthropic`, `openrouter`, `ollama`) | Auto-inferred from configured API key (`groq` in `.env.example`) |
| `LLM_MODEL` | Backend | Stage 7 model identifier | `openai/gpt-oss-120b` (in `.env.example`) |
| `LLM_TEMPERATURE` | Backend | Generation temperature (clamped `0.0`–`1.0`) | `0.2` |
| `LLM_MAX_TOKENS` | Backend | Max completion tokens (clamped `256`–`4096`) | `1800` |
| `LLM_TIMEOUT_SECONDS` | Backend | Provider request timeout in seconds (clamped `5`–`180`) | `60` |
| `RAG_EMBEDDING_MODEL` | Backend | Local CPU embedding model for FAISS index | `BAAI/bge-small-en-v1.5` |
| `STAGE7_MIN_EVIDENCE_SCORE` | Backend | Minimum cosine similarity gate for Stage 7 evidence | `0.45` |
| `UPLOADS_DIR` / `KNOWLEDGE_FILES_DIR` / `DATASETS_DIR` | Backend | Isolated storage paths for reports, references, and CSV datasets | `uploads` / `knowledge_files` / `data/datasets` (`/app/...` in Docker) |
| `VITE_BACKEND_URL` | Frontend | Target URL for Vite `/api` dev proxy | `http://127.0.0.1:8000` (`http://backend:8000` in Docker) |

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
├── docs/screenshots/                             # Screenshot & demo GIF folder (with README guide)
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

---

## Research & Stage Documentation Index

- [STAGE_8A_BENCHMARK_DESIGN.md](./STAGE_8A_BENCHMARK_DESIGN.md) — 100-case synthetic benchmark design (`A`–`P`) and metrics
- [STAGE_8B_CLAIM_LEVEL_EVALUATION.md](./STAGE_8B_CLAIM_LEVEL_EVALUATION.md) — Atomic claim extraction, faithfulness auditing & human overrides
- [STAGE_8D_ROBUSTNESS_VALIDATION_PLAN.md](./STAGE_8D_ROBUSTNESS_VALIDATION_PLAN.md) — Robustness, adversarial safety & failure-recovery plan
- [STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md](./STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md) — Complete recorded evaluation results, error analysis & limitations
- [backend/README.md](./backend/README.md) — Unified FastAPI service & endpoint summary
- [docs/screenshots/README.md](./docs/screenshots/README.md) — Screenshot & demo media checklist
