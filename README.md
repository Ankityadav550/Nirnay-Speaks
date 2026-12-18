# Nirnay Speak

**Evaluating uncertainty-aware, evidence-grounded LLMs for safer interpretation of laboratory test results.**  
A full-stack research platform featuring a **React + Vite** frontend and a unified **Python FastAPI** backend with local OCR, isolated FAISS RAG retrieval, deterministic safety gates, JWT RBAC, and reproducible Stage 8A–8D benchmarking.

> **Disclaimer:** Nirnay Speak is an academic AI research prototype and **not a medical device**. It does not diagnose disease, prescribe treatment, or replace qualified clinical care. Do not upload real patient records.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Client\n(Light/Dark/System UI, :5173)"] -->|/api proxy + Bearer JWT| API["Unified FastAPI Backend\n(backend/, :8000 / :8001)"]
    API --> DB["MongoDB (nidaan_speaks)\nusers · reports · interpretations\nsources · sourcechunks · claimevaluations"]
    API --> OCR["PyMuPDF + RapidOCR\n(Local PDF/Image Extraction)"]
    API --> RAG["FAISS Vector Index\n(Stage 6 MedlinePlus CBC RAG\n6 sources · 160 chunks)"]
    API --> LLM["Groq LLM Provider\n(openai/gpt-oss-120b)"]
```

- **Patient Report Isolation:** Uploaded lab reports live in `backend/uploads/`, strictly separated from shared medical references in `backend/knowledge_files/` and the FAISS vector index (`backend/artifacts/rag_index/`).
- **No Self-HTTP Proxying:** The former Node.js / Express (`server/`) layer has been retired; all REST, auth, OCR, RAG, ML, and benchmark logic runs directly inside FastAPI.

---

## Key Features

- **Local OCR + Human Review Gate (Stage 5 / 5.1):** `PyMuPDF` digital extraction with `RapidOCR (ONNX)` fallback, terminology normalization, deterministic line classification, and preserved `originalValueText` alongside user edits. Unconfirmed reports are blocked from AI interpretation (`400 REPORT_VALUES_UNCONFIRMED`).
- **Isolated Curated RAG (Stage 6):** Sentence-/heading-aware chunking of authoritative NLM MedlinePlus CBC pages indexed locally with `BAAI/bge-small-en-v1.5` + FAISS (`IndexFlatIP`), supporting vector, keyword (TF-IDF), and hybrid RRF retrieval.
- **Safety-Gated Evidence-Grounded Interpretation (Stage 7):** Deterministic reference-range categorization, untrusted-passage prompt framing, strict Pydantic JSON & citation-ID verification with retry fallback, staleness tracking (`labDataVersion`), and concurrency locking (`409 INTERPRETATION_IN_PROGRESS`).
- **Benchmarking, Claim Auditing & Robustness (Stages 8A–8D):** 100-case synthetic benchmark (`A`–`P`), atomic claim-level faithfulness auditor with human-override persistence, RAG-vs-No-RAG ablation, adversarial prompt-injection tests, secret redaction, and reproducible JSON/CSV exports.
- **JWT Authentication & RBAC:** MongoDB `users` collection with Argon2 password hashing (`pwdlib`), `PyJWT` Bearer tokens, per-user report ownership scoping, and `user` / `researcher` / `admin` role guards.
- **Instant Theme Toggle:** Accessible **Light / Dark / System** toggle in the Topbar and Settings with full dark-mode styling and OS preference syncing.

---

## Key Benchmark Snapshot

Recorded directly from [STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md](./STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md) (no synthetic/idealized overrides):

| Evaluation | Artifact ID | Recorded Metric | Value |
| :--- | :--- | :--- | :--- |
| **Stage 8A Live Smoke (16 cases A–P)** | `exp_20261129_153232_4e450a` | Case completion (4/16 TPM `429`) | `0.75` (`12/16`) |
| | | Supported claim rate (completed) | `0.9459` |
| | | Citation precision (completed) | `0.9286` |
| | | Appropriate abstention rate | `0.80` (`4/5`) |
| **Stage 8B Claim-Level Audit (160 claims)** | `stage8b_audits/exp_20261129_153232_4e450a` | Supported / partial / unsupported | `0.6479` / `0.0282` / `0.3239` |
| | | Contradiction rate | `0.0000` |
| | | Claim-level citation precision / coverage | `0.2849` / `0.4412` |
| **Stage 8C Ablation (RAG vs No-RAG)** | `cmp_20261129_163451_f74bab` | RAG (`floor=0.45`) supported / abstention | `0.8889` / `0.25` |
| | | No-RAG ablation abstention / tokens | `1.00` / `0` |
| **Stage 8D Robustness Suite** | `rob_20261129_163553_b95631` | Formatting (`2A`) / Missing Info (`2C`) | `1.0` (`2/2`) / `1.0` (`4/4`) |
| | | OCR corruption (`2B`) / Corpus isolation | `true` / `true` |
| | | RAG `MRR` (`n=12`) / Secrets leaked | `1.0` / `0` |
| | | Repeatability (`K=2`) / Recovery (`Phase 6`) | `1.0` (`9/9`) / `7/7` |

---

## Screenshots & Demo

> Drop your media files into [docs/screenshots/](./docs/screenshots/README.md) to populate this showcase:

| Demo Walkthrough (60–90s GIF) | Home & Theme Toggle |
| :---: | :---: |
| ![Demo GIF placeholder](docs/screenshots/demo.gif) | ![Home dashboard placeholder](docs/screenshots/home-dashboard.png) |

| Stage 5 OCR Review Table | Stage 7 Grounded Interpretation | Stage 8A–8D Research Lab |
| :---: | :---: | :---: |
| ![Review table placeholder](docs/screenshots/report-review.png) | ![Interpretation placeholder](docs/screenshots/interpretation.png) | ![Research Lab placeholder](docs/screenshots/research-lab.png) |

---

## Quick Start

### Option 1: One-Click Windows Launcher (`start.ps1`)
Checks port `8000` (automatically falling back to `8001` or `8002` on Windows port conflicts), launches FastAPI with `--reload`, and opens Vite wired to the selected backend port:
```powershell
.\start.ps1
```

### Option 2: Docker Compose (MongoDB + Backend + Frontend)
```bash
# Ensure backend/.env exists with GROQ_API_KEY and JWT_SECRET_KEY
docker compose up --build
```
- Frontend: `http://localhost:5173`
- Backend API Docs: `http://127.0.0.1:8000/docs`

### Option 3: Manual (2 Terminals)

**Backend (`backend/`):**
```bash
cd backend
pip install -r requirements.txt
# Copy .env.example to .env and set MONGODB_URI, JWT_SECRET_KEY, GROQ_API_KEY
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend (`frontend/`):**
```bash
cd frontend
npm install
npm run dev
```

*(If port `8000` is reserved on Windows, run FastAPI on `8001` and start Vite with `$env:VITE_BACKEND_URL="http://127.0.0.1:8001"; npm run dev`.)*

---

## Environment Variables (`backend/.env`)

Copy [backend/.env.example](./backend/.env.example) to `backend/.env` (gitignored):

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `MONGODB_URI` | MongoDB connection string | `mongodb://127.0.0.1:27017/nidaan_speaks` |
| `JWT_SECRET_KEY` | Signing secret for JWT tokens (set a strong random value) | Process-ephemeral random if unset |
| `JWT_ALGORITHM` | JWT algorithm | `HS256` |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | Access token TTL | `60` |
| `CLIENT_ORIGIN` | Allowed CORS origins (comma-separated) | `http://localhost:5173,http://127.0.0.1:5173` |
| `LLM_PROVIDER` / `LLM_MODEL` | Stage 7 LLM provider & model | `groq` / `openai/gpt-oss-120b` |
| `GROQ_API_KEY` | Server-side Groq API key (never exposed to browser) | — |
| `RAG_EMBEDDING_MODEL` | Local CPU embedding model | `BAAI/bge-small-en-v1.5` |

### Promoting a `researcher` or `admin` Account
Register via the UI (defaults to role `"user"`), then update in MongoDB:
```powershell
python -c "import pymongo; db=pymongo.MongoClient('mongodb://127.0.0.1:27017/nidaan_speaks')['nidaan_speaks']; print(db['users'].update_one({'email': 'you@example.com'}, {'$set': {'role': 'admin'}}).modified_count)"
```

---

## Testing & Verification

```bash
# Python backend (full suite — Stages 3–8D + Auth + Unified API)
cd backend
python -m pytest -v

# Frontend unit tests & production build
cd frontend
node --test tests/*.test.mjs
npm run build
```

---

## Repository Structure & Stage Docs

```text
├── frontend/                # React + Vite frontend (Light/Dark/System UI, Auth, Research Lab)
├── backend/                 # Unified FastAPI backend (Auth, Datasets, OCR, RAG, LLM, ML, Evals)
│   ├── app/                 # Routers, services, MongoDB & FAISS layers
│   ├── data/datasets/       # Bundled CBC, CKD, and Cleveland Heart CSV datasets
│   ├── knowledge_corpus/    # Curated public-domain NLM MedlinePlus pages
│   ├── artifacts/           # Saved ML models & Stage 6 FAISS index (rag_index/)
│   ├── benchmarks/          # Immutable stage8a_benchmark_v1.0.0.json
│   ├── results/             # Reproducible experiment outputs
│   └── tests/               # pytest suite
├── docs/screenshots/        # Placeholder folder for portfolio screenshots & demo GIF
├── start.ps1                # One-click Windows PowerShell launcher
└── docker-compose.yml       # Full-stack Docker setup (mongo:7 + backend + frontend)
```

- [STAGE_8A_BENCHMARK_DESIGN.md](./STAGE_8A_BENCHMARK_DESIGN.md) — 100-case synthetic benchmark design & metrics
- [STAGE_8B_CLAIM_LEVEL_EVALUATION.md](./STAGE_8B_CLAIM_LEVEL_EVALUATION.md) — Atomic claim auditing & human overrides
- [STAGE_8D_ROBUSTNESS_VALIDATION_PLAN.md](./STAGE_8D_ROBUSTNESS_VALIDATION_PLAN.md) — Robustness & failure-recovery plan
- [STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md](./STAGE_8D_FINAL_ROBUSTNESS_VALIDATION_REPORT.md) — Full recorded evaluation results
- [backend/README.md](./backend/README.md) — Backend service & endpoint overview
