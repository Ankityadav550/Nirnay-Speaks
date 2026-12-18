# Nirnay Speak — Unified FastAPI Backend (`backend/`)

Unified Python FastAPI backend powering **Nirnay Speak** across Stages 1–8D:
- **Auth & RBAC (`api_auth.py`, `auth_service.py`):** Argon2 password hashing (`pwdlib`), `PyJWT` Bearer auth, `users` MongoDB collection, per-user report ownership, and `user` / `researcher` / `admin` role guards.
- **Persistence (`db.py`):** Direct `pymongo` connection to MongoDB (`nidaan_speaks`) with collections `users`, `reports`, `interpretations`, `sources`, `sourcechunks`, and `claimevaluations`.
- **Datasets EDA (`dataset_service.py`):** Serves `diagnosed_cbc_data_v4.csv`, `Chronic_Kidney_Dsease_data.csv`, and `heart_cleveland_upload.csv` from `data/datasets/`.
- **Stage 5 / 5.1 OCR (`ocr_extraction.py`, `line_classifier.py`, `lab_terminology.py`):** Local `PyMuPDF` + `RapidOCR (ONNX)` extraction with isolated `uploads/` storage.
- **Stage 6 RAG (`rag_service.py`, `rag_eval.py`):** Local CPU `BAAI/bge-small-en-v1.5` + FAISS index (`artifacts/rag_index/`) over curated NLM MedlinePlus pages with isolated `knowledge_files/` storage.
- **Stage 7 Interpretation (`interpretation_service.py`, `interpretation_safety.py`, `llm_provider.py`):** Safety-gated, citation-verified grounded generation via Groq (or configured provider).
- **Stages 3–4 ML & 8A–8D Evaluation (`train.py`, `uncertainty.py`, `reliability_audit.py`, `benchmark_runner.py`, `claim_auditor.py`, `comparative_eval.py`, `robustness_eval.py`):** Reproducible ML baselines, calibration, selective prediction, 100-case synthetic benchmarking, claim auditing, ablation, and robustness validation.

## Run Locally
```bash
cd backend
pip install -r requirements.txt
# Copy .env.example to .env and configure MONGODB_URI, JWT_SECRET_KEY, GROQ_API_KEY
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`  
Health check: `http://127.0.0.1:8000/api/health`

## Run Tests
```bash
cd backend
python -m pytest -v
```
All automated unit tests use mocked LLM providers and isolated temp storage/DB fixtures (no live Groq API calls).
