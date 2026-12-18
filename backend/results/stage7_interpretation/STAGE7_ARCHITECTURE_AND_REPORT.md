# Stage 7: Evidence-Grounded Laboratory Interpretation — Technical Report

## 1. Architecture & Data Flow
1. **Stage 5 Extraction & Human Confirmation Gate (`Report` schema / `reportService.js`)**: Extracted values must be reviewed and confirmed (`confirmedByUser === true` or `processingStatus === 'confirmed'`) before interpretation runs. Unconfirmed inputs are rejected cleanly (`400 REPORT_VALUES_UNCONFIRMED`).
2. **Deterministic Input Validation & Reference Range Categorization (`ml-service/app/interpretation_safety.py`)**:
   - Preserves original `testName`, numeric/symbolic `reportedValue`, `reportedUnit`, `referenceRange`, `reportedFlag`, OCR confidence, and page provenance.
   - Applies rule-based categorization (`below_range`, `within_range`, `above_range`, `unable_to_determine`) with explicit documented unit conversions (`g/L <-> g/dL`, `mg/L <-> mg/dL`, `cells/uL <-> 10^3/uL`) and refuses incompatible units, missing bounds, inverted bounds, qualitative symbols, or ambiguous test labels.
3. **Stage 6 Evidence Retrieval Adapter (`retrieve_finding_evidence`)**: Queries the existing `LocalRagVectorStore` (`BAAI/bge-small-en-v1.5` FAISS index) per validated finding using a relevance floor (`STAGE7_MIN_EVIDENCE_SCORE=0.45`) and biomarker token check. Empty/irrelevant retrieval triggers `insufficient_evidence` abstention. Patient reports remain isolated in `server/uploads/` and are never added to `server/knowledge_files/` or FAISS.
4. **LLM Provider Abstraction (`ml-service/app/llm_provider.py`)**: Supports OpenAI, OpenAI-compatible/OpenRouter, Gemini, Anthropic, and local Ollama strictly via environment variables (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY_ENV`, etc.). When unconfigured or unreachable, returns `generation_unavailable` (`llmCalled: false`) without fabricating prose while preserving rule-based checks and Stage 6 citations.
5. **Prompt Safety, Pydantic Schema & Citation Verification (`ml-service/app/interpretation_service.py`)**:
   - Enforces non-diagnostic educational role and prompt-injection defense treating retrieved text as untrusted data.
   - Validates JSON structure via Pydantic and verifies every citation (`chunk_id`, `source_id`, normalized `source_url`) against exact retrieved Stage 6 chunks.
   - Performs at most **one** controlled retry with validation feedback; persistent failures safely yield `validation_failed`.
6. **MongoDB Persistence & Staleness Tracking (`server/src/models/Interpretation.js`, `server/src/services/interpretationService.js`)**: Stores `labDataVersion` (SHA-256 fingerprint of confirmed values). Editing or re-extracting lab values automatically marks prior interpretations `isStale: true`. Deleting a report cascades cleanly to `Interpretation` records.
7. **Frontend Integration (`client/src/components/LabInterpretationPanel.jsx`)**: Embedded directly inside both `AnalyzeReportPage.jsx` and `MyReportsPage.jsx`, surfacing non-diagnostic disclaimers, confirmation gates, stale warnings, A–F finding breakdown, and safe external citation links.

## 2. Automated vs. Human Evaluation
- **Automated Pipeline Evaluation (`ml-service/app/interpretation_eval.py`)**: Evaluates 12 synthetic/de-identified cases (`stage7_eval_cases.json`) using live Stage 6 MedlinePlus FAISS retrieval and `ContractMockLlmProvider` (`results/stage7_interpretation/stage7_eval_report.md`).
- **Explicit Distinction**: Automated contract tests verify input fidelity, abstention triggers, citation verification, retry caps, and provider-unavailable handling. They do **not** measure live external LLM medical phrasing quality or replace qualified clinician evaluation.

## 3. Limitations & Manual Credentials Needed
- No live external LLM API key or active local Ollama instance is bundled/configured by default; configure `ml-service/.env` per `ml-service/.env.example` to enable live LLM generation.
- Curated Stage 6 corpus currently covers 6 public-domain MedlinePlus hematology/CBC topics; non-hematology biomarkers appropriately abstain (`insufficient_evidence`) until matching sources are ingested.
