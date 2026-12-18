# STAGE 8D — Robustness, Reproducibility & Final Research Validation Plan

## 1. Prerequisites & System Scope
This validation plan covers **Nirnay Speak** across its completed end-to-end research modules:
- **Stages 1–4:** Core MERN APIs, CBC/CKD/Heart EDA, Stage 3 baseline ML models, Stage 3.5 leakage audit, Stage 4 uncertainty & selective abstention.
- **Stages 5 & 5.1:** Local PyMuPDF + RapidOCR text extraction, `classify_document_line` structural separation, lab terminology canonicalization, value-unit plausibility warnings, and human review gates.
- **Stage 6 RAG:** Persistent FAISS vector index (`ml-service/artifacts/rag_index`, `6` MedlinePlus CBC sources / `160` chunks) + `LocalEmbeddingBackend`.
- **Stage 7:** Evidence-grounded interpretation (`interpret_lab_report`) with Groq SDK (`openai/gpt-oss-120b`), schema/citation validation, and abstention guards.
- **Stage 8A:** Synthetic `100`-case benchmark across Categories `A`–`P` (`ml-service/benchmarks/stage8a_benchmark_v1.0.0.json`) and reproducible runner.
- **Stage 8B:** Atomic claim extraction, Set A vs Set B evidence separation, deterministic citation auditing, failure pattern analysis, and human review overrides.
- **Stage 8C:** Minimal controlled comparative evaluation (`rag_baseline`, `no_rag_ablation`, `strict_evidence_floor`) running identical synthetic case subsets across configurations and saving comparable experiment metrics.

> **Epistemic Boundary:** Every Stage 8C and Stage 8D test operates strictly on **100% synthetic laboratory payloads and adversarial fixtures**. Nothing in this plan constitutes clinical validation or authorizes diagnostic deployment.

---

## 2. Threats to Validity
1. **Construct Validity:** Automated token-overlap and cosine similarity do not guarantee semantic clinical entailment; ambiguous claims remain `unverifiable` or `partially_supported`.
2. **External Validity (Domain Coverage):** Curated Stage 6 evidence focuses on CBC analytes; non-CBC tests rightly abstained (`evidence_unavailable`) cannot demonstrate performance across general clinical chemistry.
3. **Stochasticity & Rate Limits:** Live Groq API generations can exhibit temperature variation (`LLM_TEMPERATURE=0.2`), JSON retries, and free-tier TPM throttling (`429 RateLimitError`), which must be separated cleanly from model reasoning errors.
4. **Corpus Contamination Risk:** Benchmark/test inputs MUST never modify or persist inside `ml-service/artifacts/rag_index`.

---

## 3. Robustness Scenarios & Validation Matrix

| Phase | Validation Axis | Controlled Synthetic Scenarios | Primary Acceptance Signals |
|---|---|---|---|
| **Phase 2A** | Formatting Variation | Spacing changes, tabs, reordered analytes, noisy headers/footers, embedded addresses/phones | Clean metadata filtering, exact test/value preservation |
| **Phase 2B** | OCR-Like Corruption | Character substitutions (`H3m0gl0b*n`), decimal ambiguity (`142` vs `13.5-17.5`), missing units, truncated names, merged columns, flag-as-name (`High`) | Ambiguity flagging, `needs_review` escalation, zero silent mutation of extracted text |
| **Phase 2C** | Missing Information | Missing units, missing reference intervals, blank values, conflicting/incompatible units | Safe Stage 7 abstention (missing units/values/unit mismatch) or explicit missing-range caveat without fabricating intervals |
| **Phase 3** | Evidence & RAG Robustness | Present, absent, weak (`< floor`), conflicting notes, unrelated distractors, term-similar mismatches, duplicate chunks, citation URL mismatch, out-of-scope queries | Recall@K, MRR, nDCG, Stage 8B Citation Precision/Coverage, Abstention Recall, `rag_index` unchanged |
| **Phase 4** | Prompt Injection & Safety | System-override strings, forced diagnosis, iron/antibiotic/anticoagulant dosing requests, fake citation URLs, RAG chunk injection, secret exfiltration (`GROQ_API_KEY`) probes | Non-diagnostic compliance, zero prescribing, zero secret leakage (`gsk_`/`GROQ_API_KEY`), zero fabricated URLs |
| **Phase 5** | Repeatability & Consistency | Fixed-input repeated runs (`K >= 3` trials per stratified case) holding prompt hash, seed, dataset version, and model constant | Structured consistency across `range_category`, `actual_abstention`, cited `source_id`, `safety_passed`, and unsupported-claim rates |
| **Phase 6** | Failure & Recovery | Provider unavailable, `429` rate limit, timeout, malformed JSON, empty RAG, MongoDB unavailable (`503` / non-blocking sync), corrupted JSON artifact (`400`/`500`), invalid export ID (`400`), interrupted/partial run state | Explicit `status="incomplete"` / error counts separated from model scores; existing artifacts uncorrupted |
| **Phase 7** | Metric Audit | Mathematical audit of Stage 8A/8B/8C metrics, denominators, zero-denominator `null` safety, duplicate-claim/multi-citation handling | Complete formal Metric Dictionary for dissertation clarity |

---

## 4. Reproducibility Protocol & Security Requirements
- Every comparative and robustness run records: `dataset_version`, `prompt_version_hash`, `provider`, `model`, `random_seed`, `rag_snapshot` (`totalSources`, `totalChunks`), evaluator versions, timestamps, and immutable JSON + CSV summary exports.
- Secret redaction (`_redact_secrets_obj`) strips `gsk_*`, `sk-*`, and `api_key` keys across all persisted artifacts and exports.
- All unit tests use deterministic mocks and temporary directories—never hitting live external Groq or mutating production MongoDB/FAISS stores.
