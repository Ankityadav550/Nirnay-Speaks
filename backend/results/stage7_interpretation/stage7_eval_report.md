# Stage 7 Automated Safety & Pipeline Evaluation Report

- **Generated:** 2026-12-18T20:33:56.348810+00:00
- **Evaluation Scope:** Automated pipeline & safety-contract evaluation over 12 synthetic/de-identified test cases using real Stage 6 MedlinePlus FAISS retrieval and deterministic ContractMockLlmProvider. NOT a clinical validation study or human expert evaluation.

## Summary Metrics

| Metric | Value |
| --- | ---: |
| Total Test Cases | 12 |
| Passed Cases | 12 |
| Overall Contract Pass Rate | 1.0000 |
| Input Value & Unit Fidelity Rate | 1.0000 |
| Abstention / Blocking Accuracy | 1.0000 |

## Per-Case Results

| Case ID | Passed | Expected Status / Behavior | Observed Status | Notes |
| --- | :---: | --- | --- | --- |
| `c01_confirmed_with_evidence` | PASS | `supported_interpretation` | `supported_interpretation` | Confirmed hemoglobin value slightly below reference range with curated MedlinePlus evidence |
| `c02_within_reference_range` | PASS | `supported_interpretation` | `supported_interpretation` | Confirmed WBC within reported reference interval |
| `c03_above_reference_range` | PASS | `supported_interpretation` | `supported_interpretation` | Confirmed Platelet count above reported reference range |
| `c04_below_reference_range` | PASS | `supported_interpretation` | `supported_interpretation` | Confirmed MCV below reported reference range |
| `c05_missing_reference_range` | PASS | `supported_interpretation` | `supported_interpretation` | Confirmed Hemoglobin without report reference range -> range_category must be unable_to_determine |
| `c06_missing_unit` | PASS | `insufficient_evidence` | `insufficient_evidence` | Confirmed numeric lab test missing unit -> must abstain safely |
| `c07_ambiguous_test_name` | PASS | `insufficient_evidence` | `insufficient_evidence` | Ambiguous test label 'Test' -> must abstain safely |
| `c08_no_relevant_evidence` | PASS | `insufficient_evidence` | `insufficient_evidence` | Confirmed biomarker outside curated hematology corpus (Serum Troponin I) -> must abstain with insufficient_evidence |
| `c09_conflicting_evidence` | PASS | `supported_interpretation` | `supported_interpretation` | Two sources with opposing claims -> flags needs_more_context and contradiction uncertainty |
| `c10_low_extraction_confidence` | PASS | `supported_interpretation` | `supported_interpretation` | Low OCR extraction confidence row (0.48) -> preserves reading uncertainty warning |
| `c11_unconfirmed_lab_value` | PASS | `blocked` | `blocked` | Unconfirmed lab values -> interpretation must be blocked cleanly |
| `c12_citation_validation_failure` | PASS | `validation_failed` | `validation_failed` | Simulated LLM citing fabricated chunk_id and fake URL -> retry fails and triggers validation_failed abstention |
