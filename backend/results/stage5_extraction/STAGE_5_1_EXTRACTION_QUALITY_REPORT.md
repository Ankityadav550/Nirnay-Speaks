# Stage 5.1: OCR Extraction Quality, Row Classification & Review UX Improvement

## 1. Existing Problems Addressed
Live testing of Stage 5 revealed several practical extraction and usability issues:
1. Patient and healthcare facility addresses (e.g., street, road, suite, postal codes) and phone/date lines were falsely flagged as ambiguous lab lines because short aliases (such as `ast`, `alt`, `esr`, `pct`, `mch`) were matched by arbitrary substring checks inside non-lab words (`East`, `Health`, `Hospital`, `Address`).
2. Detached OCR flag words (such as `High 40 %`) were accepted into the structured table with `testName = "High"`.
3. Qualitative findings (`Negative`, `Non-reactive`, `Trace`) were skipped cleanly only if paired with digits, whereas malformed/inverted ranges, suspicious value/unit pairs, and column misalignments lacked structured reason codes.
4. Fixed-width table inputs (`170px`) visually clipped long hematology test names (e.g., `Mean Corpuscular Hemoglobin Concentration`) and forced excessive horizontal scrolling alongside uncollapsed ambiguous-text banners.

## 2. Architecture & Code Changes
- **Lab Terminology Registry ([lab_terminology.py](../../app/lab_terminology.py))**: Separated `LAB_TEST_ALIASES`, word-boundary alias detection (`find_word_boundary_lab_alias`), flag/qualitative token sets (`FLAG_WORDS_SET`, `QUALITATIVE_RESULT_TOKENS`), short-token contextual guard (short aliases <=3 chars require surrounding lab context), and non-mutating `check_value_unit_plausibility`.
- **Deterministic Document Line Classifier ([line_classifier.py](../../app/line_classifier.py))**: Added `classify_document_line` categorizing segments into `lab_result`, `patient_metadata`, `facility_metadata`, `date_or_timestamp`, `contact_information`, `document_header`, `document_footer`, `comment_or_interpretive_text`, `ambiguous`, or `unknown` without hardcoding specific hospital names. Non-lab lines remain preserved verbatim inside the read-only raw transcript while staying out of `structuredValues` and `ambiguousLines`.
- **Contextual Row Validation, Confidence & Review Codes ([ocr_extraction.py](../../app/ocr_extraction.py))**:
  - Rejects flag words (`High`, `Low`, `Normal`, `Abnormal`, `Positive`, `Negative`, `Reactive`, etc.) from becoming lab test names and preserves them inside `ambiguousLines` with `reasonCode = "possible_flag_as_test_name"` and a pre-filled `suggestedRow` draft.
  - Emits structured `reviewReasonDetails` (`code`, `label`, `explanation`) alongside `reviewReasons`, covering all 15 reason codes (`missing_test_name`, `unknown_test_name`, `missing_result`, `missing_unit`, `missing_reference_range`, `ambiguous_row`, `possible_flag_as_test_name`, `possible_metadata`, `possible_column_misalignment`, `invalid_reference_range`, `suspicious_value_unit_pair`, `low_ocr_confidence`, `symbolic_result_requires_review`, `duplicate_row`, `manual_entry`).
  - Preserves all duplicate rows across pages while distinguishing same-page duplicates from multi-page repeated tests.
  - Documents `confidence` strictly as a heuristic extraction-clarity metric (`0–1`), explicitly NOT clinical accuracy or calibrated probability.
- **Backend & Frontend Updates**: Extended `Report.js` + `reportService.js` cleanly with `normalizedTestName`, `classification`, `reviewReasonDetails`, and `extractionMeta.classificationSummary`; redesigned `LabReportReviewPanel.jsx` + `reviewViewHelpers.js` + `styles.css` with wrapping multi-line test name fields, merged range+flag column to eliminate horizontal overflow on desktop, responsive `<960px` card stacking, snippet inspection toggle, and a collapsible ambiguous-fragments drawer with one-click `+ Add as Lab Row`.

## 3. Remaining Limitations & Human Review
- Multi-column scanned images with heavily skewed or overlapping bounding boxes can still split a test name from its value across lines; questionable tokens are flagged or quarantined into the collapsible ambiguous drawer rather than repaired automatically.
- All extracted and manually corrected rows continue to require explicit user confirmation before unlocking Stage 7 Groq evidence-grounded interpretation.
- Patient reports remain isolated in `server/uploads/` and never enter `server/knowledge_files/` or the shared Stage 6 FAISS vector store.
