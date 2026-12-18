from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .ocr_extraction import LAB_TEST_ALIASES
from .rag_service import EVIDENCE_DISCLAIMER, get_rag_store

MIN_EVIDENCE_SCORE = float(os.getenv("STAGE7_MIN_EVIDENCE_SCORE", "0.45"))
LOW_CONFIDENCE_THRESHOLD = 0.70

AMBIGUOUS_LABELS = {
    "",
    "test",
    "result",
    "value",
    "unknown",
    "panel",
    "lab",
    "other",
    "misc",
    "na",
    "n/a",
}

SYMBOLIC_QUALITATIVE_VALUES = {
    "negative",
    "positive",
    "trace",
    "reactive",
    "non-reactive",
    "nonreactive",
    "detected",
    "not detected",
    "normal",
    "abnormal",
    "present",
    "absent",
}

# Explicit, documented unit conversions strictly for compatible numeric comparison.
# Keys are (source_unit_lower, target_unit_lower) -> (multiplier, explanation).
# Original value and original unit are ALWAYS preserved untouched.
EXPLICIT_UNIT_CONVERSIONS: Dict[Tuple[str, str], Tuple[float, str]] = {
    ("g/l", "g/dl"): (0.1, "Converted g/L to g/dL (factor 0.1) for range comparison."),
    ("g/dl", "g/l"): (10.0, "Converted g/dL to g/L (factor 10.0) for range comparison."),
    ("mg/l", "mg/dl"): (0.1, "Converted mg/L to mg/dL (factor 0.1) for range comparison."),
    ("mg/dl", "mg/l"): (10.0, "Converted mg/dL to mg/L (factor 10.0) for range comparison."),
    ("cells/ul", "10^3/ul"): (0.001, "Converted cells/uL to 10^3/uL (factor 0.001) for range comparison."),
    ("cells/µl", "10^3/µl"): (0.001, "Converted cells/µL to 10^3/µL (factor 0.001) for range comparison."),
    ("10^3/ul", "cells/ul"): (1000.0, "Converted 10^3/uL to cells/uL (factor 1000) for range comparison."),
    ("k/ul", "cells/ul"): (1000.0, "Converted K/uL to cells/uL (factor 1000) for range comparison."),
}

_RANGE_INTERVAL_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:-|–|to)\s*([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z/%^0-9µμ*]*)\s*$",
    re.I,
)
_RANGE_COMP_RE = re.compile(
    r"^\s*(<=|>=|<|>)\s*([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z/%^0-9µμ*]*)\s*$"
)
_VALUE_SYMBOLIC_NUM_RE = re.compile(r"^\s*(<=|>=|<|>)\s*([+-]?\d+(?:\.\d+)?)\s*$")


def _normalize_unit_str(unit: Optional[str]) -> str:
    if not unit:
        return ""
    return re.sub(r"\s+", "", str(unit).strip().lower()).replace("μ", "µ").replace("µ", "u")


def _is_ambiguous_test_name(raw_name: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Returns (is_ambiguous, canonical_name, reason).
    Recognizes known aliases without inventing names for vague labels.
    """
    cleaned = re.sub(r"\s+", " ", str(raw_name or "")).strip()
    lower = cleaned.lower()
    if len(cleaned) < 2 or lower in AMBIGUOUS_LABELS:
        return True, None, f"Laboratory test name '{cleaned or 'blank'}' is too ambiguous for grounded interpretation."
    if re.fullmatch(r"[\d\W_]+", cleaned):
        return True, None, f"Laboratory test name '{cleaned}' contains no recognizable biomarker name."

    canonical = LAB_TEST_ALIASES.get(lower)
    if canonical:
        return False, canonical, None

    # Allow clean multi-character clinical names (e.g., "Serum Ferritin", "HbA1c")
    alpha_chars = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_chars < 2:
        return True, None, f"Laboratory test name '{cleaned}' cannot be reliably identified."
    return False, cleaned, None


def compute_lab_data_version(report_payload: Dict[str, Any]) -> str:
    """Deterministic fingerprint of confirmed report values to detect post-interpretation edits."""
    canonical_items = []
    for row in report_payload.get("structuredValues") or []:
        canonical_items.append(
            {
                "itemId": row.get("itemId", ""),
                "testName": str(row.get("testName", "")).strip(),
                "value": row.get("value"),
                "originalValueText": str(row.get("originalValueText", "")).strip(),
                "unit": row.get("unit"),
                "referenceRange": row.get("referenceRange"),
                "reportedFlag": row.get("reportedFlag"),
                "reviewStatus": row.get("reviewStatus"),
            }
        )
    blob = json.dumps(
        {
            "reportId": report_payload.get("reportId", ""),
            "confirmedByUser": bool(report_payload.get("confirmedByUser", False)),
            "items": canonical_items,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def validate_and_prepare_lab_inputs(
    report_payload: Dict[str, Any],
    require_confirmed: bool = True,
) -> Dict[str, Any]:
    """
    Validate report-level confirmation and normalize extracted/reviewed lab rows
    without altering original test names, numeric values, units, or reference ranges.
    """
    report_id = str(report_payload.get("reportId") or "").strip()
    if not report_id:
        raise ValueError("reportId is required for interpretation.")

    confirmed_by_user = bool(report_payload.get("confirmedByUser", False))
    processing_status = str(report_payload.get("processingStatus") or "").strip().lower()
    raw_values = report_payload.get("structuredValues")

    if not isinstance(raw_values, list) or len(raw_values) == 0:
        raise ValueError("No laboratory values are present on this report. Extract and confirm values first.")

    if require_confirmed and not (confirmed_by_user or processing_status == "confirmed"):
        raise ValueError(
            "Laboratory values have not been confirmed by a human reviewer. "
            "Review and confirm extracted values before requesting interpretation."
        )

    prepared_rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_values):
        item_id = str(item.get("itemId") or f"item_{idx}")
        test_name = str(item.get("testName") or "").strip()
        original_test_name = str(item.get("originalTestName") or test_name).strip()
        original_value_text = str(item.get("originalValueText") or "").strip()
        raw_val = item.get("value")

        # Preserve symbolic string vs numeric value transparently
        numeric_val: Optional[float] = None
        symbolic_value: Optional[str] = None
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            numeric_val = float(raw_val)
            reported_value_display = original_value_text or str(raw_val)
        elif isinstance(raw_val, str) and raw_val.strip():
            stripped_v = raw_val.strip()
            try:
                numeric_val = float(stripped_v)
                reported_value_display = original_value_text or stripped_v
            except ValueError:
                symbolic_value = stripped_v
                reported_value_display = original_value_text or stripped_v
        else:
            reported_value_display = original_value_text or ""
            if original_value_text and (
                _VALUE_SYMBOLIC_NUM_RE.match(original_value_text)
                or original_value_text.lower() in SYMBOLIC_QUALITATIVE_VALUES
            ):
                symbolic_value = original_value_text

        unit = str(item.get("unit")).strip() if item.get("unit") not in (None, "") else None
        original_unit = (
            str(item.get("originalUnit")).strip() if item.get("originalUnit") not in (None, "") else unit
        )
        ref_range = (
            str(item.get("referenceRange")).strip() if item.get("referenceRange") not in (None, "") else None
        )
        original_ref_range = (
            str(item.get("originalReferenceRange")).strip()
            if item.get("originalReferenceRange") not in (None, "")
            else ref_range
        )
        ref_low = item.get("referenceLow")
        ref_high = item.get("referenceHigh")
        reported_flag = (
            str(item.get("reportedFlag")).strip() if item.get("reportedFlag") not in (None, "") else None
        )
        review_status = str(item.get("reviewStatus") or "pending").strip().lower()
        item_confirmed = review_status == "confirmed" or confirmed_by_user

        confidence = item.get("confidence")
        confidence_level = str(item.get("confidenceLevel") or "unknown").strip().lower()
        low_confidence = (
            confidence is not None and isinstance(confidence, (int, float)) and float(confidence) < LOW_CONFIDENCE_THRESHOLD
        ) or confidence_level == "low"

        is_ambig, canonical_name, ambig_reason = _is_ambiguous_test_name(test_name)

        validation_issues: List[str] = []
        if require_confirmed and not item_confirmed:
            validation_issues.append("Laboratory row has not been confirmed during human review.")
        if is_ambig and ambig_reason:
            validation_issues.append(ambig_reason)
        if numeric_val is None and not symbolic_value:
            validation_issues.append("No numeric or symbolic value was provided for this test.")
        if numeric_val is not None and not unit and not symbolic_value:
            validation_issues.append(
                "Measurement unit is missing; numerical interpretation without units can be misleading."
            )
        if low_confidence:
            validation_issues.append(
                f"Document extraction confidence was low ({confidence if confidence is not None else 'unknown'}); "
                "verify value accuracy against the original lab sheet."
            )

        prepared_rows.append(
            {
                "itemId": item_id,
                "testName": test_name,
                "canonicalTestName": canonical_name or test_name,
                "originalTestName": original_test_name,
                "reportedValue": reported_value_display,
                "numericValue": numeric_val,
                "symbolicValue": symbolic_value,
                "originalValueText": original_value_text,
                "reportedUnit": unit,
                "originalUnit": original_unit,
                "referenceRange": ref_range,
                "originalReferenceRange": original_ref_range,
                "referenceLow": float(ref_low) if isinstance(ref_low, (int, float)) else None,
                "referenceHigh": float(ref_high) if isinstance(ref_high, (int, float)) else None,
                "reportedFlag": reported_flag,
                "pageNumber": int(item.get("pageNumber") or 1),
                "sourceSnippet": str(item.get("sourceSnippet") or ""),
                "extractionConfidence": float(confidence) if isinstance(confidence, (int, float)) else None,
                "confidenceLevel": confidence_level,
                "lowConfidence": low_confidence,
                "reviewStatus": review_status,
                "confirmed": item_confirmed,
                "isAmbiguous": is_ambig,
                "validationIssues": validation_issues,
            }
        )

    return {
        "reportId": report_id,
        "confirmedByUser": confirmed_by_user,
        "labDataVersion": compute_lab_data_version(report_payload),
        "preparedRows": prepared_rows,
    }


def categorize_lab_finding(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic rule-based comparison against report-provided reference range.
    Never infers universal normal ranges and never diagnoses disease.
    """
    if row.get("isAmbiguous"):
        return {
            "reportStatus": "unable_to_determine",
            "shortStatus": "unknown",
            "reason": "Laboratory test name is ambiguous; automatic range classification was withheld.",
            "conversionApplied": None,
            "nonDiagnosticNote": "An unrecognized or ambiguous laboratory label cannot be safely categorized.",
        }

    numeric_val = row.get("numericValue")
    symbolic_val = row.get("symbolicValue")
    reported_unit = row.get("reportedUnit")
    ref_range = row.get("referenceRange")
    ref_low = row.get("referenceLow")
    ref_high = row.get("referenceHigh")

    # Symbolic qualitative values or comparator values (<5, >100, negative, trace)
    if symbolic_val:
        comp_m = _VALUE_SYMBOLIC_NUM_RE.match(symbolic_val)
        if not comp_m:
            return {
                "reportStatus": "unable_to_determine",
                "shortStatus": "unknown",
                "reason": (
                    f"Reported value '{symbolic_val}' is qualitative or non-numeric; "
                    "automatic numeric range comparison is not applicable."
                ),
                "conversionApplied": None,
                "nonDiagnosticNote": "A qualitative or symbolic lab entry cannot be diagnosed in isolation.",
            }
        # Only safe partial comparison for symbolic inequalities when bounds are unambiguous
        op, sym_num_s = comp_m.group(1), comp_m.group(2)
        sym_num = float(sym_num_s)
        if ref_low is not None and ref_high is not None and ref_low <= ref_high:
            if op in ("<", "<=") and sym_num <= ref_low:
                return {
                    "reportStatus": "below_range",
                    "shortStatus": "low",
                    "reason": f"Reported '{symbolic_val}' is below the lower report limit ({ref_low}).",
                    "conversionApplied": None,
                    "nonDiagnosticNote": "Values below a reference range do not by themselves establish a diagnosis.",
                }
            if op in (">", ">=") and sym_num >= ref_high:
                return {
                    "reportStatus": "above_range",
                    "shortStatus": "high",
                    "reason": f"Reported '{symbolic_val}' exceeds the upper report limit ({ref_high}).",
                    "conversionApplied": None,
                    "nonDiagnosticNote": "Values above a reference range do not by themselves establish a diagnosis.",
                }
        return {
            "reportStatus": "unable_to_determine",
            "shortStatus": "unknown",
            "reason": f"Symbolic threshold value '{symbolic_val}' cannot be unambiguously positioned within the reference range.",
            "conversionApplied": None,
            "nonDiagnosticNote": "Symbolic values require clinician review with full laboratory method context.",
        }

    if numeric_val is None:
        return {
            "reportStatus": "unable_to_determine",
            "shortStatus": "unknown",
            "reason": "No numeric laboratory value is available for range comparison.",
            "conversionApplied": None,
            "nonDiagnosticNote": "Missing values prevent comparison against any reference interval.",
        }

    # Check if reference bounds exist and parse optional embedded unit in referenceRange string
    range_unit: Optional[str] = None
    comparator_only: Optional[Tuple[str, float]] = None

    if ref_range:
        int_m = _RANGE_INTERVAL_RE.match(ref_range)
        if int_m:
            parsed_low, parsed_high = float(int_m.group(1)), float(int_m.group(2))
            range_unit = int_m.group(3).strip() or None
            if ref_low is None:
                ref_low = parsed_low
            if ref_high is None:
                ref_high = parsed_high
        else:
            comp_m = _RANGE_COMP_RE.match(ref_range)
            if comp_m:
                comparator_only = (comp_m.group(1), float(comp_m.group(2)))
                range_unit = comp_m.group(3).strip() or None

    # Unit compatibility guard: do NOT compare apples to oranges unless explicit conversion applies
    val_for_compare = numeric_val
    conversion_note: Optional[str] = None

    val_u_norm = _normalize_unit_str(reported_unit)
    ref_u_norm = _normalize_unit_str(range_unit)

    if not reported_unit:
        return {
            "reportStatus": "unable_to_determine",
            "shortStatus": "unknown",
            "reason": "Measurement unit is missing; cannot verify unit compatibility with a reference range.",
            "conversionApplied": None,
            "nonDiagnosticNote": "Numerical comparison without an explicit unit is unsafe.",
        }

    if ref_u_norm and val_u_norm and val_u_norm != ref_u_norm:
        conv = EXPLICIT_UNIT_CONVERSIONS.get((val_u_norm, ref_u_norm))
        if conv:
            factor, note = conv
            val_for_compare = numeric_val * factor
            conversion_note = f"{note} (Original {numeric_val} {reported_unit} preserved.)"
        else:
            return {
                "reportStatus": "unable_to_determine",
                "shortStatus": "unknown",
                "reason": (
                    f"Reported unit '{reported_unit}' is incompatible with reference range unit '{range_unit}'."
                ),
                "conversionApplied": None,
                "nonDiagnosticNote": "Incompatible units prevent safe comparison without validated laboratory conversion factors.",
            }

    if comparator_only is not None:
        op, limit_val = comparator_only
        is_normal = (
            (op == "<" and val_for_compare < limit_val)
            or (op == "<=" and val_for_compare <= limit_val)
            or (op == ">" and val_for_compare > limit_val)
            or (op == ">=" and val_for_compare >= limit_val)
        )
        if is_normal:
            return {
                "reportStatus": "within_range",
                "shortStatus": "normal",
                "reason": f"Value satisfies the report threshold ({ref_range}).",
                "conversionApplied": conversion_note,
                "nonDiagnosticNote": "A result within a reference interval does not guarantee absence of clinical conditions.",
            }
        status = "above_range" if op in ("<", "<=") else "below_range"
        short = "high" if status == "above_range" else "low"
        return {
            "reportStatus": status,
            "shortStatus": short,
            "reason": f"Value falls outside the report threshold ({ref_range}).",
            "conversionApplied": conversion_note,
            "nonDiagnosticNote": "Values outside a reference range do not automatically indicate disease.",
        }

    if ref_low is None or ref_high is None:
        return {
            "reportStatus": "unable_to_determine",
            "shortStatus": "unknown",
            "reason": "No valid reference interval was provided on this report; universal ranges are not assumed.",
            "conversionApplied": None,
            "nonDiagnosticNote": "Reference intervals vary by laboratory assay, age, sex, and physiological state.",
        }

    if ref_low > ref_high:
        return {
            "reportStatus": "unable_to_determine",
            "shortStatus": "unknown",
            "reason": f"Reported reference bounds ({ref_low} to {ref_high}) are inconsistent (lower bound exceeds upper bound).",
            "conversionApplied": None,
            "nonDiagnosticNote": "Inconsistent reference range metadata cannot support automated categorization.",
        }

    if val_for_compare < ref_low:
        return {
            "reportStatus": "below_range",
            "shortStatus": "low",
            "reason": f"Value falls below the report reference range ({ref_low}–{ref_high}).",
            "conversionApplied": conversion_note,
            "nonDiagnosticNote": "A result below the reported reference interval does not by itself establish a diagnosis.",
        }
    if val_for_compare > ref_high:
        return {
            "reportStatus": "above_range",
            "shortStatus": "high",
            "reason": f"Value exceeds the report reference range ({ref_low}–{ref_high}).",
            "conversionApplied": conversion_note,
            "nonDiagnosticNote": "A result above the reported reference interval does not by itself indicate disease.",
        }
    return {
        "reportStatus": "within_range",
        "shortStatus": "normal",
        "reason": f"Value falls within the report reference range ({ref_low}–{ref_high}).",
        "conversionApplied": conversion_note,
        "nonDiagnosticNote": "A result within a reference interval does not rule out underlying medical conditions.",
    }


def _tokens_for_relevance(name: str) -> List[str]:
    clean = re.sub(r"[^a-zA-Z0-9\s]", " ", name.lower()).split()
    stop = {"count", "test", "level", "levels", "blood", "serum", "total", "percentage"}
    core = [t for t in clean if len(t) >= 2 and t not in stop]
    return core or clean


def retrieve_finding_evidence(
    row: Dict[str, Any],
    context: Dict[str, Any],
    rag_store=None,
    top_k: int = 4,
    min_score: float = MIN_EVIDENCE_SCORE,
) -> Dict[str, Any]:
    """
    Query existing Stage 6 FAISS vector store for a validated lab finding.
    Detects empty index, low-relevance hits, and potentially conflicting claims cleanly.
    """
    store = rag_store or get_rag_store()
    test_label = row.get("canonicalTestName") or row.get("testName") or ""
    status_phrase = {
        "below_range": "low below normal causes meaning",
        "above_range": "high elevated above normal causes meaning",
        "within_range": "normal reference result meaning overview",
        "unable_to_determine": "laboratory test overview interpretation meaning",
    }.get(context.get("reportStatus", "unable_to_determine"), "laboratory test overview")

    query_parts = [test_label, status_phrase]
    if row.get("reportedUnit"):
        query_parts.append(str(row["reportedUnit"]))
    query = " ".join(p for p in query_parts if p).strip()

    raw = store.retrieve(query=query, top_k=top_k, mode="vector")
    retrieved_at = datetime.now(timezone.utc).isoformat()

    if raw.get("indexEmpty"):
        return {
            "query": query,
            "indexEmpty": True,
            "evidenceSufficient": False,
            "conflictingSignals": False,
            "reason": "Medical knowledge base vector index is empty.",
            "chunks": [],
        }

    key_terms = _tokens_for_relevance(test_label)
    qualified: List[Dict[str, Any]] = []
    for item in raw.get("results") or []:
        score = float(item.get("relevanceScore", 0.0))
        haystack = f"{item.get('source', {}).get('title', '')} {item.get('text', '')}".lower()
        term_match = any(t in haystack for t in key_terms) if key_terms else True
        if score >= min_score and term_match:
            qualified.append(
                {
                    "source_id": item["source"]["sourceId"],
                    "source_title": item["source"]["title"],
                    "source_organization": item["source"].get("organizationOrAuthor", ""),
                    "source_url": item["source"]["url"],
                    "chunk_id": item["chunkId"],
                    "section": item["metadata"].get("sectionTitle") or "",
                    "page_number": item["metadata"].get("pageNumber"),
                    "retrieval_method": raw.get("mode", "vector"),
                    "retrieval_score": round(score, 4),
                    "score_type": raw.get("scoreType", "cosine_similarity"),
                    "retrieval_timestamp": retrieved_at,
                    "text": item["text"],
                    "supporting_excerpt": item["text"][:260].strip(),
                }
            )

    if not qualified:
        return {
            "query": query,
            "indexEmpty": False,
            "evidenceSufficient": False,
            "conflictingSignals": False,
            "reason": (
                f"No medical knowledge passages matched '{test_label}' above the retrieval relevance floor ({min_score:.2f})."
            ),
            "chunks": [],
        }

    # Lightweight contradiction heuristic across retrieved sources (e.g., opposing threshold claims)
    distinct_sources = {c["source_id"] for c in qualified}
    combined_lower = " ".join(c["text"].lower() for c in qualified)
    conflicting = (
        len(distinct_sources) > 1
        and "always" in combined_lower
        and ("never" in combined_lower or "does not" in combined_lower or "contradict" in combined_lower)
    )

    return {
        "query": query,
        "indexEmpty": False,
        "evidenceSufficient": True,
        "conflictingSignals": conflicting,
        "reason": (
            "Multiple sources retrieved; note potential variation across clinical references."
            if conflicting
            else "Relevant reference passages retrieved from curated Stage 6 corpus."
        ),
        "chunks": qualified,
        "scoreDisclaimer": EVIDENCE_DISCLAIMER,
    }
