from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from pymongo import ASCENDING, DESCENDING, ReturnDocument

from .api_errors import ApiError
from .auth_service import assert_report_access
from .db import get_collection, is_persistence_ready
from .file_storage import (
    ALLOWED_MIME_TO_TYPE,
    resolve_safe_stored_path,
    safe_delete_stored_file,
)
from .interpretation_eval import STAGE7_EVAL_JSON_PATH, run_stage7_evaluation
from .interpretation_service import answer_report_question, interpret_lab_report
from .llm_provider import get_llm_status, test_llm_connection
from .ocr_extraction import extract_and_parse_report

REPORT_STATUSES = [
    "uploaded",
    "processing",
    "text_extracted",
    "values_extracted",
    "needs_review",
    "confirmed",
    "failed",
]

_active_generations_lock = threading.Lock()
_active_generations: set[str] = set()

_REF_RANGE_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:-|to)\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(val: Any) -> Any:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
        return val.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return val


def _strip_mongo_id(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not doc:
        return None
    return {k: v for k, v in doc.items() if k != "_id"}


def _clean_structured_value(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    for dt_field in ("editedAt", "confirmedAt"):
        if dt_field in out:
            out[dt_field] = _iso(out[dt_field])
    return out


def _persistence_unavailable_error(context: str = "save or view reports") -> ApiError:
    return ApiError(
        f"Database persistence is unavailable. Configure and start MongoDB to {context}.",
        status_code=503,
        code="PERSISTENCE_UNAVAILABLE",
    )


def _parse_reference_bounds(reference_range: Any) -> Tuple[Optional[float], Optional[float]]:
    if not reference_range:
        return None, None
    normalized = str(reference_range).replace("\u2013", "-").replace("\u2014", "-").replace(",", "")
    match = _REF_RANGE_PATTERN.search(normalized)
    if not match:
        return None, None
    try:
        low = float(match.group(1))
        high = float(match.group(2))
        if math.isfinite(low) and math.isfinite(high):
            return low, high
    except ValueError:
        pass
    return None, None


def _recalculate_reported_flag(
    value: Optional[float],
    reference_range: Optional[str],
    ref_low: Optional[float],
    ref_high: Optional[float],
    supplied_flag: Optional[str],
) -> Optional[str]:
    if ref_low is not None or ref_high is not None:
        low, high = ref_low, ref_high
    else:
        low, high = _parse_reference_bounds(reference_range)
    if value is None or (low is None and high is None):
        return supplied_flag
    if low is not None and value < low:
        return "Low"
    if high is not None and value > high:
        return "High"
    return "Normal"


def serialize_report(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    raw = _strip_mongo_id(doc)
    if not raw:
        return None
    structured = [_clean_structured_value(r) for r in (raw.get("structuredValues") or []) if isinstance(r, dict)]
    return {
        "reportId": raw.get("reportId"),
        "ownerId": raw.get("ownerId"),
        "originalFilename": raw.get("originalFilename"),
        "fileType": raw.get("fileType"),
        "mimeType": raw.get("mimeType"),
        "fileSize": raw.get("fileSize"),
        "storageRef": raw.get("storageName"),
        "processingStatus": raw.get("processingStatus"),
        "uploadTimestamp": _iso(raw.get("uploadTimestamp") or raw.get("createdAt")),
        "extractedText": raw.get("extractedText"),
        "extractionMeta": raw.get("extractionMeta"),
        "structuredValues": structured,
        "validationInfo": raw.get("validationInfo")
        or {
            "fileSignatureVerified": True,
            "ocrAvailable": True,
            "extractionAvailable": True,
            "interpretationAvailable": False,
        },
        "confirmedByUser": bool(raw.get("confirmedByUser")),
        "confirmedAt": _iso(raw.get("confirmedAt")),
        "analysisResults": raw.get("analysisResults"),
        "latestInterpretationId": raw.get("latestInterpretationId"),
        "latestInterpretationStatus": raw.get("latestInterpretationStatus"),
        "errorInfo": raw.get("errorInfo"),
        "createdAt": _iso(raw.get("createdAt")),
        "updatedAt": _iso(raw.get("updatedAt")),
    }


def _sanitize_provider_meta(meta: Any) -> Dict[str, Any]:
    if not isinstance(meta, dict):
        return {
            "configured": False,
            "available": False,
            "provider": "unconfigured",
            "model": "none",
            "apiKeyPresent": False,
            "connectionStatus": "not_configured",
            "lastErrorCategory": None,
            "reason": "",
        }
    out: Dict[str, Any] = {
        "configured": bool(meta.get("configured")),
        "available": bool(meta.get("available")),
        "provider": str(meta.get("provider") or "unconfigured"),
        "model": str(meta.get("model") or "none"),
        "apiKeyPresent": bool(meta.get("apiKeyPresent")),
        "connectionStatus": str(
            meta.get("connectionStatus") or ("configured" if meta.get("available") else "not_configured")
        ),
        "lastErrorCategory": str(meta["lastErrorCategory"]) if meta.get("lastErrorCategory") else None,
        "reason": str(meta.get("reason") or ""),
    }
    if meta.get("runtimeError"):
        out["runtimeError"] = str(meta["runtimeError"])
    return out


def compute_lab_data_version(report: Dict[str, Any]) -> str:
    canonical_items = [
        {
            "itemId": row.get("itemId") or "",
            "testName": str(row.get("testName") or "").strip(),
            "value": row.get("value"),
            "originalValueText": str(row.get("originalValueText") or "").strip(),
            "unit": row.get("unit"),
            "referenceRange": row.get("referenceRange"),
            "reportedFlag": row.get("reportedFlag"),
            "reviewStatus": row.get("reviewStatus") or "pending",
        }
        for row in (report.get("structuredValues") or [])
        if isinstance(row, dict)
    ]
    payload = json.dumps(
        {
            "reportId": report.get("reportId") or "",
            "confirmedByUser": bool(report.get("confirmedByUser")),
            "items": canonical_items,
        },
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def serialize_interpretation(
    doc: Optional[Dict[str, Any]], current_lab_version: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    raw = _strip_mongo_id(doc)
    if not raw:
        return None
    version_mismatch = bool(
        current_lab_version and raw.get("labDataVersion") and raw.get("labDataVersion") != current_lab_version
    )
    is_stale = bool(raw.get("isStale") or version_mismatch)
    stale_reason = (
        raw.get("staleReason") or "Laboratory values changed after this interpretation was generated."
        if is_stale
        else ""
    )
    return {
        "interpretationId": raw.get("interpretationId"),
        "reportId": raw.get("reportId"),
        "ownerId": raw.get("ownerId"),
        "labDataVersion": raw.get("labDataVersion"),
        "overallStatus": raw.get("overallStatus"),
        "generationMode": raw.get("generationMode"),
        "coverageMeta": raw.get("coverageMeta"),
        "llmCalled": bool(raw.get("llmCalled")),
        "providerMeta": _sanitize_provider_meta(raw.get("providerMeta")),
        "counts": raw.get("counts") or {},
        "reportSummary": raw.get("reportSummary") or {},
        "findings": raw.get("findings") if isinstance(raw.get("findings"), list) else [],
        "panelEvidence": raw.get("panelEvidence") if isinstance(raw.get("panelEvidence"), list) else [],
        "retrievalDisclaimer": raw.get("retrievalDisclaimer") or "",
        "validationMeta": raw.get("validationMeta") or {},
        "isStale": is_stale,
        "staleReason": stale_reason,
        "errorMessage": raw.get("errorMessage") or "",
        "generatedAt": _iso(raw.get("generatedAt") or raw.get("createdAt")),
        "createdAt": _iso(raw.get("createdAt")),
    }


def _mark_interpretations_stale(report_id: str, reason: str) -> None:
    interps = get_collection("interpretations")
    if interps is None:
        return
    interps.update_many(
        {"reportId": report_id.strip(), "isStale": {"$ne": True}},
        {
            "$set": {
                "isStale": True,
                "staleReason": reason or "Laboratory values were updated after this interpretation was generated.",
                "updatedAt": _utcnow(),
            }
        },
    )


def _delete_report_interpretations(report_id: str) -> None:
    interps = get_collection("interpretations")
    if interps is None:
        return
    interps.delete_many({"reportId": report_id.strip()})


def create_report_record(
    original_filename: str,
    mime_type: str,
    file_size: int,
    storage_name: str,
    owner_id: Optional[str] = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        safe_delete_stored_file(storage_name)
        raise _persistence_unavailable_error("save or view reports")

    rule = ALLOWED_MIME_TO_TYPE.get(mime_type)
    if not rule:
        safe_delete_stored_file(storage_name)
        raise ApiError("Unsupported file MIME type.", status_code=400, code="INVALID_FILE_TYPE")

    reports = get_collection("reports")
    assert reports is not None
    now = _utcnow()
    doc: Dict[str, Any] = {
        "reportId": f"rep_{uuid.uuid4()}",
        "ownerId": owner_id,
        "originalFilename": original_filename,
        "fileType": str(rule["fileType"]),
        "mimeType": mime_type,
        "fileSize": int(file_size),
        "storageName": storage_name,
        "processingStatus": "uploaded",
        "uploadTimestamp": now,
        "extractedText": None,
        "extractionMeta": None,
        "structuredValues": [],
        "validationInfo": {
            "fileSignatureVerified": True,
            "ocrAvailable": True,
            "extractionAvailable": True,
            "interpretationAvailable": False,
            "totalExtractedCount": 0,
            "needsReviewCount": 0,
            "confirmedCount": 0,
            "notes": "Document uploaded and stored safely. Ready for text extraction and structured review.",
        },
        "confirmedByUser": False,
        "confirmedAt": None,
        "analysisResults": None,
        "latestInterpretationId": None,
        "latestInterpretationStatus": None,
        "errorInfo": None,
        "createdAt": now,
        "updatedAt": now,
    }
    try:
        reports.insert_one(doc)
        return serialize_report(doc)  # type: ignore[return-value]
    except Exception:
        safe_delete_stored_file(storage_name)
        raise


def list_report_records(
    search: str = "",
    status: str = "all",
    sort: str = "newest",
    page: int = 1,
    limit: int = 20,
    current_user: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("save or view reports")

    reports = get_collection("reports")
    assert reports is not None

    filt: Dict[str, Any] = {}
    if current_user is not None:
        role = current_user.get("role") or "user"
        uid = current_user.get("id")
        if role == "user":
            filt["ownerId"] = uid
        elif role == "researcher":
            # Researchers see their own reports and legacy reports without ownerId
            filt["$or"] = [
                {"ownerId": uid},
                {"ownerId": None},
                {"ownerId": {"$exists": False}},
            ]
        # Admins see all reports

    clean_search = str(search or "").strip()
    if clean_search:
        filt["originalFilename"] = {"$regex": re.escape(clean_search), "$options": "i"}

    clean_status = str(status or "").strip()
    if clean_status and clean_status != "all":
        if clean_status not in REPORT_STATUSES:
            raise ApiError(f"Invalid status filter: {clean_status}", status_code=400, code="INVALID_FILTER")
        filt["processingStatus"] = clean_status

    sort_dir = ASCENDING if sort == "oldest" else DESCENDING
    safe_page = max(1, int(page or 1))
    safe_limit = min(50, max(1, int(limit or 20)))
    skip = (safe_page - 1) * safe_limit

    total = reports.count_documents(filt)
    cursor = (
        reports.find(filt)
        .sort([("uploadTimestamp", sort_dir), ("createdAt", sort_dir)])
        .skip(skip)
        .limit(safe_limit)
    )
    docs = [serialize_report(d) for d in cursor]
    return {
        "reports": docs,
        "pagination": {
            "page": safe_page,
            "limit": safe_limit,
            "total": total,
            "totalPages": max(1, math.ceil(total / safe_limit)),
        },
    }


def get_report_record_by_id(report_id: str, current_user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("save or view reports")
    reports = get_collection("reports")
    assert reports is not None
    doc = reports.find_one({"reportId": str(report_id or "").strip()})
    if not doc:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, doc)
    return serialize_report(doc)  # type: ignore[return-value]


def delete_report_record(report_id: str, current_user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("save or view reports")
    reports = get_collection("reports")
    assert reports is not None
    clean_id = str(report_id or "").strip()
    existing = reports.find_one({"reportId": clean_id})
    if not existing:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, existing)
    doc = reports.find_one_and_delete({"reportId": clean_id})
    if not doc:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    _delete_report_interpretations(clean_id)
    file_deleted = safe_delete_stored_file(str(doc.get("storageName") or ""))
    return {
        "deleted": True,
        "reportId": doc.get("reportId"),
        "fileRemoved": file_deleted,
    }


def extract_report_data(report_id: str, ocr_fn=None, current_user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("extract reports")
    reports = get_collection("reports")
    assert reports is not None
    clean_id = str(report_id or "").strip()
    existing = reports.find_one({"reportId": clean_id})
    if not existing:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, existing)

    reports.find_one_and_update(
        {"reportId": clean_id},
        {"$set": {"processingStatus": "processing", "errorInfo": None, "updatedAt": _utcnow()}},
    )

    run_ocr = ocr_fn or extract_and_parse_report
    try:
        file_path = resolve_safe_stored_path(str(existing.get("storageName") or ""))
        if not file_path.exists():
            raise ApiError("Stored report file could not be found on server.", status_code=404, code="FILE_MISSING")
        file_bytes = file_path.read_bytes()
        ocr_result = run_ocr(file_bytes, str(existing.get("mimeType") or ""))

        structured_values = ocr_result.get("structuredValues") if isinstance(ocr_result.get("structuredValues"), list) else []
        needs_review_count = sum(1 for v in structured_values if v.get("reviewStatus") == "needs_review")
        raw_text = ocr_result.get("rawText") if isinstance(ocr_result.get("rawText"), str) else ""

        next_status = "text_extracted"
        if structured_values:
            next_status = "needs_review" if needs_review_count > 0 else "values_extracted"
        elif raw_text.strip():
            next_status = "needs_review"

        now = _utcnow()
        updated = reports.find_one_and_update(
            {"reportId": clean_id},
            {
                "$set": {
                    "processingStatus": next_status,
                    "extractedText": raw_text,
                    "extractionMeta": {
                        "extractionMethod": ocr_result.get("extractionMethod") or "unknown",
                        "ocrEngine": ocr_result.get("ocrEngine") or "unknown",
                        "pageCount": ocr_result.get("pageCount") or 1,
                        "pages": ocr_result.get("pages") or [],
                        "ambiguousLines": ocr_result.get("ambiguousLines") or [],
                        "classificationSummary": ocr_result.get("classificationSummary"),
                        "extractionSummary": ocr_result.get("summary"),
                        "extractedAt": ocr_result.get("extractedAt") or _iso(now),
                        "disclaimer": ocr_result.get("disclaimer") or "",
                    },
                    "structuredValues": structured_values,
                    "confirmedByUser": False,
                    "confirmedAt": None,
                    "validationInfo": {
                        "fileSignatureVerified": True,
                        "ocrAvailable": True,
                        "extractionAvailable": True,
                        "interpretationAvailable": True,
                        "totalExtractedCount": len(structured_values),
                        "needsReviewCount": needs_review_count,
                        "confirmedCount": 0,
                        "notes": (
                            "Extraction complete. Review and confirm values to enable Stage 7 evidence-grounded interpretation."
                            if structured_values
                            else "Text extracted, but no structured laboratory rows were automatically parsed. You may add rows manually or re-upload a clearer scan."
                        ),
                    },
                    "errorInfo": None,
                    "updatedAt": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        _mark_interpretations_stale(clean_id, "Report document was re-extracted after interpretation was generated.")
        return serialize_report(updated)  # type: ignore[return-value]
    except Exception as exc:
        code = exc.code if isinstance(exc, ApiError) and exc.code else "EXTRACTION_ERROR"
        msg = exc.message if isinstance(exc, ApiError) else str(exc) or "Document extraction failed."
        reports.find_one_and_update(
            {"reportId": clean_id},
            {
                "$set": {
                    "processingStatus": "failed",
                    "errorInfo": {
                        "code": code,
                        "message": msg,
                        "failedAt": _iso(_utcnow()),
                    },
                    "updatedAt": _utcnow(),
                }
            },
        )
        if isinstance(exc, ApiError):
            raise
        if isinstance(exc, ValueError):
            raise ApiError(str(exc), status_code=422, code="OCR_EXTRACTION_FAILED") from exc
        raise ApiError("Document OCR extraction failed due to an internal processing error.", status_code=500, code="OCR_EXTRACTION_FAILED") from exc


def _parse_optional_finite_number(raw: Any, field_name: str, row_idx: int, test_name: str) -> Optional[float]:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        num = float(raw)
    except (TypeError, ValueError) as exc:
        raise ApiError(
            f"Row {row_idx + 1} ({test_name}): {field_name} must be a valid finite number or blank.",
            status_code=400,
            code="INVALID_LAB_VALUE",
        ) from exc
    if not math.isfinite(num):
        raise ApiError(
            f"Row {row_idx + 1} ({test_name}): {field_name} must be a valid finite number or blank.",
            status_code=400,
            code="INVALID_LAB_VALUE",
        )
    return num


def _optional_trimmed_str(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).strip()
    return text if text != "" else None


def update_report_structured_values(
    report_id: str,
    payload: Dict[str, Any],
    current_user: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("update reports")
    reports = get_collection("reports")
    assert reports is not None
    clean_id = str(report_id or "").strip()
    existing = reports.find_one({"reportId": clean_id})
    if not existing:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, existing)

    incoming_items = payload.get("values") if isinstance(payload, dict) else None
    if not isinstance(incoming_items, list):
        raise ApiError("Request body must include a values array.", status_code=400, code="INVALID_VALUES_PAYLOAD")

    existing_by_id = {v.get("itemId"): v for v in (existing.get("structuredValues") or []) if isinstance(v, dict)}
    now = _utcnow()
    sanitized_values: List[Dict[str, Any]] = []

    for idx, item in enumerate(incoming_items):
        if not isinstance(item, dict):
            raise ApiError(f"Row {idx + 1}: invalid row object.", status_code=400, code="INVALID_LAB_ROW")
        prev = existing_by_id.get(item.get("itemId")) if item.get("itemId") else None
        test_name = str(item.get("testName") or "").strip()
        if not test_name:
            raise ApiError(f"Row {idx + 1}: testName is required.", status_code=400, code="INVALID_LAB_ROW")

        parsed_value = _parse_optional_finite_number(item.get("value"), "value", idx, test_name)
        ref_low = _parse_optional_finite_number(item.get("referenceLow"), "referenceLow", idx, test_name)
        ref_high = _parse_optional_finite_number(item.get("referenceHigh"), "referenceHigh", idx, test_name)
        if ref_low is not None and ref_high is not None and ref_low > ref_high:
            raise ApiError(
                f"Row {idx + 1} ({test_name}): referenceLow cannot exceed referenceHigh.",
                status_code=400,
                code="INVALID_REFERENCE_RANGE",
            )

        unit = _optional_trimmed_str(item.get("unit"))
        reference_range = _optional_trimmed_str(item.get("referenceRange"))
        supplied_flag = _optional_trimmed_str(item.get("reportedFlag"))
        reported_flag = _recalculate_reported_flag(parsed_value, reference_range, ref_low, ref_high, supplied_flag)

        if prev:
            changed = (
                prev.get("testName") != test_name
                or prev.get("value") != parsed_value
                or (prev.get("unit") or None) != unit
                or (prev.get("referenceRange") or None) != reference_range
                or (prev.get("reportedFlag") or None) != reported_flag
            )
            next_reason_details: List[Dict[str, str]] = []
            if parsed_value is None:
                next_reason_details.append({"code": "missing_result", "label": "Result missing", "explanation": "Numeric value is blank."})
            if unit is None:
                next_reason_details.append({"code": "missing_unit", "label": "Unit missing", "explanation": "Unit is blank."})
            if reference_range is None:
                next_reason_details.append({"code": "missing_reference_range", "label": "Reference range missing", "explanation": "Reference range is blank."})
            next_reasons = [d["explanation"] for d in next_reason_details]
            next_review_status = ("needs_review" if next_reason_details else "extracted") if changed else prev.get("reviewStatus", "extracted")
            if next_review_status == "confirmed" and changed:
                next_review_status = "extracted"

            sanitized_values.append(
                {
                    "itemId": prev.get("itemId"),
                    "testName": test_name,
                    "normalizedTestName": prev.get("normalizedTestName"),
                    "originalTestName": prev.get("originalTestName", ""),
                    "value": parsed_value,
                    "originalValueText": prev.get("originalValueText", ""),
                    "unit": unit,
                    "originalUnit": prev.get("originalUnit"),
                    "referenceRange": reference_range,
                    "originalReferenceRange": prev.get("originalReferenceRange"),
                    "referenceLow": ref_low,
                    "referenceHigh": ref_high,
                    "reportedFlag": reported_flag,
                    "classification": prev.get("classification") or "lab_result",
                    "confidence": prev.get("confidence"),
                    "confidenceLevel": prev.get("confidenceLevel", "unknown"),
                    "confidenceBasis": prev.get("confidenceBasis"),
                    "sourceSnippet": prev.get("sourceSnippet", ""),
                    "pageNumber": prev.get("pageNumber", 1),
                    "extractionMethod": prev.get("extractionMethod", "unknown"),
                    "reviewStatus": next_review_status,
                    "reviewReasons": next_reasons if changed else (prev.get("reviewReasons") or []),
                    "reviewReasonDetails": next_reason_details if changed else (prev.get("reviewReasonDetails") or []),
                    "userEdited": bool(prev.get("userEdited") or changed),
                    "userAdded": bool(prev.get("userAdded")),
                    "editedAt": now if changed else prev.get("editedAt"),
                    "confirmedAt": None if changed else prev.get("confirmedAt"),
                }
            )
        else:
            manual_details = [{"code": "manual_entry", "label": "Manual entry", "explanation": "Added manually during review."}]
            if parsed_value is None:
                manual_details.append({"code": "missing_result", "label": "Result missing", "explanation": "Numeric value is blank."})
            sanitized_values.append(
                {
                    "itemId": item.get("itemId") or f"lab_usr_{uuid.uuid4().hex[:12]}",
                    "testName": test_name,
                    "normalizedTestName": None,
                    "originalTestName": str(item.get("originalTestName") or ""),
                    "value": parsed_value,
                    "originalValueText": str(item.get("originalValueText") or ""),
                    "unit": unit,
                    "originalUnit": None,
                    "referenceRange": reference_range,
                    "originalReferenceRange": None,
                    "referenceLow": ref_low,
                    "referenceHigh": ref_high,
                    "reportedFlag": reported_flag,
                    "classification": "lab_result",
                    "confidence": None,
                    "confidenceLevel": "manual",
                    "confidenceBasis": {"reason": "Manually added by user during review."},
                    "sourceSnippet": str(item.get("sourceSnippet") or ""),
                    "pageNumber": int(item.get("pageNumber") or 1),
                    "extractionMethod": "manual_user_entry",
                    "reviewStatus": "needs_review" if parsed_value is None else "extracted",
                    "reviewReasons": [d["explanation"] for d in manual_details],
                    "reviewReasonDetails": manual_details,
                    "userEdited": True,
                    "userAdded": True,
                    "editedAt": now,
                    "confirmedAt": None,
                }
            )

    needs_review_count = sum(1 for v in sanitized_values if v.get("reviewStatus") == "needs_review")
    next_doc_status = "needs_review" if needs_review_count > 0 else "values_extracted"

    updated = reports.find_one_and_update(
        {"reportId": clean_id},
        {
            "$set": {
                "structuredValues": sanitized_values,
                "processingStatus": next_doc_status,
                "confirmedByUser": False,
                "confirmedAt": None,
                "validationInfo.totalExtractedCount": len(sanitized_values),
                "validationInfo.needsReviewCount": needs_review_count,
                "validationInfo.confirmedCount": 0,
                "validationInfo.notes": "User edits saved; original extracted text and raw values remain preserved. Confirm when ready.",
                "updatedAt": now,
            }
        },
        return_document=ReturnDocument.AFTER,
    )
    _mark_interpretations_stale(clean_id, "Laboratory values were edited after this interpretation was generated.")
    return serialize_report(updated)  # type: ignore[return-value]


def confirm_report_extraction(report_id: str, current_user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("confirm reports")
    reports = get_collection("reports")
    assert reports is not None
    clean_id = str(report_id or "").strip()
    existing = reports.find_one({"reportId": clean_id})
    if not existing:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, existing)

    now = _utcnow()
    confirmed_values = [
        {**v, "reviewStatus": "confirmed", "reviewReasons": [], "confirmedAt": now}
        for v in (existing.get("structuredValues") or [])
        if isinstance(v, dict)
    ]
    updated = reports.find_one_and_update(
        {"reportId": clean_id},
        {
            "$set": {
                "structuredValues": confirmed_values,
                "processingStatus": "confirmed",
                "confirmedByUser": True,
                "confirmedAt": now,
                "validationInfo.totalExtractedCount": len(confirmed_values),
                "validationInfo.needsReviewCount": 0,
                "validationInfo.interpretationAvailable": True,
                "validationInfo.confirmedCount": len(confirmed_values),
                "validationInfo.notes": "User reviewed and confirmed extracted values. Ready for Stage 7 evidence-grounded interpretation.",
                "updatedAt": now,
            }
        },
        return_document=ReturnDocument.AFTER,
    )
    _mark_interpretations_stale(clean_id, "Laboratory values were re-confirmed; regenerate interpretation if inputs changed.")
    return serialize_report(updated)  # type: ignore[return-value]


def get_interpretation_provider_status() -> Dict[str, Any]:
    try:
        res = get_llm_status()
        return {"serviceAvailable": True, **_sanitize_provider_meta(res)}
    except Exception as exc:
        return {
            "serviceAvailable": False,
            "configured": False,
            "available": False,
            "provider": "unavailable",
            "model": "none",
            "apiKeyPresent": False,
            "connectionStatus": "connection_failed",
            "lastErrorCategory": "service_unavailable",
            "reason": str(exc) or "Python ML service unavailable.",
        }


def test_interpretation_provider_connection() -> Dict[str, Any]:
    return test_llm_connection()


def fetch_stage7_evaluation() -> Dict[str, Any]:
    if not STAGE7_EVAL_JSON_PATH.exists():
        raise ApiError("Stage 7 evaluation report not generated yet.", status_code=404, code="EVALUATION_NOT_FOUND")
    return json.loads(STAGE7_EVAL_JSON_PATH.read_text(encoding="utf-8"))


def run_stage7_evaluation_sync() -> Dict[str, Any]:
    return run_stage7_evaluation(None, True)


def chat_with_report(
    report_id: str,
    payload: Dict[str, Any],
    chat_fn=None,
    current_user: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("use report chat")
    reports = get_collection("reports")
    interps = get_collection("interpretations")
    assert reports is not None

    clean_id = str(report_id or "").strip()
    question = str(payload.get("question") or "").strip()
    if not clean_id:
        raise ApiError("Report ID is required.", status_code=400, code="INVALID_REPORT_ID")
    if not question:
        raise ApiError("Question is required.", status_code=400, code="CHAT_QUESTION_REQUIRED")

    report = reports.find_one({"reportId": clean_id})
    if not report:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, report)
    if not report.get("confirmedByUser") or report.get("processingStatus") != "confirmed":
        raise ApiError(
            "Confirm the extracted laboratory values before using report chat.",
            status_code=400,
            code="REPORT_VALUES_UNCONFIRMED",
        )

    report_summary: Dict[str, Any] = {}
    if interps is not None:
        latest = interps.find_one({"reportId": clean_id}, sort=[("generatedAt", DESCENDING)])
        if latest and isinstance(latest.get("reportSummary"), dict):
            report_summary = latest["reportSummary"]

    run_chat = chat_fn or answer_report_question
    try:
        return run_chat(
            {
                "reportId": clean_id,
                "confirmedByUser": True,
                "processingStatus": "confirmed",
                "structuredValues": report.get("structuredValues") or [],
                "reportSummary": report_summary,
                "question": question,
                "conversationContext": payload.get("conversationContext") if isinstance(payload.get("conversationContext"), list) else [],
            }
        )
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400, code="CHAT_VALIDATION_ERROR") from exc


def generate_interpretation_for_report(
    report_id: str,
    interpret_fn=None,
    current_user: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("store interpretations")
    reports = get_collection("reports")
    interps = get_collection("interpretations")
    assert reports is not None and interps is not None

    clean_id = str(report_id or "").strip()
    if not clean_id:
        raise ApiError("Report ID is required.", status_code=400, code="INVALID_REPORT_ID")

    report = reports.find_one({"reportId": clean_id})
    if not report:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, report)

    with _active_generations_lock:
        if clean_id in _active_generations:
            raise ApiError(
                "An interpretation request is already in progress for this report.",
                status_code=409,
                code="INTERPRETATION_IN_PROGRESS",
            )
        _active_generations.add(clean_id)

    try:

        structured_values = report.get("structuredValues") or []
        if not isinstance(structured_values, list) or len(structured_values) == 0:
            raise ApiError(
                "No extracted laboratory values exist on this report. Extract and confirm values first.",
                status_code=400,
                code="NO_LAB_VALUES",
            )
        if not report.get("confirmedByUser") and report.get("processingStatus") != "confirmed":
            raise ApiError(
                "Laboratory values must be reviewed and confirmed by the user before interpretation.",
                status_code=400,
                code="REPORT_VALUES_UNCONFIRMED",
            )

        lab_data_version = compute_lab_data_version(report)
        interpretation_id = f"int_{uuid.uuid4()}"
        run_interp = interpret_fn or interpret_lab_report

        try:
            if interpret_fn is not None:
                ml_payload = run_interp(
                    {
                        "reportId": clean_id,
                        "confirmedByUser": bool(report.get("confirmedByUser")),
                        "processingStatus": report.get("processingStatus"),
                        "structuredValues": structured_values,
                        "requireConfirmed": True,
                    }
                )
            else:
                ml_payload = run_interp(
                    {
                        "reportId": clean_id,
                        "confirmedByUser": bool(report.get("confirmedByUser")),
                        "processingStatus": report.get("processingStatus"),
                        "structuredValues": structured_values,
                        "requireConfirmed": True,
                    },
                    None,
                    None,
                    True,
                )

            now = _utcnow()
            generated_at_raw = ml_payload.get("generatedAt")
            generated_at = now
            if isinstance(generated_at_raw, str):
                try:
                    generated_at = datetime.fromisoformat(generated_at_raw.replace("Z", "+00:00"))
                except ValueError:
                    generated_at = now

            record: Dict[str, Any] = {
                "interpretationId": interpretation_id,
                "reportId": clean_id,
                "ownerId": report.get("ownerId") or (current_user.get("id") if current_user else None),
                "labDataVersion": lab_data_version,
                "overallStatus": ml_payload.get("overallStatus") or "insufficient_evidence",
                "generationMode": ml_payload.get("generationMode") or "ai_evidence_grounded",
                "coverageMeta": ml_payload.get("coverageMeta") or {},
                "llmCalled": bool(ml_payload.get("llmCalled")),
                "providerMeta": _sanitize_provider_meta(ml_payload.get("providerMeta")),
                "counts": ml_payload.get("counts") or {},
                "reportSummary": ml_payload.get("reportSummary") or {},
                "findings": ml_payload.get("findings") or [],
                "panelEvidence": ml_payload.get("panelEvidence") or [],
                "retrievalDisclaimer": ml_payload.get("retrievalDisclaimer") or "",
                "validationMeta": ml_payload.get("validationMeta") or {},
                "isStale": False,
                "staleReason": "",
                "errorMessage": "",
                "generatedAt": generated_at,
                "createdAt": now,
                "updatedAt": now,
            }
            interps.insert_one(record)
            reports.find_one_and_update(
                {"reportId": clean_id},
                {
                    "$set": {
                        "latestInterpretationId": interpretation_id,
                        "latestInterpretationStatus": record["overallStatus"],
                        "validationInfo.interpretationAvailable": True,
                        "updatedAt": now,
                    }
                },
            )
            return serialize_interpretation(record, lab_data_version)  # type: ignore[return-value]
        except ApiError as exc:
            if exc.status_code < 500:
                raise
            sanitized_err = exc.message or "Interpretation generation failed."
            _record_failed_interpretation(interps, interpretation_id, clean_id, lab_data_version, len(structured_values), sanitized_err)
            raise
        except ValueError as exc:
            raise ApiError(str(exc), status_code=400, code="INTERPRETATION_VALIDATION_ERROR") from exc
        except Exception as exc:
            sanitized_err = str(exc) or "Interpretation generation failed."
            _record_failed_interpretation(interps, interpretation_id, clean_id, lab_data_version, len(structured_values), sanitized_err)
            raise ApiError(sanitized_err, status_code=503, code="INTERPRETATION_FAILED") from exc
    finally:
        with _active_generations_lock:
            _active_generations.discard(clean_id)


def _record_failed_interpretation(
    interps: Any,
    interpretation_id: str,
    report_id: str,
    lab_data_version: str,
    total_findings: int,
    sanitized_err: str,
) -> None:
    now = _utcnow()
    interps.insert_one(
        {
            "interpretationId": interpretation_id,
            "reportId": report_id,
            "labDataVersion": lab_data_version,
            "overallStatus": "failed",
            "llmCalled": False,
            "providerMeta": {"configured": False, "available": False, "provider": "unavailable", "model": "none"},
            "counts": {
                "totalFindings": total_findings,
                "interpreted": 0,
                "insufficientEvidence": 0,
                "unavailable": 0,
                "validationFailed": 0,
            },
            "reportSummary": {
                "overview": "Interpretation could not be generated due to a temporary backend/ML service error.",
                "key_observations": [],
                "limitations": [sanitized_err],
            },
            "findings": [],
            "panelEvidence": [],
            "retrievalDisclaimer": "",
            "validationMeta": {},
            "isStale": False,
            "staleReason": "",
            "errorMessage": sanitized_err,
            "generatedAt": now,
            "createdAt": now,
            "updatedAt": now,
        }
    )


def list_interpretations_for_report(report_id: str, current_user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("store interpretations")
    reports = get_collection("reports")
    interps = get_collection("interpretations")
    assert reports is not None and interps is not None
    clean_id = str(report_id or "").strip()
    report = reports.find_one({"reportId": clean_id})
    if not report:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, report)
    current_version = compute_lab_data_version(report)
    docs = list(interps.find({"reportId": clean_id}).sort("generatedAt", DESCENDING))
    return {
        "reportId": clean_id,
        "confirmedByUser": bool(report.get("confirmedByUser") or report.get("processingStatus") == "confirmed"),
        "currentLabDataVersion": current_version,
        "interpretations": [serialize_interpretation(d, current_version) for d in docs],
    }


def get_interpretation_by_id(
    report_id: str,
    interpretation_id: str,
    current_user: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("store interpretations")
    reports = get_collection("reports")
    interps = get_collection("interpretations")
    assert reports is not None and interps is not None
    clean_report_id = str(report_id or "").strip()
    clean_interp_id = str(interpretation_id or "").strip()
    report = reports.find_one({"reportId": clean_report_id})
    if not report:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, report)
    doc = interps.find_one({"reportId": clean_report_id, "interpretationId": clean_interp_id})
    if not doc:
        raise ApiError("Interpretation not found.", status_code=404, code="INTERPRETATION_NOT_FOUND")
    return serialize_interpretation(doc, compute_lab_data_version(report))  # type: ignore[return-value]


def delete_interpretation_by_id(
    report_id: str,
    interpretation_id: str,
    current_user: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error("store interpretations")
    reports = get_collection("reports")
    interps = get_collection("interpretations")
    assert reports is not None and interps is not None
    clean_report_id = str(report_id or "").strip()
    clean_interp_id = str(interpretation_id or "").strip()
    report = reports.find_one({"reportId": clean_report_id})
    if not report:
        raise ApiError("Report not found.", status_code=404, code="REPORT_NOT_FOUND")
    if current_user is not None:
        assert_report_access(current_user, report)
    deleted = interps.find_one_and_delete({"reportId": clean_report_id, "interpretationId": clean_interp_id})
    if not deleted:
        raise ApiError("Interpretation not found.", status_code=404, code="INTERPRETATION_NOT_FOUND")
    remaining = list(interps.find({"reportId": clean_report_id}).sort("generatedAt", DESCENDING))
    latest = remaining[0] if remaining else None
    reports.find_one_and_update(
        {"reportId": clean_report_id},
        {
            "$set": {
                "latestInterpretationId": latest.get("interpretationId") if latest else None,
                "latestInterpretationStatus": latest.get("overallStatus") if latest else None,
                "updatedAt": _utcnow(),
            }
        },
    )
    return {"deleted": True, "reportId": clean_report_id, "interpretationId": clean_interp_id}
