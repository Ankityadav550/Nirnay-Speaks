from __future__ import annotations

import csv
import io
import json
import math
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse
from pymongo import UpdateOne

from .api_auth import router as auth_router
from .api_errors import ApiError
from .auth_service import get_current_user, require_roles
from .api_reports import (
    chat_with_report,
    confirm_report_extraction,
    create_report_record,
    delete_interpretation_by_id,
    delete_report_record,
    extract_report_data,
    fetch_stage7_evaluation,
    generate_interpretation_for_report,
    get_interpretation_by_id,
    get_interpretation_provider_status,
    get_report_record_by_id,
    list_interpretations_for_report,
    list_report_records,
    run_stage7_evaluation_sync,
    test_interpretation_provider_connection,
    update_report_structured_values,
)
from .api_sources import (
    create_source,
    delete_source,
    fetch_curated_manifest,
    fetch_rag_evaluation,
    get_knowledge_index_status,
    get_source_chunks,
    list_sources,
    rebuild_knowledge_index_from_db,
    reprocess_source,
    retrieve_evidence,
    run_rag_evaluation_sync,
    seed_curated_knowledge_corpus,
    update_source,
    upload_and_ingest_source,
)
from .benchmark_runner import (
    get_benchmark_dataset_info,
    list_benchmark_experiments,
    load_benchmark_experiment,
    run_benchmark_experiment,
)
from .claim_audit_schema import HumanClaimOverrideRequest
from .claim_audit_store import (
    apply_human_claim_override,
    list_audited_experiments,
    load_claim_audit_for_experiment,
    run_claim_audit_for_experiment,
)
from .claim_auditor import audit_interpretation_claims
from .comparative_eval import (
    list_comparative_evaluations,
    load_comparative_evaluation,
    run_comparative_evaluation,
)
from .config import ARTIFACTS_DIR, CBC_DATASET_PATH, RESULTS_DIR
from .dataset_service import (
    get_dataset,
    get_dataset_analysis,
    get_dataset_columns,
    get_dataset_stats,
    get_dataset_target,
    get_datasets_overview,
    list_datasets,
)
from .db import get_collection, get_persistence_status, is_persistence_ready
from .file_storage import (
    ALLOWED_MIME_TO_TYPE,
    KNOWLEDGE_MIME_TO_EXT,
    MAX_KNOWLEDGE_BYTES,
    MAX_UPLOAD_BYTES,
    build_safe_knowledge_storage_name,
    build_safe_storage_name,
    ensure_knowledge_files_directory,
    ensure_uploads_directory,
    is_allowed_extension_for_mime,
    is_allowed_knowledge_extension,
    safe_delete_knowledge_file,
    safe_delete_stored_file,
    sanitize_display_filename,
    verify_knowledge_signature,
    verify_magic_bytes,
)
from .interpretation_service import answer_general_question
from .llm_provider import ProviderUnavailableError, get_llm_provider
from .preprocessing import audit_dataset, load_cbc_dataframe
from .reliability_audit import (
    RELIABILITY_AUDIT_DIR,
    load_saved_reliability_audit,
    run_reliability_audit,
)
from .robustness_eval import (
    METRIC_DICTIONARY,
    list_stage8d_validations,
    load_stage8d_validation,
    run_stage8d_validation_suite,
)
from .schemas import UncertaintyThresholds
from .train import load_saved_results, run_baseline_experiments
from .uncertainty import (
    STAGE4_ARTIFACTS_DIR,
    STAGE4_RESULTS_DIR,
    load_saved_stage4_results,
    predict_sample_with_uncertainty,
    run_stage4_experiments,
)

router = APIRouter(prefix="/api")
router.include_router(auth_router)

_require_researcher_or_admin = require_roles("researcher", "admin")

VALID_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9_-]{3,64}$")
CLAIM_SUPPORT_STATUSES = [
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
    "unverifiable",
    "evidence_unavailable",
]

# Shared locks for long-running ML/benchmark jobs
_training_lock = threading.Lock()
_training_active = False
_audit_lock = threading.Lock()
_uncertainty_lock = threading.Lock()
_uncertainty_active = False
_benchmark_lock = threading.Lock()

# In-memory rate limiter for /api/chat (20 requests / 60s per client IP)
_chat_rate_lock = threading.Lock()
_chat_requests_by_ip: Dict[str, Dict[str, float]] = {}
_CHAT_WINDOW_SEC = 60.0
_CHAT_MAX_PER_WINDOW = 20


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso_dt(raw: Any) -> Optional[datetime]:
    if not raw:
        return None
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _validate_id(value: str, label: str = "experimentId") -> str:
    if not VALID_EXPERIMENT_ID.match(value):
        raise ApiError(f"Invalid {label} format.", status_code=400, code="INVALID_ID")
    return value


def _sync_audit_claims_to_mongo(audit_payload: Optional[Dict[str, Any]]) -> None:
    if not audit_payload or not is_persistence_ready():
        return
    col = get_collection("claimevaluations")
    if col is None:
        return

    cases = (
        audit_payload["cases"]
        if isinstance(audit_payload.get("cases"), list)
        else ([audit_payload] if audit_payload.get("claims") else [])
    )
    ops = []
    now = _utcnow()
    for cs in cases:
        if not isinstance(cs, dict):
            continue
        for cl in cs.get("claims") or []:
            if not isinstance(cl, dict) or not cl.get("claim_id"):
                continue
            ops.append(
                UpdateOne(
                    {
                        "experimentId": cl.get("experiment_id") or None,
                        "caseId": cl.get("case_id") or None,
                        "interpretationId": cl.get("interpretation_id") or None,
                        "claimId": cl["claim_id"],
                    },
                    {
                        "$set": {
                            "reportId": cl.get("report_id") or cs.get("report_id") or None,
                            "findingItemId": cl.get("finding_item_id") or None,
                            "labTest": cl.get("lab_test") or None,
                            "claimText": cl.get("claim_text"),
                            "claimType": cl.get("claim_type"),
                            "section": cl.get("section"),
                            "medicalRelevance": cl.get("medical_relevance") or "moderate",
                            "evidenceChunkIds": cl.get("evidence_chunk_ids") or [],
                            "sourceIds": cl.get("source_ids") or [],
                            "sourceUrls": cl.get("source_urls") or [],
                            "evidenceRelevance": cl.get("evidence_relevance"),
                            "supportStatus": cl.get("support_status"),
                            "contradictionStatus": cl.get("contradiction_status") or "none",
                            "citationAuditStatus": cl.get("citation_audit_status"),
                            "rationale": cl.get("rationale") or "",
                            "failurePatterns": cl.get("failure_patterns") or [],
                            "extractionMethod": cl.get("extracted_method") or "deterministic_sentence_splitter_v1",
                            "verificationMethod": cl.get("verification_method") or "automated_semantic_overlap",
                            "evaluatorModel": cl.get("evaluator_model") or None,
                            "evaluatorVersion": cl.get("evaluator_version") or "stage8b_claim_auditor_v1",
                            "originalAutomatedStatus": cl.get("original_automated_status"),
                            "originalAutomatedCitationStatus": cl.get("original_automated_citation_status"),
                            "originalAutomatedRationale": cl.get("original_automated_rationale") or "",
                            "humanReviewStatus": cl.get("human_review_status") or "unreviewed",
                            "humanReviewedStatus": cl.get("human_reviewed_status") or None,
                            "reviewerReason": cl.get("reviewer_reason") or None,
                            "reviewTimestamp": _parse_iso_dt(cl.get("review_timestamp")),
                            "metricsSnapshot": cs.get("metrics") or audit_payload.get("effective_metrics_with_overrides"),
                            "auditedAt": _parse_iso_dt(audit_payload.get("audited_at")) or now,
                            "updatedAt": now,
                        },
                        "$setOnInsert": {"createdAt": now},
                    },
                    upsert=True,
                )
            )
    if ops:
        col.bulk_write(ops, ordered=False)


# ==============================================================================
# Health
# ==============================================================================


@router.get("/health")
def api_health():
    return {
        "status": "ok",
        "service": "Nirnay Speak API",
        "stage": "Consolidated FastAPI Backend (Stages 1-8D)",
        "persistence": get_persistence_status(),
    }


# ==============================================================================
# Datasets
# ==============================================================================


@router.get("/datasets")
def api_list_datasets():
    return list_datasets()


@router.get("/datasets/overview")
def api_datasets_overview():
    return get_datasets_overview()


@router.get("/datasets/{dataset_id}/columns")
def api_dataset_columns(dataset_id: str):
    result = get_dataset_columns(dataset_id)
    if result is None:
        raise ApiError("Dataset not found", status_code=404, code="DATASET_NOT_FOUND")
    return result


@router.get("/datasets/{dataset_id}/stats")
def api_dataset_stats(dataset_id: str):
    result = get_dataset_stats(dataset_id)
    if result is None:
        raise ApiError("Dataset not found", status_code=404, code="DATASET_NOT_FOUND")
    return result


@router.get("/datasets/{dataset_id}/target")
def api_dataset_target(dataset_id: str):
    result = get_dataset_target(dataset_id)
    if result is None:
        raise ApiError("Dataset not found", status_code=404, code="DATASET_NOT_FOUND")
    return result


@router.get("/datasets/{dataset_id}/analysis")
def api_dataset_analysis(dataset_id: str):
    result = get_dataset_analysis(dataset_id)
    if result is None:
        raise ApiError("Dataset not found", status_code=404, code="DATASET_NOT_FOUND")
    return result


@router.get("/datasets/{dataset_id}")
def api_dataset_detail(dataset_id: str):
    result = get_dataset(dataset_id)
    if result is None:
        raise ApiError("Dataset not found", status_code=404, code="DATASET_NOT_FOUND")
    return result


# ==============================================================================
# General Chat (Rate-limited)
# ==============================================================================


@router.post("/chat")
async def api_general_chat(request: Request, _current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    raw_q = body.get("question")
    question = raw_q.strip() if isinstance(raw_q, str) else ""
    if not question or len(question) > 1000:
        raise ApiError("Enter a question of 1 to 1000 characters.", status_code=400, code="INVALID_CHAT_QUESTION")

    context = body.get("conversationContext")
    if context is not None:
        if (
            not isinstance(context, list)
            or len(context) > 12
            or any(
                not isinstance(m, dict)
                or m.get("role") not in ("user", "assistant")
                or not isinstance(m.get("content"), str)
                or not m["content"].strip()
                or len(m["content"]) > 1500
                for m in context
            )
        ):
            raise ApiError(
                "Conversation context must contain up to 12 valid messages.",
                status_code=400,
                code="INVALID_CHAT_CONTEXT",
            )

    client_ip = (request.client.host if request.client else None) or "unknown"
    now = time.monotonic()
    with _chat_rate_lock:
        entry = _chat_requests_by_ip.get(client_ip)
        if not entry or (now - entry["started_at"]) >= _CHAT_WINDOW_SEC:
            _chat_requests_by_ip[client_ip] = {"started_at": now, "count": 1.0}
        elif entry["count"] >= _CHAT_MAX_PER_WINDOW:
            retry_after = max(1, math.ceil(_CHAT_WINDOW_SEC - (now - entry["started_at"])))
            return JSONResponse(
                status_code=429,
                content={
                    "message": "You have sent several messages recently. Please wait a moment and try again.",
                    "code": "CHAT_RATE_LIMITED",
                },
                headers={"Retry-After": str(retry_after)},
            )
        else:
            entry["count"] += 1.0

    clean_context = [{"role": m["role"], "content": m["content"].strip()} for m in (context or [])]
    try:
        return await run_in_threadpool(
            answer_general_question,
            {"question": question, "conversationContext": clean_context},
        )
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400, code="INVALID_CHAT_INPUT") from exc
    except ProviderUnavailableError as exc:
        status = 429 if exc.category == "rate_limit" else 503
        raise ApiError(str(exc), status_code=status, code=exc.category.upper()) from exc
    except Exception as exc:
        raise ApiError(
            "The assistant could not complete this response. Please try again.",
            status_code=500,
            code="CHAT_ERROR",
        ) from exc


# ==============================================================================
# Reports & Stage 5 OCR & Stage 7 Interpretation
# Static /interpretation/* routes MUST come before /{report_id}
# ==============================================================================


@router.get("/reports/interpretation/status")
def api_interpretation_status(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return get_interpretation_provider_status()


@router.post("/reports/interpretation/test-connection")
async def api_interpretation_test_connection(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(test_interpretation_provider_connection)


@router.get("/reports/interpretation/evaluation")
def api_get_stage7_evaluation(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return fetch_stage7_evaluation()


@router.post("/reports/interpretation/evaluation")
async def api_run_stage7_evaluation(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(run_stage7_evaluation_sync)


@router.post("/reports")
async def api_upload_report(
    report: Optional[UploadFile] = File(default=None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if report is None:
        raise ApiError("Please select a PDF, PNG, or JPEG report file.", status_code=400, code="FILE_REQUIRED")

    mime_type = (report.content_type or "").strip().lower()
    if mime_type not in ALLOWED_MIME_TO_TYPE:
        raise ApiError("Only PDF, PNG, or JPEG files are accepted.", status_code=400, code="INVALID_FILE_TYPE")

    original_name = report.filename or "report"
    if not is_allowed_extension_for_mime(original_name, mime_type):
        raise ApiError("File extension does not match MIME type.", status_code=400, code="EXTENSION_MIME_MISMATCH")

    file_bytes = await report.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ApiError("File exceeds the 10 MB maximum upload limit.", status_code=413, code="FILE_TOO_LARGE")
    if not verify_magic_bytes(file_bytes, mime_type):
        raise ApiError(
            "File signature does not match declared PDF, PNG, or JPEG format.",
            status_code=400,
            code="INVALID_FILE_SIGNATURE",
        )

    uploads_dir = ensure_uploads_directory()
    storage_name = build_safe_storage_name(mime_type)
    target_path = uploads_dir / storage_name
    target_path.write_bytes(file_bytes)

    try:
        saved = await run_in_threadpool(
            create_report_record,
            sanitize_display_filename(original_name),
            mime_type,
            len(file_bytes),
            storage_name,
            current_user["id"],
        )
    except Exception:
        safe_delete_stored_file(storage_name)
        raise

    return JSONResponse(
        status_code=201,
        content={
            "message": "Report uploaded and stored safely. Ready for text extraction and structured review.",
            "report": saved,
            "fileName": saved["originalFilename"],
            "storedName": saved["storageRef"],
            "bytes": saved["fileSize"],
            "processingStatus": saved["processingStatus"],
            "pipelineCapabilities": {
                "documentStored": True,
                "ocrAvailable": True,
                "structuredValuesExtracted": False,
                "interpretationAvailable": False,
            },
        },
    )


@router.get("/reports")
def api_list_reports(
    search: str = Query(default=""),
    status: str = Query(default="all"),
    sort: str = Query(default="newest"),
    page: int = Query(default=1),
    limit: int = Query(default=20),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return list_report_records(search=search, status=status, sort=sort, page=page, limit=limit, current_user=current_user)


@router.get("/reports/{report_id}")
def api_get_report(report_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"report": get_report_record_by_id(report_id, current_user=current_user)}


@router.delete("/reports/{report_id}")
def api_delete_report(report_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    return delete_report_record(report_id, current_user=current_user)


@router.post("/reports/{report_id}/extract")
async def api_extract_report(report_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"report": await run_in_threadpool(extract_report_data, report_id, None, current_user)}


@router.patch("/reports/{report_id}/values")
async def api_update_report_values(
    report_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    return {
        "report": await run_in_threadpool(
            update_report_structured_values,
            report_id,
            payload if isinstance(payload, dict) else {},
            current_user,
        )
    }


@router.post("/reports/{report_id}/confirm")
async def api_confirm_report(report_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"report": await run_in_threadpool(confirm_report_extraction, report_id, current_user)}


@router.post("/reports/{report_id}/chat")
async def api_report_chat(
    report_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    return await run_in_threadpool(
        chat_with_report,
        report_id,
        payload if isinstance(payload, dict) else {},
        None,
        current_user,
    )


@router.post("/reports/{report_id}/interpret")
async def api_interpret_report(report_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    interpretation = await run_in_threadpool(generate_interpretation_for_report, report_id, None, current_user)
    return JSONResponse(status_code=201, content={"interpretation": interpretation})


@router.get("/reports/{report_id}/interpretations")
def api_list_report_interpretations(report_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    return list_interpretations_for_report(report_id, current_user=current_user)


@router.get("/reports/{report_id}/interpretations/{interpretation_id}")
def api_get_report_interpretation(
    report_id: str,
    interpretation_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return {"interpretation": get_interpretation_by_id(report_id, interpretation_id, current_user=current_user)}


@router.delete("/reports/{report_id}/interpretations/{interpretation_id}")
def api_delete_report_interpretation(
    report_id: str,
    interpretation_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return delete_interpretation_by_id(report_id, interpretation_id, current_user=current_user)


# ==============================================================================
# Stage 6: Knowledge Sources & RAG
# Static routes MUST come before /{source_id}
# ==============================================================================


@router.get("/sources/index/status")
def api_sources_index_status(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return get_knowledge_index_status()


@router.post("/sources/index/rebuild")
async def api_sources_index_rebuild(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(rebuild_knowledge_index_from_db)


@router.get("/sources/curated")
def api_sources_curated_manifest(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return fetch_curated_manifest()


@router.post("/sources/curated/seed")
async def api_sources_curated_seed(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(seed_curated_knowledge_corpus)


@router.get("/sources/evaluate")
def api_sources_get_eval(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return fetch_rag_evaluation()


@router.post("/sources/evaluate")
async def api_sources_run_eval(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(run_rag_evaluation_sync)


@router.post("/sources/retrieve")
async def api_sources_retrieve(request: Request, _current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    return await run_in_threadpool(retrieve_evidence, payload if isinstance(payload, dict) else {})


@router.post("/sources/upload")
async def api_sources_upload(
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    form = await request.form()
    doc_file = form.get("document")
    if doc_file is None or not hasattr(doc_file, "read"):
        raise ApiError(
            "Please select a PDF, TXT, MD, or HTML knowledge document.",
            status_code=400,
            code="FILE_REQUIRED",
        )

    mime_type = (getattr(doc_file, "content_type", "") or "").strip().lower()
    original_name = getattr(doc_file, "filename", "") or "document"
    if mime_type not in KNOWLEDGE_MIME_TO_EXT:
        raise ApiError(
            "Only PDF, TXT, MD, or HTML knowledge documents are accepted.",
            status_code=400,
            code="INVALID_KNOWLEDGE_FILE_TYPE",
        )
    if not is_allowed_knowledge_extension(original_name, mime_type):
        raise ApiError("File extension does not match MIME type.", status_code=400, code="EXTENSION_MIME_MISMATCH")

    file_bytes = await doc_file.read()
    if len(file_bytes) > MAX_KNOWLEDGE_BYTES:
        raise ApiError("Knowledge document exceeds 15 MB limit.", status_code=413, code="FILE_TOO_LARGE")
    if not verify_knowledge_signature(file_bytes, mime_type):
        raise ApiError(
            "Uploaded document signature does not match declared file format or is empty.",
            status_code=400,
            code="INVALID_FILE_SIGNATURE",
        )

    knowledge_dir = ensure_knowledge_files_directory()
    storage_name = build_safe_knowledge_storage_name(mime_type, original_name)
    (knowledge_dir / storage_name).write_bytes(file_bytes)

    payload: Dict[str, Any] = {}
    for key, val in form.multi_items():
        if key == "document":
            continue
        if key in payload:
            existing = payload[key]
            payload[key] = [*existing, val] if isinstance(existing, list) else [existing, val]
        else:
            payload[key] = val

    try:
        result = await run_in_threadpool(
            upload_and_ingest_source,
            sanitize_display_filename(original_name),
            mime_type,
            storage_name,
            payload,
        )
    except Exception:
        # upload_and_ingest_source handles deletion on validation/dup/db errors, keep guard for unexpected errors
        raise
    return JSONResponse(status_code=201, content=result)


@router.get("/sources")
def api_list_sources(
    search: str = Query(default=""),
    publicationType: str = Query(default="all"),
    topic: str = Query(default="all"),
    ingestionStatus: str = Query(default="all"),
    _current_user: Dict[str, Any] = Depends(get_current_user),
):
    return list_sources(
        search=search,
        publication_type=publicationType,
        topic=topic,
        ingestion_status=ingestionStatus,
    )


@router.post("/sources")
async def api_create_source(
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    source = await run_in_threadpool(create_source, payload if isinstance(payload, dict) else {})
    return JSONResponse(status_code=201, content={"source": source})


@router.get("/sources/{source_id}/chunks")
def api_get_source_chunks(source_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    return get_source_chunks(source_id)


@router.post("/sources/{source_id}/reprocess")
async def api_reprocess_source(
    source_id: str,
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    return await run_in_threadpool(reprocess_source, source_id, payload if isinstance(payload, dict) else {})


@router.put("/sources/{source_id}")
async def api_update_source(
    source_id: str,
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    return {"source": await run_in_threadpool(update_source, source_id, payload if isinstance(payload, dict) else {})}


@router.delete("/sources/{source_id}")
def api_delete_source(
    source_id: str,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    return delete_source(source_id)


# ==============================================================================
# ML, Uncertainty, Reliability Audit, Stages 8A / 8B / 8C / 8D
# ==============================================================================


@router.get("/ml/status")
def api_ml_status():
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    models = list(saved.get("models", {}).keys()) if saved else []
    return {
        "available": True,
        "status": "ok",
        "service": "Nirnay Speak ML Service",
        "stage": "Stage 3: Baseline ML Experiments",
        "dataset_available": CBC_DATASET_PATH.exists(),
        "dataset_path": str(CBC_DATASET_PATH),
        "results_available": bool(saved),
        "training_in_progress": _training_active,
        "available_models": models,
    }


@router.get("/ml/audit")
def api_ml_audit(_current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        df = load_cbc_dataframe(CBC_DATASET_PATH)
        _, audit_report = audit_dataset(df, CBC_DATASET_PATH)
        return audit_report
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc
    except Exception as exc:
        raise ApiError(f"Dataset audit failed: {exc}", status_code=500) from exc


def _run_training_locked() -> Dict[str, Any]:
    global _training_active
    if not _training_lock.acquire(blocking=False):
        raise ApiError("Baseline model training is already in progress.", status_code=409)
    _training_active = True
    try:
        output = run_baseline_experiments(
            csv_path=CBC_DATASET_PATH,
            artifacts_dir=ARTIFACTS_DIR,
            results_dir=RESULTS_DIR,
        )
        summary = output["summary"]
        return {
            "status": "completed",
            "message": "Baseline models trained, evaluated on held-out test set, and persisted.",
            "trained_at": summary["trained_at"],
            "dataset_name": summary["dataset_name"],
            "original_rows": summary["original_rows"],
            "deduplicated_rows": summary["deduplicated_rows"],
            "train_rows": summary["split_info"]["train_rows"],
            "test_rows": summary["split_info"]["test_rows"],
            "models_trained": summary["models_trained"],
            "summary": summary,
        }
    finally:
        _training_active = False
        _training_lock.release()


@router.post("/ml/train")
async def api_ml_train(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(_run_training_locked)


@router.get("/ml/results")
def api_ml_results(_current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise ApiError("No baseline experiment results found yet. Run POST /api/ml/train first.", status_code=404)
    return saved


@router.get("/ml/models")
def api_ml_models(_current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise ApiError("No trained baseline models found yet. Run POST /api/ml/train first.", status_code=404)
    return {
        "models": list(saved["models"].values()),
        "comparison_table": saved["summary"]["comparison_table"],
    }


@router.get("/ml/models/{model_name}/metrics")
def api_ml_model_metrics(model_name: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise ApiError("Experiment results not generated yet.", status_code=404)
    if model_name not in saved["model_metrics"]:
        raise ApiError(f"Model '{model_name}' not found.", status_code=404)
    return {
        "model": saved["models"].get(model_name),
        "metrics": saved["model_metrics"][model_name],
        "classification_report": saved["classification_reports"].get(model_name, []),
        "cross_validation": saved["cross_validation"].get(model_name),
    }


@router.get("/ml/models/{model_name}/confusion-matrix")
def api_ml_model_confusion_matrix(model_name: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise ApiError("Experiment results not generated yet.", status_code=404)
    if model_name not in saved["confusion_matrices"]:
        raise ApiError(f"Model '{model_name}' not found.", status_code=404)
    return saved["confusion_matrices"][model_name]


@router.get("/ml/reliability-audit")
def api_ml_reliability_audit(_current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_reliability_audit(RELIABILITY_AUDIT_DIR)
    if not saved:
        raise ApiError("Reliability audit results not generated yet. Run POST /api/ml/reliability-audit/run first.", status_code=404)
    return saved


def _run_reliability_audit_locked():
    if not _audit_lock.acquire(blocking=False):
        raise ApiError("Reliability audit is already running.", status_code=409)
    try:
        return run_reliability_audit(CBC_DATASET_PATH, RELIABILITY_AUDIT_DIR)
    finally:
        _audit_lock.release()


@router.post("/ml/reliability-audit/run")
async def api_ml_reliability_audit_run(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(_run_reliability_audit_locked)


@router.get("/ml/uncertainty/status")
def api_uncertainty_status(_current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    models = saved.get("stage4_summary", {}).get("evaluated_models", []) if saved else []
    bundle_ready = (STAGE4_ARTIFACTS_DIR / "stage4_runtime_bundle.joblib").exists()
    return {
        "status": "ok",
        "stage": "Stage 4: Uncertainty-Aware ML, Calibration & Selective Prediction",
        "results_available": bool(saved),
        "evaluation_in_progress": _uncertainty_active,
        "artifacts_ready": bundle_ready,
        "evaluated_models": models,
        "artifacts_dir": str(STAGE4_ARTIFACTS_DIR),
        "results_dir": str(STAGE4_RESULTS_DIR),
    }


@router.get("/ml/uncertainty/results")
def api_uncertainty_results(_current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    if not saved:
        raise ApiError("Stage 4 results not generated yet. Run POST /api/ml/uncertainty/evaluate first.", status_code=404)
    return saved


@router.get("/ml/uncertainty/calibration")
def api_uncertainty_calibration(_current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    if not saved:
        raise ApiError("Stage 4 calibration results not generated yet.", status_code=404)
    return {
        "calibration_results": saved["calibration_results"],
        "calibration_curves": saved["calibration_curves"],
        "reliability_diagrams_data": saved["reliability_diagrams_data"],
    }


@router.get("/ml/uncertainty/risk-coverage")
def api_uncertainty_risk_coverage(_current_user: Dict[str, Any] = Depends(get_current_user)):
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    if not saved:
        raise ApiError("Stage 4 risk-coverage results not generated yet.", status_code=404)
    return {
        "risk_coverage_results": saved["risk_coverage_results"],
        "selective_prediction_results": saved["selective_prediction_results"],
        "threshold_selection_results": saved["threshold_selection_results"],
    }


def _run_uncertainty_locked():
    global _uncertainty_active
    if not _uncertainty_lock.acquire(blocking=False):
        raise ApiError("Stage 4 uncertainty evaluation is already running.", status_code=409)
    _uncertainty_active = True
    try:
        return run_stage4_experiments(
            csv_path=CBC_DATASET_PATH,
            results_dir=STAGE4_RESULTS_DIR,
            artifacts_dir=STAGE4_ARTIFACTS_DIR,
        )
    finally:
        _uncertainty_active = False
        _uncertainty_lock.release()


@router.post("/ml/uncertainty/evaluate")
async def api_uncertainty_evaluate(_current_user: Dict[str, Any] = Depends(_require_researcher_or_admin)):
    return await run_in_threadpool(_run_uncertainty_locked)


@router.post("/ml/uncertainty/predict")
async def api_uncertainty_predict(request: Request, _current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict) or not isinstance(body.get("features"), dict):
        raise ApiError("Request body must include a features object.", status_code=400, code="INVALID_FEATURES")
    thresholds_dict = None
    if isinstance(body.get("thresholds"), dict):
        try:
            thresholds_dict = UncertaintyThresholds(**body["thresholds"]).model_dump()
        except Exception as exc:
            raise ApiError(str(exc), status_code=400, code="INVALID_THRESHOLDS") from exc
    try:
        return await run_in_threadpool(
            predict_sample_with_uncertainty,
            body["features"],
            body.get("model_key", "random_forest_balanced"),
            body.get("calibration_method", "temperature_scaling"),
            thresholds_dict,
            STAGE4_ARTIFACTS_DIR,
        )
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc
    except KeyError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except Exception as exc:
        raise ApiError("Prediction evaluation failed due to an internal error.", status_code=500) from exc


# --- Stage 8A Benchmark ---


@router.get("/ml/benchmark/dataset")
def api_benchmark_dataset(_current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        return get_benchmark_dataset_info()
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc
    except Exception as exc:
        raise ApiError(f"Failed to load benchmark dataset: {exc}", status_code=500) from exc


@router.get("/ml/benchmark/experiments")
def api_benchmark_list_experiments(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"experiments": list_benchmark_experiments()}


@router.get("/ml/benchmark/experiments/{experiment_id}")
def api_benchmark_get_experiment(experiment_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    _validate_id(experiment_id, "benchmark experimentId")
    try:
        return load_benchmark_experiment(experiment_id)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc


@router.get("/ml/benchmark/experiments/{experiment_id}/export")
def api_benchmark_export_experiment(experiment_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    _validate_id(experiment_id, "benchmark experimentId")
    try:
        data = load_benchmark_experiment(experiment_id)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc
    return Response(
        content=json.dumps(data, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{experiment_id}.json"'},
    )


@router.post("/ml/benchmark/run")
async def api_benchmark_run(
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    max_cases = body.get("maxCases")
    if max_cases is not None:
        if isinstance(max_cases, bool) or not isinstance(max_cases, int) or max_cases < 1 or max_cases > 100:
            raise ApiError("maxCases must be an integer between 1 and 100.", status_code=400)

    categories = body.get("categories")
    if categories is not None:
        if (
            not isinstance(categories, list)
            or any(not isinstance(c, str) or not re.match(r"^[A-Pa-p]$", c.strip()) for c in categories)
        ):
            raise ApiError("categories must be an array of valid category codes (A-P).", status_code=400)

    if not _benchmark_lock.acquire(blocking=False):
        raise ApiError(
            "A Stage 8A benchmark experiment is already running. Wait for it to finish before launching another run.",
            status_code=409,
        )

    def _run_locked():
        try:
            return run_benchmark_experiment(
                experiment_name=body.get("experimentName", ""),
                notes=body.get("notes", ""),
                smoke_subset=bool(body.get("smokeSubset", False)),
                categories=categories,
                max_cases=max_cases,
                seed=int(body.get("seed", 42)),
                inter_case_delay_seconds=float(body.get("interCaseDelaySeconds", 0.0)),
            )
        finally:
            _benchmark_lock.release()

    try:
        return await run_in_threadpool(_run_locked)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except Exception as exc:
        raise ApiError(f"Benchmark execution failed: {exc}", status_code=500) from exc


# --- Stage 8B Claim-Level Audit ---


@router.get("/ml/audit/experiments")
def api_audit_list_experiments(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"experiments": list_audited_experiments()}


@router.get("/ml/audit/experiments/{experiment_id}")
def api_audit_get_experiment(experiment_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    _validate_id(experiment_id, "experimentId")
    try:
        return load_claim_audit_for_experiment(experiment_id)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc


@router.post("/ml/audit/experiments/{experiment_id}/run")
async def api_audit_run_experiment(
    experiment_id: str,
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    _validate_id(experiment_id, "experimentId")
    try:
        body = await request.json()
    except Exception:
        body = {}
    use_llm = bool(body.get("useLlmVerifier")) if isinstance(body, dict) else False
    try:
        audit_data = await run_in_threadpool(
            run_claim_audit_for_experiment,
            experiment_id,
            use_llm_verifier=use_llm,
        )
        await run_in_threadpool(_sync_audit_claims_to_mongo, audit_data)
        return audit_data
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc
    except Exception as exc:
        raise ApiError(f"Stage 8B claim audit failed: {exc}", status_code=500) from exc


@router.patch("/ml/audit/experiments/{experiment_id}/cases/{case_id}/claims/{claim_id}/review")
async def api_audit_review_claim(
    experiment_id: str,
    case_id: str,
    claim_id: str,
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    if (
        not VALID_EXPERIMENT_ID.match(experiment_id)
        or not VALID_EXPERIMENT_ID.match(case_id)
        or not VALID_EXPERIMENT_ID.match(claim_id)
    ):
        raise ApiError("Invalid experimentId, caseId, or claimId format.", status_code=400)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    status_val = body.get("human_reviewed_status")
    if status_val not in CLAIM_SUPPORT_STATUSES:
        raise ApiError(
            f"human_reviewed_status must be one of: {', '.join(CLAIM_SUPPORT_STATUSES)}",
            status_code=400,
        )
    reason = str(body.get("reviewer_reason") or "").strip()
    if len(reason) < 3:
        raise ApiError("reviewer_reason must be at least 3 characters long.", status_code=400)

    override_req = HumanClaimOverrideRequest(human_reviewed_status=status_val, reviewer_reason=reason)
    try:
        result = apply_human_claim_override(experiment_id, case_id, claim_id, override_req)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc

    if is_persistence_ready() and isinstance(result, dict) and result.get("claim"):
        col = get_collection("claimevaluations")
        if col is not None:
            cl = result["claim"]
            col.find_one_and_update(
                {"experimentId": experiment_id, "caseId": case_id, "claimId": claim_id},
                {
                    "$set": {
                        "humanReviewStatus": cl.get("human_review_status"),
                        "humanReviewedStatus": cl.get("human_reviewed_status"),
                        "reviewerReason": cl.get("reviewer_reason"),
                        "reviewTimestamp": _parse_iso_dt(cl.get("review_timestamp")) or _utcnow(),
                        "updatedAt": _utcnow(),
                    }
                },
            )
    return result


@router.post("/ml/audit/interpretation")
async def api_audit_single_interpretation(
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict) or not isinstance(body.get("interpretationPayload"), dict):
        raise ApiError("interpretationPayload object is required.", status_code=400)

    use_llm = bool(body.get("useLlmVerifier"))
    interp_payload = body["interpretationPayload"]
    try:
        llm = get_llm_provider() if use_llm else None
        rep = await run_in_threadpool(
            audit_interpretation_claims,
            interp_payload,
            case_id=body.get("caseId"),
            report_id=body.get("reportId") or interp_payload.get("reportId"),
            interpretation_id=body.get("interpretationId"),
            use_llm_verifier=use_llm,
            llm_provider=llm,
        )
        audit_data = rep.model_dump(mode="json")
        await run_in_threadpool(_sync_audit_claims_to_mongo, audit_data)
        return audit_data
    except Exception as exc:
        raise ApiError(f"Interpretation claim audit failed: {exc}", status_code=500) from exc


# --- Stage 8C Comparative Evaluation ---


@router.get("/ml/compare/runs")
def api_compare_list_runs(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"comparisons": list_comparative_evaluations()}


@router.get("/ml/compare/runs/{comparison_id}")
def api_compare_get_run(comparison_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    _validate_id(comparison_id, "comparisonId")
    try:
        return load_comparative_evaluation(comparison_id)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc


@router.post("/ml/compare/run")
async def api_compare_run(
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        return await run_in_threadpool(
            run_comparative_evaluation,
            comparison_name=body.get("comparisonName", ""),
            categories=body.get("categories"),
            max_cases=body.get("maxCases"),
            smoke_subset=bool(body.get("smokeSubset", False)),
            inter_case_delay_seconds=float(body.get("interCaseDelaySeconds", 0.0)),
        )
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except Exception as exc:
        raise ApiError(f"Stage 8C comparison failed: {exc}", status_code=500) from exc


# --- Stage 8D Robustness & Reproducibility ---


@router.get("/ml/robustness/metric-dictionary")
def api_robustness_metric_dictionary():
    return {"metrics": METRIC_DICTIONARY}


@router.get("/ml/robustness/runs")
def api_robustness_list_runs(_current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"runs": list_stage8d_validations()}


@router.get("/ml/robustness/runs/{run_id}")
def api_robustness_get_run(run_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    _validate_id(run_id, "Stage 8D runId")
    try:
        return load_stage8d_validation(run_id)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc


@router.get("/ml/robustness/runs/{run_id}/export.json")
def api_robustness_export_json(run_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    _validate_id(run_id, "Stage 8D runId")
    try:
        data = load_stage8d_validation(run_id)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc
    return Response(
        content=json.dumps(data, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'},
    )


@router.get("/ml/robustness/runs/{run_id}/export.csv")
def api_robustness_export_csv(run_id: str, _current_user: Dict[str, Any] = Depends(get_current_user)):
    _validate_id(run_id, "Stage 8D runId")
    try:
        data = load_stage8d_validation(run_id)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except FileNotFoundError as exc:
        raise ApiError(str(exc), status_code=404) from exc
    kpis = data.get("summary_kpis") or {}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["metric_or_check", "value"])
    for key, val in kpis.items():
        writer.writerow([key, "" if val is None else str(val)])
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_summary.csv"'},
    )


@router.post("/ml/robustness/run")
async def api_robustness_run(
    request: Request,
    _current_user: Dict[str, Any] = Depends(_require_researcher_or_admin),
):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        return await run_in_threadpool(
            run_stage8d_validation_suite,
            run_name=body.get("runName", ""),
            repeats=int(body.get("repeats", 3)),
            inter_call_delay_seconds=float(body.get("interCallDelaySeconds", 0.0)),
        )
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400) from exc
    except Exception as exc:
        raise ApiError(f"Stage 8D robustness validation failed: {exc}", status_code=500) from exc
