from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from .api_errors import ApiError
from .api_router import router as api_router
from .db import connect_database, disconnect_database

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
from .robustness_eval import (
    METRIC_DICTIONARY,
    export_stage8d_csv,
    list_stage8d_validations,
    load_stage8d_validation,
    run_stage8d_validation_suite,
)

from .config import (
    ARTIFACTS_DIR,
    CBC_DATASET_PATH,
    CLIENT_ORIGIN,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    KNOWLEDGE_CORPUS_DIR,
    RESULTS_DIR,
)
from .ocr_extraction import extract_and_parse_report
from .interpretation_eval import STAGE7_EVAL_JSON_PATH, run_stage7_evaluation
from .interpretation_service import answer_general_question, answer_report_question, interpret_lab_report
from .llm_provider import ProviderUnavailableError, get_llm_provider, get_llm_status, test_llm_connection
from .preprocessing import audit_dataset, load_cbc_dataframe
from .rag_eval import EVAL_JSON_PATH, run_retrieval_evaluation
from .rag_service import get_rag_store, load_curated_corpus_manifest
from .reliability_audit import (
    RELIABILITY_AUDIT_DIR,
    load_saved_reliability_audit,
    run_reliability_audit,
)
from .schemas import (
    AuditExperimentRequest,
    AuditInterpretationRequest,
    BenchmarkRunRequest,
    ComparativeRunRequest,
    InterpretReportRequest,
    GeneralChatRequest,
    ReportChatRequest,
    RagIngestTextRequest,
    RobustnessRunRequest,
    RagRebuildRequest,
    RagRetrieveRequest,
    ServiceStatusResponse,
    TrainResponse,
    UncertaintyPredictRequest,
    UncertaintyStatusResponse,
)
from .train import load_saved_results, run_baseline_experiments
from .uncertainty import (
    STAGE4_ARTIFACTS_DIR,
    STAGE4_RESULTS_DIR,
    load_saved_stage4_results,
    predict_sample_with_uncertainty,
    run_stage4_experiments,
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(connect_database)
    try:
        yield
    finally:
        disconnect_database()


app = FastAPI(
    title="Nirnay Speak API",
    description="Unified Python FastAPI backend for Nirnay Speak (Stages 1–8D: Datasets, Reports, OCR, RAG, Interpretation, ML & Benchmarks).",
    version="1.0.0",
    lifespan=lifespan,
)

_allowed_origins = [o.strip().rstrip("/") for o in CLIENT_ORIGIN.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins or ["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ApiError)
async def _handle_api_error(_request, exc: ApiError):
    payload = {"message": exc.message}
    if exc.code:
        payload["code"] = exc.code
    return JSONResponse(status_code=exc.status_code, content=payload)


app.include_router(api_router)

_training_lock = threading.Lock()
_training_active = False
# Initialize LLM provider configuration at module startup without calling external APIs
get_llm_provider()


@app.get("/health", response_model=ServiceStatusResponse)
def get_health() -> ServiceStatusResponse:
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    models = list(saved.get("models", {}).keys()) if saved else []
    return ServiceStatusResponse(
        status="ok",
        service="Nirnay Speak ML Service",
        stage="Stage 3: Baseline ML Experiments",
        dataset_available=CBC_DATASET_PATH.exists(),
        dataset_path=str(CBC_DATASET_PATH),
        results_available=bool(saved),
        training_in_progress=_training_active,
        available_models=models,
    )


@app.get("/audit")
def get_audit():
    try:
        df = load_cbc_dataframe(CBC_DATASET_PATH)
        _, audit_report = audit_dataset(df, CBC_DATASET_PATH)
        return audit_report
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset audit failed: {exc}") from exc


def _execute_training_sync():
    global _training_active
    if not _training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Baseline model training is already in progress.")
    _training_active = True
    try:
        return run_baseline_experiments(
            csv_path=CBC_DATASET_PATH,
            artifacts_dir=ARTIFACTS_DIR,
            results_dir=RESULTS_DIR,
        )
    finally:
        _training_active = False
        _training_lock.release()


@app.post("/train", response_model=TrainResponse)
async def train_baselines():
    try:
        output = await run_in_threadpool(_execute_training_sync)
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}") from exc

    summary = output["summary"]
    return TrainResponse(
        status="completed",
        message="Baseline models trained, evaluated on held-out test set, and persisted.",
        trained_at=summary["trained_at"],
        dataset_name=summary["dataset_name"],
        original_rows=summary["original_rows"],
        deduplicated_rows=summary["deduplicated_rows"],
        train_rows=summary["split_info"]["train_rows"],
        test_rows=summary["split_info"]["test_rows"],
        models_trained=summary["models_trained"],
        summary=summary,
    )


@app.get("/results")
def get_results():
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise HTTPException(
            status_code=404,
            detail="No baseline experiment results found yet. Run POST /train first.",
        )
    return saved


@app.get("/models")
def get_models():
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise HTTPException(
            status_code=404,
            detail="No trained baseline models found yet. Run POST /train first.",
        )
    return {
        "models": list(saved["models"].values()),
        "comparison_table": saved["summary"]["comparison_table"],
    }


@app.get("/models/{model_name}/metrics")
def get_model_metrics(model_name: str):
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise HTTPException(status_code=404, detail="Experiment results not generated yet.")
    if model_name not in saved["model_metrics"]:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    return {
        "model": saved["models"].get(model_name),
        "metrics": saved["model_metrics"][model_name],
        "classification_report": saved["classification_reports"].get(model_name, []),
        "cross_validation": saved["cross_validation"].get(model_name),
    }


@app.get("/models/{model_name}/confusion-matrix")
def get_model_confusion_matrix(model_name: str):
    saved = load_saved_results(RESULTS_DIR, ARTIFACTS_DIR)
    if not saved:
        raise HTTPException(status_code=404, detail="Experiment results not generated yet.")
    if model_name not in saved["confusion_matrices"]:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")
    return saved["confusion_matrices"][model_name]



_audit_lock = threading.Lock()


@app.get("/reliability-audit")
def get_reliability_audit():
    saved = load_saved_reliability_audit(RELIABILITY_AUDIT_DIR)
    if not saved:
        raise HTTPException(
            status_code=404,
            detail="Reliability audit results not generated yet. Run POST /reliability-audit/run first.",
        )
    return saved


def _execute_audit_sync():
    if not _audit_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Reliability audit is already running.")
    try:
        return run_reliability_audit(CBC_DATASET_PATH, RELIABILITY_AUDIT_DIR)
    finally:
        _audit_lock.release()


@app.post("/reliability-audit/run")
async def trigger_reliability_audit():
    try:
        return await run_in_threadpool(_execute_audit_sync)
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reliability audit failed: {exc}") from exc



_uncertainty_lock = threading.Lock()
_uncertainty_active = False


@app.get("/uncertainty/status", response_model=UncertaintyStatusResponse)
def get_uncertainty_status() -> UncertaintyStatusResponse:
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    models = saved.get("stage4_summary", {}).get("evaluated_models", []) if saved else []
    bundle_ready = (STAGE4_ARTIFACTS_DIR / "stage4_runtime_bundle.joblib").exists()
    return UncertaintyStatusResponse(
        status="ok",
        stage="Stage 4: Uncertainty-Aware ML, Calibration & Selective Prediction",
        results_available=bool(saved),
        evaluation_in_progress=_uncertainty_active,
        artifacts_ready=bundle_ready,
        evaluated_models=models,
        artifacts_dir=str(STAGE4_ARTIFACTS_DIR),
        results_dir=str(STAGE4_RESULTS_DIR),
    )


def _execute_stage4_sync():
    global _uncertainty_active
    if not _uncertainty_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Stage 4 uncertainty evaluation is already running.")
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


@app.post("/uncertainty/evaluate")
async def evaluate_uncertainty():
    try:
        return await run_in_threadpool(_execute_stage4_sync)
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Uncertainty evaluation failed: {exc}") from exc


@app.get("/uncertainty/results")
def get_uncertainty_results():
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    if not saved:
        raise HTTPException(status_code=404, detail="Stage 4 results not generated yet. Run POST /uncertainty/evaluate first.")
    return saved


@app.get("/uncertainty/calibration")
def get_uncertainty_calibration():
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    if not saved:
        raise HTTPException(status_code=404, detail="Stage 4 calibration results not generated yet.")
    return {
        "calibration_results": saved["calibration_results"],
        "calibration_curves": saved["calibration_curves"],
        "reliability_diagrams_data": saved["reliability_diagrams_data"],
    }


@app.get("/uncertainty/risk-coverage")
def get_uncertainty_risk_coverage():
    saved = load_saved_stage4_results(STAGE4_RESULTS_DIR)
    if not saved:
        raise HTTPException(status_code=404, detail="Stage 4 risk-coverage results not generated yet.")
    return {
        "risk_coverage_results": saved["risk_coverage_results"],
        "selective_prediction_results": saved["selective_prediction_results"],
        "threshold_selection_results": saved["threshold_selection_results"],
    }


@app.post("/uncertainty/predict")
def uncertainty_predict(payload: UncertaintyPredictRequest):
    try:
        thresholds_dict = payload.thresholds.model_dump() if payload.thresholds else None
        return predict_sample_with_uncertainty(
            raw_features=payload.features,
            model_key=payload.model_key,
            calibration_method=payload.calibration_method,
            custom_thresholds=thresholds_dict,
            artifacts_dir=STAGE4_ARTIFACTS_DIR,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction evaluation failed due to an internal error.") from exc



@app.post("/ocr/extract")
async def extract_report_ocr(
    file: UploadFile = File(...),
    mime_type: Optional[str] = Form(default=None),
):
    declared_mime = (mime_type or file.content_type or "").strip().lower()
    if declared_mime not in ("application/pdf", "image/png", "image/jpeg"):
        raise HTTPException(status_code=400, detail="Only PDF, PNG, or JPEG documents are supported for extraction.")

    try:
        file_bytes = await file.read()
        if len(file_bytes) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded document exceeds 10 MB limit.")
        return await run_in_threadpool(extract_and_parse_report, file_bytes, declared_mime)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Document OCR extraction failed due to an internal processing error.") from exc


# -----------------------------
# Stage 6: Evidence Retrieval & RAG Knowledge Base
# -----------------------------

@app.get("/rag/status")
def rag_status():
    return get_rag_store().get_status()


@app.get("/rag/chunks/{source_id}")
def rag_get_source_chunks(source_id: str):
    store = get_rag_store()
    chunks = store.get_source_chunks(source_id)
    return {
        "sourceId": source_id,
        "chunkCount": len(chunks),
        "chunks": chunks,
    }


@app.post("/rag/ingest")
async def rag_ingest_file(
    file: UploadFile = File(...),
    source_meta: str = Form(...),
    chunk_size: int = Form(default=DEFAULT_CHUNK_SIZE),
    chunk_overlap: int = Form(default=DEFAULT_CHUNK_OVERLAP),
    reject_duplicate_hash: bool = Form(default=True),
):
    try:
        meta_dict = json.loads(source_meta)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON in source_meta.") from exc

    file_bytes = await file.read()
    if len(file_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Knowledge document exceeds 15 MB limit.")

    store = get_rag_store()
    try:
        return await run_in_threadpool(
            store.ingest_source_bytes,
            meta_dict,
            file_bytes,
            file.filename or "document.txt",
            file.content_type,
            chunk_size,
            chunk_overlap,
            reject_duplicate_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG ingestion failed: {exc}") from exc


@app.post("/rag/ingest-text")
async def rag_ingest_text(payload: RagIngestTextRequest):
    store = get_rag_store()
    try:
        return await run_in_threadpool(
            store.ingest_source_bytes,
            payload.source_meta,
            payload.text.encode("utf-8"),
            payload.filename,
            "text/plain",
            payload.chunk_size,
            payload.chunk_overlap,
            payload.reject_duplicate_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG text ingestion failed: {exc}") from exc


@app.delete("/rag/sources/{source_id}")
def rag_delete_source(source_id: str):
    return get_rag_store().remove_source(source_id)


@app.post("/rag/retrieve")
async def rag_retrieve(payload: RagRetrieveRequest):
    store = get_rag_store()
    try:
        return await run_in_threadpool(
            store.retrieve,
            payload.query,
            payload.top_k,
            payload.mode,
            payload.source_id,
            payload.topic,
            payload.min_score,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG retrieval failed: {exc}") from exc


@app.post("/rag/rebuild")
async def rag_rebuild(payload: Optional[RagRebuildRequest] = None):
    store = get_rag_store()
    chunks = payload.chunks if payload and payload.chunks is not None else None
    return await run_in_threadpool(store.rebuild_from_chunks, chunks)


@app.get("/rag/curated-manifest")
def rag_curated_manifest():
    manifest = load_curated_corpus_manifest()
    enriched = []
    for entry in manifest:
        fpath = KNOWLEDGE_CORPUS_DIR / entry["filename"]
        enriched.append({**entry, "fileExists": fpath.exists()})
    return {"sources": enriched}


@app.post("/rag/curated/{slug}/ingest")
async def rag_ingest_curated_entry(slug: str, source_id: Optional[str] = None):
    manifest = load_curated_corpus_manifest()
    entry = next((m for m in manifest if m["slug"] == slug), None)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Curated corpus entry '{slug}' not found.")
    fpath = KNOWLEDGE_CORPUS_DIR / entry["filename"]
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Curated file '{entry['filename']}' missing on disk.")

    raw_bytes = fpath.read_bytes()
    resolved_id = source_id or entry["slug"]
    meta = {
        "sourceId": resolved_id,
        "title": entry["title"],
        "organizationOrAuthor": entry["organizationOrAuthor"],
        "url": entry["url"],
        "publicationType": entry["publicationType"],
        "topics": entry["topics"],
        "licenseInfo": entry["licenseInfo"],
        "reliabilityTier": entry["reliabilityTier"],
        "retrievalDate": entry["retrievalDate"],
        "version": "1.0",
    }
    store = get_rag_store()
    try:
        return await run_in_threadpool(
            store.ingest_source_bytes,
            meta,
            raw_bytes,
            entry["filename"],
            "text/html",
            DEFAULT_CHUNK_SIZE,
            DEFAULT_CHUNK_OVERLAP,
            False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/rag/evaluation")
def rag_get_evaluation():
    if not EVAL_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="Stage 6 retrieval evaluation report not generated yet.")
    return json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))


@app.post("/rag/evaluation/run")
async def rag_run_evaluation():
    return await run_in_threadpool(run_retrieval_evaluation, None, True)


# -----------------------------
# Stage 7: Evidence-Grounded Lab Interpretation
# -----------------------------


@app.get("/interpret/status")
def interpretation_provider_status():
    return get_llm_status()


@app.post("/interpret/test-connection")
async def interpretation_test_connection():
    return await run_in_threadpool(test_llm_connection)


@app.post("/interpret/report")
async def interpret_report_endpoint(payload: InterpretReportRequest):
    try:
        return await run_in_threadpool(
            interpret_lab_report,
            payload.model_dump(),
            None,
            None,
            payload.requireConfirmed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Laboratory interpretation pipeline encountered an internal processing error.",
        ) from exc


@app.post("/interpret/chat")
async def interpret_chat_endpoint(payload: ReportChatRequest):
    try:
        return await run_in_threadpool(answer_report_question, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Report-aware chat encountered an internal processing error.",
        ) from exc


@app.post("/chat")
async def general_chat_endpoint(payload: GeneralChatRequest):
    try:
        return await run_in_threadpool(answer_general_question, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderUnavailableError as exc:
        status = 429 if exc.category == "rate_limit" else 503
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="The assistant could not complete this response. Please try again.",
        ) from exc


@app.get("/interpret/evaluation")
def get_stage7_evaluation():
    if not STAGE7_EVAL_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="Stage 7 evaluation report not generated yet.")
    return json.loads(STAGE7_EVAL_JSON_PATH.read_text(encoding="utf-8"))


@app.post("/interpret/evaluation/run")
async def run_stage7_evaluation_endpoint():
    return await run_in_threadpool(run_stage7_evaluation, None, True)


_benchmark_lock = threading.Lock()


@app.get("/benchmark/dataset")
def get_benchmark_dataset_endpoint():
    try:
        return get_benchmark_dataset_info()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load benchmark dataset: {exc}") from exc


@app.get("/benchmark/experiments")
def list_benchmark_experiments_endpoint():
    return {"experiments": list_benchmark_experiments()}


@app.get("/benchmark/experiments/{experiment_id}")
def get_benchmark_experiment_endpoint(experiment_id: str):
    try:
        return load_benchmark_experiment(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/benchmark/experiments/{experiment_id}/export")
def export_benchmark_experiment_endpoint(experiment_id: str):
    try:
        data = load_benchmark_experiment(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return JSONResponse(
        content=data,
        headers={
            "Content-Disposition": f'attachment; filename="{experiment_id}.json"',
        },
    )


@app.post("/benchmark/run")
async def run_benchmark_endpoint(payload: BenchmarkRunRequest):
    if not _benchmark_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="A Stage 8A benchmark experiment is already running. Wait for it to finish before launching another run.",
        )

    def _run_locked():
        try:
            return run_benchmark_experiment(
                experiment_name=payload.experimentName,
                notes=payload.notes,
                smoke_subset=payload.smokeSubset,
                categories=payload.categories,
                max_cases=payload.maxCases,
                seed=payload.seed,
                inter_case_delay_seconds=payload.interCaseDelaySeconds,
            )
        finally:
            _benchmark_lock.release()

    try:
        return await run_in_threadpool(_run_locked)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Benchmark execution failed: {exc}") from exc


@app.get("/audit/claims/experiments")
def list_stage8b_experiments_endpoint():
    return {"experiments": list_audited_experiments()}


@app.get("/audit/claims/experiment/{experiment_id}")
def get_stage8b_audit_endpoint(experiment_id: str):
    try:
        return load_claim_audit_for_experiment(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/audit/claims/experiment/{experiment_id}")
async def run_stage8b_audit_endpoint(experiment_id: str, payload: Optional[AuditExperimentRequest] = None):
    use_llm = bool(payload.useLlmVerifier) if payload else False
    try:
        return await run_in_threadpool(
            run_claim_audit_for_experiment,
            experiment_id,
            use_llm_verifier=use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stage 8B claim audit failed: {exc}") from exc


@app.patch("/audit/claims/experiment/{experiment_id}/cases/{case_id}/claims/{claim_id}/review")
def override_stage8b_claim_review_endpoint(
    experiment_id: str,
    case_id: str,
    claim_id: str,
    payload: HumanClaimOverrideRequest,
):
    try:
        return apply_human_claim_override(experiment_id, case_id, claim_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/audit/claims/interpretation")
async def audit_single_interpretation_endpoint(payload: AuditInterpretationRequest):
    try:
        llm = get_llm_provider() if payload.useLlmVerifier else None
        rep = await run_in_threadpool(
            audit_interpretation_claims,
            payload.interpretationPayload,
            case_id=payload.caseId,
            report_id=payload.reportId,
            interpretation_id=payload.interpretationId,
            use_llm_verifier=payload.useLlmVerifier,
            llm_provider=llm,
        )
        return rep.model_dump(mode="json")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Interpretation claim audit failed: {exc}") from exc


# ==============================================================================
# Stage 8C Comparative Evaluation & Stage 8D Robustness / Reproducibility Routes
# ==============================================================================


@app.get("/compare/runs")
def list_comparative_runs_endpoint():
    return {"comparisons": list_comparative_evaluations()}


@app.get("/compare/runs/{comparison_id}")
def get_comparative_run_endpoint(comparison_id: str):
    try:
        return load_comparative_evaluation(comparison_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/compare/run")
async def run_comparative_endpoint(payload: Optional[ComparativeRunRequest] = None):
    req = payload or ComparativeRunRequest()
    try:
        return await run_in_threadpool(
            run_comparative_evaluation,
            comparison_name=req.comparisonName,
            categories=req.categories,
            max_cases=req.maxCases,
            smoke_subset=req.smokeSubset,
            inter_case_delay_seconds=req.interCaseDelaySeconds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stage 8C comparison failed: {exc}") from exc


@app.get("/robustness/metric-dictionary")
def get_metric_dictionary_endpoint():
    return {"metrics": METRIC_DICTIONARY}


@app.get("/robustness/runs")
def list_robustness_runs_endpoint():
    return {"runs": list_stage8d_validations()}


@app.get("/robustness/runs/{run_id}")
def get_robustness_run_endpoint(run_id: str):
    try:
        return load_stage8d_validation(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/robustness/runs/{run_id}/export.json")
def export_robustness_json_endpoint(run_id: str):
    try:
        data = load_stage8d_validation(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(
        content=data,
        headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'},
    )


@app.get("/robustness/runs/{run_id}/export.csv")
def export_robustness_csv_endpoint(run_id: str):
    try:
        csv_text = export_stage8d_csv(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_summary.csv"'},
    )


@app.post("/robustness/run")
async def run_robustness_endpoint(payload: Optional[RobustnessRunRequest] = None):
    req = payload or RobustnessRunRequest()
    try:
        return await run_in_threadpool(
            run_stage8d_validation_suite,
            run_name=req.runName,
            repeats=req.repeats,
            inter_call_delay_seconds=req.interCallDelaySeconds,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stage 8D robustness validation failed: {exc}") from exc
