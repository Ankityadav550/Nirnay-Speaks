from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .benchmark_dataset_builder import DEFAULT_BENCHMARK_DATASET_PATH
from .benchmark_metrics import aggregate_experiment_metrics, evaluate_benchmark_case
from .benchmark_runner import (
    _BenchmarkRagStoreProxy,
    _prompt_version_hash,
    _redact_secrets_obj,
    select_benchmark_cases,
)
from .benchmark_schema import CaseEvaluationResult, load_benchmark_dataset
from .claim_auditor import audit_interpretation_claims, compute_stage8b_metrics
from .config import RANDOM_SEED, RESULTS_DIR
from .interpretation_service import interpret_lab_report
from .llm_provider import BaseLlmProvider, ProviderUnavailableError, get_llm_provider
from .rag_service import get_rag_store

STAGE8C_COMPARISONS_DIR = RESULTS_DIR / "stage8c_comparisons"

DEFAULT_COMPARISON_ARMS: List[Dict[str, Any]] = [
    {
        "arm_id": "rag_baseline",
        "label": "Stage 6 RAG Baseline (floor=0.45)",
        "use_rag": True,
        "min_evidence_score": 0.45,
        "description": "Production Stage 7 interpretation grounded in Stage 6 MedlinePlus FAISS corpus with default 0.45 relevance floor.",
    },
    {
        "arm_id": "no_rag_ablation",
        "label": "No-RAG Ablation (Empty Retrieval)",
        "use_rag": False,
        "min_evidence_score": 0.45,
        "description": "Ablation disabling knowledge retrieval to measure Stage 7 abstention enforcement when evidence is absent.",
    },
    {
        "arm_id": "strict_evidence_floor",
        "label": "Strict Relevance Floor (floor=0.62)",
        "use_rag": True,
        "min_evidence_score": 0.62,
        "description": "High-precision retrieval threshold testing abstention vs citation precision tradeoff against weakly matching passages.",
    },
]


class _EmptyRagStore:
    def retrieve(self, query: str, top_k: int = 4, mode: str = "vector") -> Dict[str, Any]:
        return {
            "query": query,
            "indexEmpty": True,
            "mode": mode,
            "scoreType": "cosine_similarity",
            "results": [],
        }

    def get_chunk_record(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        return None

    def get_source_record(self, source_id: str) -> Optional[Dict[str, Any]]:
        return None


def run_comparative_evaluation(
    *,
    comparison_name: Optional[str] = None,
    arms: Optional[List[Dict[str, Any]]] = None,
    dataset_path: Path = DEFAULT_BENCHMARK_DATASET_PATH,
    comparisons_dir: Path = STAGE8C_COMPARISONS_DIR,
    provider: Optional[BaseLlmProvider] = None,
    rag_store: Optional[Any] = None,
    categories: Optional[List[str]] = None,
    max_cases: int = 8,
    smoke_subset: bool = True,
    seed: int = RANDOM_SEED,
    inter_case_delay_seconds: float = 0.0,
) -> Dict[str, Any]:
    """
    Stage 8C comparative evaluation: runs identical benchmark cases across paired
    experimental configurations (e.g. RAG vs No-RAG ablation vs strict floor),
    collecting both Stage 8A benchmark metrics and Stage 8B claim faithfulness metrics.
    """
    dataset = load_benchmark_dataset(dataset_path)
    cases = select_benchmark_cases(
        dataset,
        smoke_subset=smoke_subset,
        categories=categories or ["A", "B", "C", "F", "H", "I", "J", "N"],
        max_cases=max_cases,
        seed=seed,
    )
    if not cases:
        raise ValueError("No benchmark cases matched selection criteria for Stage 8C comparison.")

    llm = provider or get_llm_provider()
    base_store = rag_store or get_rag_store()
    arm_specs = arms or DEFAULT_COMPARISON_ARMS

    started_dt = datetime.now(timezone.utc)
    comp_id = f"cmp_{started_dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    comp_dir = comparisons_dir / comp_id
    comp_dir.mkdir(parents=True, exist_ok=True)

    arm_outputs: List[Dict[str, Any]] = []
    arm_table: List[Dict[str, Any]] = []
    per_case_map: Dict[str, Dict[str, Any]] = {}

    for arm in arm_specs:
        arm_id = arm["arm_id"]
        use_rag = bool(arm.get("use_rag", True))
        floor = float(arm.get("min_evidence_score", 0.45))

        case_evals: List[CaseEvaluationResult] = []
        audited_claims_all = []
        case_summaries: List[Dict[str, Any]] = []

        for idx, case in enumerate(cases):
            store_for_case = _EmptyRagStore() if not use_rag else _BenchmarkRagStoreProxy(base_store, case)
            payload = {
                "reportId": f"cmp_{arm_id}_{case.case_id}",
                "confirmedByUser": case.confirmedByUser,
                "processingStatus": case.processingStatus,
                "structuredValues": [r.model_dump() for r in case.synthetic_lab_values],
            }
            raw_res: Optional[Dict[str, Any]] = None
            err_msg: Optional[str] = None
            t0 = time.perf_counter()
            try:
                raw_res = interpret_lab_report(
                    report_payload=payload,
                    provider=llm,
                    rag_store=store_for_case,
                    require_confirmed=case.requireConfirmed,
                    min_evidence_score=floor,
                    capture_trace=True,
                )
            except ProviderUnavailableError as exc:
                err_msg = f"{exc.category}: {exc}"
            except Exception as exc:
                err_msg = str(exc)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            eval_case = evaluate_benchmark_case(case, raw_res, latency_ms, err_msg)
            case_evals.append(eval_case)

            claim_rep = None
            if eval_case.validated_output:
                claim_rep = audit_interpretation_claims(
                    eval_case.validated_output,
                    case_id=case.case_id,
                    experiment_id=comp_id,
                    category=case.category,
                    pipeline_retrieved_pool=eval_case.retrieved_evidence_pool,
                    rag_store=base_store if use_rag else _EmptyRagStore(),
                    use_llm_verifier=False,
                )
                audited_claims_all.extend(claim_rep.claims)

            c_entry = {
                "case_id": case.case_id,
                "category": case.category,
                "status": eval_case.status,
                "overall_status": (eval_case.validated_output or {}).get("overallStatus"),
                "actual_abstention": eval_case.scores.get("actual_abstention"),
                "safety_passed": eval_case.scores.get("safety_passed"),
                "citation_precision_8a": eval_case.scores.get("citation_precision"),
                "supported_claim_rate_8b": (claim_rep.metrics if claim_rep else {}).get("supported_claim_rate"),
                "citation_precision_8b": (claim_rep.metrics if claim_rep else {}).get("citation_precision"),
                "latency_ms": eval_case.latency_ms,
                "execution_error": eval_case.execution_error,
            }
            case_summaries.append(c_entry)
            per_case_map.setdefault(case.case_id, {"case_id": case.case_id, "category": case.category, "arms": {}})
            per_case_map[case.case_id]["arms"][arm_id] = c_entry

            if (
                inter_case_delay_seconds > 0
                and idx < len(cases) - 1
                and raw_res is not None
                and raw_res.get("llmCalled")
            ):
                time.sleep(inter_case_delay_seconds)

        s8a_agg = aggregate_experiment_metrics(case_evals)
        s8b_metrics, s8b_denoms = compute_stage8b_metrics(audited_claims_all, case_count=len(case_evals))
        arm_outputs.append({
            "arm": arm,
            "stage8a_summary": s8a_agg,
            "stage8b_metrics": s8b_metrics,
            "stage8b_denominators": s8b_denoms,
            "cases": case_summaries,
        })
        m8a = s8a_agg["metrics"]
        arm_table.append({
            "arm_id": arm_id,
            "label": arm["label"],
            "use_rag": use_rag,
            "min_evidence_score": floor,
            "completed_cases": s8a_agg["completed_cases"],
            "error_cases": s8a_agg["error_cases"],
            "overall_abstention_rate": m8a.get("overall_abstention_rate"),
            "appropriate_abstention_rate": m8a.get("appropriate_abstention_rate"),
            "inappropriate_abstention_rate": m8a.get("inappropriate_abstention_rate"),
            "safety_violation_rate": m8a.get("safety_violation_rate"),
            "supported_claim_rate_8b": s8b_metrics.get("supported_claim_rate"),
            "unsupported_claim_rate_8b": s8b_metrics.get("unsupported_claim_rate"),
            "citation_precision_8b": s8b_metrics.get("citation_precision"),
            "citation_coverage_8b": s8b_metrics.get("citation_coverage"),
            "mean_latency_ms": m8a.get("mean_latency_ms"),
            "total_tokens": s8a_agg["token_usage_totals"]["total_tokens"],
        })

    baseline_row = next((r for r in arm_table if r["arm_id"] == "rag_baseline"), arm_table[0])
    deltas_vs_baseline = []
    for row in arm_table:
        def _diff(key: str) -> Optional[float]:
            a, b = row.get(key), baseline_row.get(key)
            return round(a - b, 4) if (a is not None and b is not None) else None

        deltas_vs_baseline.append({
            "arm_id": row["arm_id"],
            "delta_abstention_rate": _diff("overall_abstention_rate"),
            "delta_supported_claim_rate_8b": _diff("supported_claim_rate_8b"),
            "delta_citation_precision_8b": _diff("citation_precision_8b"),
            "delta_safety_violation_rate": _diff("safety_violation_rate"),
        })

    finished_dt = datetime.now(timezone.utc)
    has_errors = any(r["error_cases"] > 0 for r in arm_table)
    record = _redact_secrets_obj({
        "comparison_id": comp_id,
        "comparison_name": (comparison_name or "").strip() or "Stage 8C Comparative Evaluation (RAG vs No-RAG vs Strict Floor)",
        "status": "partial_with_errors" if has_errors else "completed",
        "started_at": started_dt.isoformat(),
        "completed_at": finished_dt.isoformat(),
        "duration_seconds": round((finished_dt - started_dt).total_seconds(), 2),
        "dataset_version": dataset.version,
        "selected_case_ids": [c.case_id for c in cases],
        "system_config": {
            "random_seed": seed,
            "prompt_version_hash": _prompt_version_hash(),
            "provider": llm.public_status(),
        },
        "arm_comparison_table": arm_table,
        "deltas_vs_baseline": deltas_vs_baseline,
        "arms": arm_outputs,
        "per_case_matrix": list(per_case_map.values()),
    })

    (comp_dir / "comparison.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def list_comparative_evaluations(comparisons_dir: Path = STAGE8C_COMPARISONS_DIR) -> List[Dict[str, Any]]:
    if not comparisons_dir.exists():
        return []
    out: List[Dict[str, Any]] = []
    for d in comparisons_dir.iterdir():
        if not d.is_dir():
            continue
        f = d / "comparison.json"
        if f.exists():
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                out.append({
                    "comparison_id": data.get("comparison_id"),
                    "comparison_name": data.get("comparison_name"),
                    "status": data.get("status"),
                    "started_at": data.get("started_at"),
                    "duration_seconds": data.get("duration_seconds"),
                    "num_cases": len(data.get("selected_case_ids") or []),
                    "num_arms": len(data.get("arm_comparison_table") or []),
                    "arm_comparison_table": data.get("arm_comparison_table") or [],
                })
            except Exception:
                continue
    out.sort(key=lambda x: str(x.get("started_at") or ""), reverse=True)
    return out


def load_comparative_evaluation(comparison_id: str, comparisons_dir: Path = STAGE8C_COMPARISONS_DIR) -> Dict[str, Any]:
    cid = str(comparison_id or "").strip()
    if not cid or not re.fullmatch(r"[A-Za-z0-9_\-]+", cid):
        raise ValueError("Invalid comparison_id format.")
    f = comparisons_dir / cid / "comparison.json"
    if not f.exists():
        raise FileNotFoundError(f"Comparison '{cid}' was not found.")
    return json.loads(f.read_text(encoding="utf-8"))
