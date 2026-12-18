from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .benchmark_runner import STAGE8A_RESULTS_DIR, load_benchmark_experiment
from .claim_audit_schema import (
    CaseClaimAuditReport,
    ClaimAuditRecord,
    HumanClaimOverrideRequest,
)
from .claim_auditor import (
    STAGE8B_EVALUATOR_VERSION,
    audit_interpretation_claims,
    compute_stage8b_metrics,
    summarize_failure_patterns,
)
from .config import RESULTS_DIR
from .llm_provider import get_llm_provider
from .rag_service import get_rag_store

STAGE8B_AUDITS_DIR = RESULTS_DIR / "stage8b_audits"
_VALID_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{3,80}$")


def _validate_id(val: str, label: str = "id") -> str:
    cleaned = str(val or "").strip()
    if not _VALID_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {label} format: '{val}'.")
    return cleaned


def run_claim_audit_for_experiment(
    experiment_id: str,
    *,
    experiments_dir: Path = STAGE8A_RESULTS_DIR,
    audits_dir: Path = STAGE8B_AUDITS_DIR,
    rag_store: Optional[Any] = None,
    use_llm_verifier: bool = False,
    llm_provider: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Audit all completed cases inside an immutable Stage 8A experiment artifact
    and persist Stage 8B claim faithfulness + citation audit results separately.
    """
    eid = _validate_id(experiment_id, "experiment_id")
    exp_data = load_benchmark_experiment(eid, results_dir=experiments_dir)
    store = rag_store or get_rag_store()
    provider = llm_provider or (get_llm_provider() if use_llm_verifier else None)

    case_reports: List[CaseClaimAuditReport] = []
    all_claims: List[ClaimAuditRecord] = []

    for c in exp_data.get("cases") or []:
        validated = c.get("validated_output")
        if not validated:
            continue
        case_rep = audit_interpretation_claims(
            validated,
            case_id=c.get("case_id"),
            experiment_id=eid,
            category=c.get("category"),
            pipeline_retrieved_pool=c.get("retrieved_evidence_pool") or {},
            rag_store=store,
            use_llm_verifier=use_llm_verifier,
            llm_provider=provider,
        )
        case_reports.append(case_rep)
        all_claims.extend(case_rep.claims)

    agg_metrics, agg_denominators = compute_stage8b_metrics(all_claims, case_count=len(case_reports))
    agg_failures = summarize_failure_patterns(all_claims)
    sys_cfg = exp_data.get("system_config") or {}
    ds_meta = exp_data.get("dataset_meta") or {}

    now_iso = datetime.now(timezone.utc).isoformat()
    audit_payload = {
        "experiment_id": eid,
        "experiment_name": exp_data.get("experiment_name"),
        "audited_at": now_iso,
        "evaluator_version": STAGE8B_EVALUATOR_VERSION,
        "use_llm_verifier": bool(use_llm_verifier),
        "comparison_metadata": {
            "provider": (sys_cfg.get("provider") or {}).get("provider"),
            "model": (sys_cfg.get("provider") or {}).get("model"),
            "prompt_version_hash": sys_cfg.get("prompt_version_hash"),
            "retrieval_backend": sys_cfg.get("retrieval_backend"),
            "dataset_version": ds_meta.get("dataset_version"),
            "run_mode": exp_data.get("run_mode"),
        },
        "disclaimer": (
            "Stage 8B claim faithfulness & citation audit scores are automated/human-reviewed research metrics; "
            "they are not clinical medical validation."
        ),
        "automated_metrics": agg_metrics,
        "automated_denominators": agg_denominators,
        "effective_metrics_with_overrides": agg_metrics,
        "effective_denominators": agg_denominators,
        "failure_summary": agg_failures,
        "cases": [cr.model_dump(mode="json") for cr in case_reports],
    }

    target_dir = audits_dir / eid
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    return audit_payload


def load_claim_audit_for_experiment(
    experiment_id: str,
    *,
    audits_dir: Path = STAGE8B_AUDITS_DIR,
) -> Dict[str, Any]:
    eid = _validate_id(experiment_id, "experiment_id")
    audit_file = audits_dir / eid / "audit.json"
    if not audit_file.exists():
        raise FileNotFoundError(f"Stage 8B claim audit for experiment '{eid}' has not been generated yet.")
    return json.loads(audit_file.read_text(encoding="utf-8"))


def list_audited_experiments(
    *,
    experiments_dir: Path = STAGE8A_RESULTS_DIR,
    audits_dir: Path = STAGE8B_AUDITS_DIR,
) -> List[Dict[str, Any]]:
    from .benchmark_runner import list_benchmark_experiments

    exps = list_benchmark_experiments(results_dir=experiments_dir)
    enriched: List[Dict[str, Any]] = []
    for item in exps:
        eid = item.get("experiment_id")
        audit_file = audits_dir / str(eid) / "audit.json"
        audit_info = None
        if audit_file.exists():
            try:
                loaded = json.loads(audit_file.read_text(encoding="utf-8"))
                audit_info = {
                    "audited_at": loaded.get("audited_at"),
                    "total_claims": (loaded.get("effective_denominators") or {}).get("total_claims", 0),
                    "human_overridden_claims": (loaded.get("effective_denominators") or {}).get("human_overridden_claims", 0),
                    "supported_claim_rate": (loaded.get("effective_metrics_with_overrides") or {}).get("supported_claim_rate"),
                    "citation_precision": (loaded.get("effective_metrics_with_overrides") or {}).get("citation_precision"),
                }
            except Exception:
                audit_info = None
        enriched.append({**item, "stage8b_audit": audit_info})
    return enriched


def apply_human_claim_override(
    experiment_id: str,
    case_id: str,
    claim_id: str,
    override: HumanClaimOverrideRequest,
    *,
    audits_dir: Path = STAGE8B_AUDITS_DIR,
) -> Dict[str, Any]:
    """
    Record a human reviewer's override of an audited claim's support status while
    strictly preserving the original automated assessment and baseline metrics.
    """
    audit = load_claim_audit_for_experiment(experiment_id, audits_dir=audits_dir)
    target_claim: Optional[Dict[str, Any]] = None
    target_case: Optional[Dict[str, Any]] = None

    for c in audit.get("cases") or []:
        if c.get("case_id") == case_id:
            target_case = c
            for cl in c.get("claims") or []:
                if cl.get("claim_id") == claim_id:
                    target_claim = cl
                    break
            break

    if target_claim is None or target_case is None:
        raise FileNotFoundError(f"Claim '{claim_id}' under case '{case_id}' was not found in audit '{experiment_id}'.")

    now_iso = datetime.now(timezone.utc).isoformat()
    # NEVER alter original_automated_status or original_automated_rationale!
    target_claim["human_review_status"] = "overridden"
    target_claim["human_reviewed_status"] = override.human_reviewed_status
    target_claim["reviewer_reason"] = override.reviewer_reason.strip()
    target_claim["review_timestamp"] = now_iso

    # Recompute effective case metrics with human overrides while preserving automated_metrics untouched
    case_claim_objs = [ClaimAuditRecord.model_validate(cl) for cl in target_case.get("claims") or []]
    c_metrics, c_denoms = compute_stage8b_metrics(case_claim_objs, case_count=1)
    target_case["metrics"] = c_metrics
    target_case["denominators"] = c_denoms

    all_claim_objs = [
        ClaimAuditRecord.model_validate(cl)
        for cs in audit.get("cases") or []
        for cl in cs.get("claims") or []
    ]
    eff_metrics, eff_denoms = compute_stage8b_metrics(all_claim_objs, case_count=len(audit.get("cases") or []))
    audit["effective_metrics_with_overrides"] = eff_metrics
    audit["effective_denominators"] = eff_denoms

    eid = _validate_id(experiment_id, "experiment_id")
    (audits_dir / eid / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return {
        "experiment_id": eid,
        "case_id": case_id,
        "claim": target_claim,
        "effective_metrics_with_overrides": eff_metrics,
        "effective_denominators": eff_denoms,
        "automated_metrics": audit.get("automated_metrics"),
    }
