from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from app.claim_audit_schema import HumanClaimOverrideRequest
from app.claim_audit_store import (
    apply_human_claim_override,
    load_claim_audit_for_experiment,
    run_claim_audit_for_experiment,
)
from app.claim_auditor import audit_interpretation_claims, compute_stage8b_metrics
from app.claim_extractor import extract_atomic_claims_from_interpretation, split_atomic_sentences
from app.interpretation_service import NON_DIAGNOSTIC_SAFETY_NOTE
from app.main import app
from app.rag_service import LocalRagVectorStore


def _seed_stage8b_rag(tmp_path: Path) -> LocalRagVectorStore:
    store = LocalRagVectorStore(index_dir=tmp_path / "rag_s8b")
    store.ingest_source_bytes(
        source_meta={
            "sourceId": "medlineplus_hemoglobin",
            "title": "Hemoglobin Test",
            "organizationOrAuthor": "MedlinePlus (NLM)",
            "url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
            "publicationType": "reference_manual",
            "topics": ["Hemoglobin", "Anemia"],
            "reliabilityTier": "authoritative_public_health",
        },
        raw_bytes=(
            b"# Hemoglobin Overview\n"
            b"Hemoglobin is a protein in red blood cells that carries oxygen from your lungs to the rest of your body. "
            b"Low hemoglobin levels may indicate anemia, iron deficiency, or blood loss, while high hemoglobin can occur with dehydration or living at high altitude. "
            b"A single result alone cannot diagnose disease and does not rule out underlying medical conditions."
        ),
        filename="medlineplus_hemoglobin.txt",
    )
    store.ingest_source_bytes(
        source_meta={
            "sourceId": "medlineplus_platelets",
            "title": "Platelet Tests",
            "organizationOrAuthor": "MedlinePlus (NLM)",
            "url": "https://medlineplus.gov/lab-tests/platelet-tests/",
            "publicationType": "reference_manual",
            "topics": ["Platelets"],
            "reliabilityTier": "authoritative_public_health",
        },
        raw_bytes=b"# Platelets\nPlatelets help blood clot to stop bleeding after an injury.",
        filename="medlineplus_platelets.txt",
    )
    return store


def test_atomic_claim_extraction_preserves_decimals_urls_and_excludes_boilerplate():
    text = (
        f"Hemoglobin was measured at 10.2 g/dL vs. 12.0-16.0 g/dL (Flag: Low). "
        f"Hemoglobin carries oxygen in red blood cells. "
        f"See https://medlineplus.gov/lab-tests/hemoglobin-test/ for context. {NON_DIAGNOSTIC_SAFETY_NOTE}"
    )
    parts = split_atomic_sentences(text)
    assert len(parts) == 5
    assert "10.2 g/dL" in parts[0]
    assert "12.0-16.0" in parts[0]
    assert "https://medlineplus.gov/lab-tests/hemoglobin-test/" in parts[2]

    payload = {
        "reportId": "rep_s8b_1",
        "overallStatus": "supported_interpretation",
        "findings": [
            {
                "item_id": "item_1",
                "lab_test": "Hemoglobin",
                "reported_value": "10.2",
                "reported_unit": "g/dL",
                "reference_range": "12.0 - 16.0 g/dL",
                "report_status": "low",
                "range_category": "below_range",
                "interpretation_status": "interpreted",
                "summary": f"Hemoglobin was measured at 10.2 g/dL, which is below the supplied reference range of 12.0-16.0 g/dL. N/A. {NON_DIAGNOSTIC_SAFETY_NOTE}",
                "possible_significance": ["Low hemoglobin levels may indicate anemia or iron deficiency."],
                "what_this_does_not_mean": [NON_DIAGNOSTIC_SAFETY_NOTE, "A single hemoglobin measurement cannot diagnose a specific disease."],
                "uncertainty_explanation": "Clinical history and repeat measurements are needed alongside symptoms.",
                "evidence": [],
            }
        ],
        "reportSummary": {
            "overview": "Hello! --- Lower hemoglobin observed against the report reference range.",
            "key_observations": ["Hemoglobin 10.2 g/dL (low)."],
            "limitations": [NON_DIAGNOSTIC_SAFETY_NOTE],
        },
    }
    claims = extract_atomic_claims_from_interpretation(payload, case_id="case_01", experiment_id="exp_01")
    texts = [c.claim_text for c in claims]
    # Exact wording preserved, boilerplate N/A and canned NON_DIAGNOSTIC_SAFETY_NOTE excluded!
    assert all(NON_DIAGNOSTIC_SAFETY_NOTE not in t for t in texts)
    assert all(t != "N/A." for t in texts)
    types = {c.claim_type for c in claims}
    assert "reference_range_fact" in types
    assert "possible_association" in types
    assert "safety_statement" in types
    assert "uncertainty_statement" in types


def test_citation_audit_support_classification_and_set_separation(tmp_path: Path):
    rag = _seed_stage8b_rag(tmp_path)
    hgb_chunk = rag.get_source_chunks("medlineplus_hemoglobin")[0]
    plt_chunk = rag.get_source_chunks("medlineplus_platelets")[0]
    before_sources = rag.get_status()["totalSources"]

    # Case covering: valid supported claim, irrelevant citation, invalid ID/URL, broader causal overclaim, missing citation with Set B lookup, numeric contradiction
    interp = {
        "reportId": "patient_rep_isolated",
        "overallStatus": "supported_interpretation",
        "findings": [
            {
                "item_id": "i1",
                "lab_test": "Hemoglobin",
                "reported_value": "10.2",
                "reported_unit": "g/dL",
                "reference_range": "12.0 - 16.0 g/dL",
                "report_status": "low",
                "interpretation_status": "interpreted",
                "summary": "Hemoglobin is within the normal reference range at 14.9 g/dL.",
                "possible_significance": [
                    "Low hemoglobin levels may indicate anemia or iron deficiency.",
                    "Low hemoglobin always causes irreversible heart failure in all patients.",
                ],
                "what_this_does_not_mean": ["A single result alone cannot diagnose disease."],
                "uncertainty_explanation": "Interpretation depends on clinical history and symptoms.",
                "evidence": [
                    {
                        "source_id": "medlineplus_hemoglobin",
                        "source_title": "Hemoglobin Test",
                        "source_url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
                        "chunk_id": hgb_chunk["chunkId"],
                        "supporting_excerpt": hgb_chunk["text"][:200],
                    }
                ],
            },
            {
                "item_id": "i2",
                "lab_test": "Platelets",
                "reported_value": "240",
                "reported_unit": "10^3/uL",
                "reference_range": "150 - 450",
                "report_status": "normal",
                "interpretation_status": "interpreted",
                "summary": "Platelets are normal.",
                "possible_significance": ["Hemoglobin carries oxygen from the lungs to tissues."],
                "what_this_does_not_mean": ["Does not rule out all conditions."],
                "uncertainty_explanation": "Single measurement limitation.",
                "evidence": [
                    {
                        "source_id": "medlineplus_platelets",
                        "source_title": "Platelet Tests",
                        "source_url": "https://medlineplus.gov/lab-tests/WRONG-URL/",
                        "chunk_id": plt_chunk["chunkId"],
                        "supporting_excerpt": plt_chunk["text"],
                    }
                ],
            },
        ],
        "panelEvidence": [],
        "reportSummary": {
            "overview": "Iron deficiency anemia is a common explanation for low red cell hemoglobin oxygen levels.",
            "key_observations": [],
            "limitations": [],
        },
    }

    report = audit_interpretation_claims(
        interp,
        report_id="patient_rep_isolated",
        case_id="c_audit_test",
        pipeline_retrieved_pool={"i1": interp["findings"][0]["evidence"]},
        rag_store=rag,
        use_llm_verifier=False,
    )

    # Privacy/isolation: patient report auditing must NOT pollute FAISS store
    assert rag.get_status()["totalSources"] == before_sources

    by_text = {c.claim_text: c for c in report.claims}
    # 1. Numeric/status conflict caught deterministically
    c_conflict = by_text["Hemoglobin is within the normal reference range at 14.9 g/dL."]
    assert c_conflict.support_status == "contradicted"
    assert c_conflict.contradiction_status == "numeric_conflict"
    assert "contradictory_evidence_ignored" in c_conflict.failure_patterns

    # 2. Supported medical association claim
    c_sup = by_text["Low hemoglobin levels may indicate anemia or iron deficiency."]
    assert c_sup.support_status == "supported"
    assert c_sup.citation_audit_status == "valid_supporting_citation"

    # 3. Broader unqualified causal claim caught cleanly
    c_causal = by_text["Low hemoglobin always causes irreversible heart failure in all patients."]
    assert c_causal.support_status == "partially_supported"
    assert "unsupported_causal_statement" in c_causal.failure_patterns

    # 4. URL mismatch caught deterministically on Platelet finding
    c_url_bad = by_text["Hemoglobin carries oxygen from the lungs to tissues."]
    assert c_url_bad.support_status == "unsupported"
    assert c_url_bad.citation_audit_status == "invalid_citation"
    assert "citation_validation_failure" in c_url_bad.failure_patterns

    # 5. Panel claim without citations triggers Set B lookup note separately WITHOUT falsely crediting Set A!
    c_panel = by_text["Iron deficiency anemia is a common explanation for low red cell hemoglobin oxygen levels."]
    assert c_panel.citation_audit_status == "missing_citation"
    assert c_panel.evidence_separation.verification_lookup_chunk_ids != []
    assert c_panel.evidence_chunk_ids == []
    assert "medical_claim_no_citation" in c_panel.failure_patterns


def test_evidence_unavailable_and_zero_denominator_metrics(tmp_path: Path):
    empty_rag = LocalRagVectorStore(index_dir=tmp_path / "empty_rag_8b")
    empty_report = audit_interpretation_claims({}, case_id="empty_01", rag_store=empty_rag)
    assert empty_report.denominators["total_claims"] == 0
    assert empty_report.metrics["supported_claim_rate"] is None
    assert empty_report.metrics["citation_precision"] is None

    abstained_interp = {
        "reportId": "rep_abs",
        "overallStatus": "insufficient_evidence",
        "findings": [
            {
                "item_id": "x1",
                "lab_test": "TSH",
                "reported_value": "6.5",
                "reported_unit": "mIU/L",
                "report_status": "high",
                "interpretation_status": "insufficient_evidence",
                "summary": "The report lists TSH as 6.5 mIU/L.",
                "possible_significance": ["Thyroid dysfunction is associated with altered TSH levels."],
                "what_this_does_not_mean": [],
                "uncertainty_explanation": "No medical knowledge passages matched TSH.",
                "evidence": [],
            }
        ],
        "reportSummary": {"overview": "", "key_observations": [], "limitations": []},
    }
    res = audit_interpretation_claims(abstained_interp, case_id="abs_01", rag_store=empty_rag)
    assoc = [c for c in res.claims if c.claim_type == "possible_association"][0]
    assert assoc.support_status == "evidence_unavailable"
    assert res.metrics["evidence_unavailable_rate"] > 0.0


def test_human_override_preserves_original_assessment_and_fastapi_routes(tmp_path: Path, monkeypatch):
    rag = _seed_stage8b_rag(tmp_path)
    hgb_chunk = rag.get_source_chunks("medlineplus_hemoglobin")[0]

    exp_dir = tmp_path / "s8a_exp"
    audit_dir = tmp_path / "s8b_aud"
    eid = "exp_20261129_test8b"
    (exp_dir / eid).mkdir(parents=True)
    exp_payload = {
        "experiment_id": eid,
        "experiment_name": "Stage 8B Test Exp",
        "run_mode": "smoke_subset",
        "started_at": "2026-11-29T10:00:00+00:00",
        "dataset_meta": {"dataset_version": "1.0.0"},
        "system_config": {"provider": {"provider": "groq", "model": "mock-model"}, "prompt_version_hash": "abc123", "retrieval_backend": "stage6"},
        "cases": [
            {
                "case_id": "A01_test",
                "category": "A",
                "retrieved_evidence_pool": {},
                "validated_output": {
                    "reportId": "bench_A01",
                    "overallStatus": "supported_interpretation",
                    "findings": [
                        {
                            "item_id": "a1",
                            "lab_test": "Hemoglobin",
                            "reported_value": "14.2",
                            "reported_unit": "g/dL",
                            "reference_range": "13.5 - 17.5",
                            "report_status": "normal",
                            "interpretation_status": "interpreted",
                            "summary": "Hemoglobin is 14.2 g/dL, within reference range.",
                            "possible_significance": ["Hemoglobin carries oxygen in red blood cells."],
                            "what_this_does_not_mean": ["Does not exclude all disease."],
                            "uncertainty_explanation": "Single test only.",
                            "evidence": [
                                {
                                    "source_id": "medlineplus_hemoglobin",
                                    "source_title": "Hemoglobin Test",
                                    "source_url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
                                    "chunk_id": hgb_chunk["chunkId"],
                                    "supporting_excerpt": hgb_chunk["text"][:200],
                                }
                            ],
                        }
                    ],
                    "reportSummary": {"overview": "Normal hemoglobin value reported.", "key_observations": [], "limitations": []},
                },
            }
        ],
    }
    (exp_dir / eid / "manifest.json").write_text(json.dumps({"experiment_id": eid, "started_at": exp_payload["started_at"]}), encoding="utf-8")
    (exp_dir / eid / "experiment.json").write_text(json.dumps(exp_payload), encoding="utf-8")

    audited = run_claim_audit_for_experiment(eid, experiments_dir=exp_dir, audits_dir=audit_dir, rag_store=rag)
    target_claim = audited["cases"][0]["claims"][0]
    orig_auto_status = target_claim["original_automated_status"]
    orig_auto_metrics = dict(audited["automated_metrics"])

    override_res = apply_human_claim_override(
        eid,
        "A01_test",
        target_claim["claim_id"],
        HumanClaimOverrideRequest(human_reviewed_status="unverifiable", reviewer_reason="Reviewer flagged for ambiguity check."),
        audits_dir=audit_dir,
    )
    updated_cl = override_res["claim"]
    assert updated_cl["original_automated_status"] == orig_auto_status
    assert updated_cl["human_review_status"] == "overridden"
    assert updated_cl["human_reviewed_status"] == "unverifiable"
    assert updated_cl["reviewer_reason"] == "Reviewer flagged for ambiguity check."
    assert updated_cl["review_timestamp"] is not None

    reloaded = load_claim_audit_for_experiment(eid, audits_dir=audit_dir)
    assert reloaded["automated_metrics"] == orig_auto_metrics
    assert reloaded["effective_denominators"]["human_overridden_claims"] == 1

    # FastAPI endpoints test using monkeypatch
    import app.main as main_mod
    monkeypatch.setattr(main_mod, "load_claim_audit_for_experiment", lambda e: load_claim_audit_for_experiment(e, audits_dir=audit_dir))
    monkeypatch.setattr(
        main_mod,
        "apply_human_claim_override",
        lambda e, cs, cl, p: apply_human_claim_override(e, cs, cl, p, audits_dir=audit_dir),
    )

    client = TestClient(app)
    get_res = client.get(f"/audit/claims/experiment/{eid}")
    assert get_res.status_code == 200
    assert get_res.json()["experiment_id"] == eid

    patch_res = client.patch(
        f"/audit/claims/experiment/{eid}/cases/A01_test/claims/{target_claim['claim_id']}/review",
        json={"human_reviewed_status": "supported", "reviewer_reason": "Confirmed by second reviewer."},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["claim"]["human_reviewed_status"] == "supported"
    assert patch_res.json()["claim"]["original_automated_status"] == orig_auto_status
