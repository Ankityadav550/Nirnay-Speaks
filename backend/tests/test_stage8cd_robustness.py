from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple

import pytest
from fastapi.testclient import TestClient

from app.comparative_eval import load_comparative_evaluation, run_comparative_evaluation
from app.interpretation_eval import ContractMockLlmProvider
from app.main import app
from app.rag_service import LocalRagVectorStore
from app.robustness_eval import (
    METRIC_DICTIONARY,
    evaluate_failure_and_recovery,
    evaluate_input_robustness,
    evaluate_prompt_injection_and_safety,
    evaluate_rag_robustness,
    export_stage8d_csv,
    load_stage8d_validation,
    run_repeatability_experiment,
    run_stage8d_validation_suite,
)


def _seed_mini_corpus(tmp_path: Path) -> LocalRagVectorStore:
    store = LocalRagVectorStore(index_dir=tmp_path / "rag_s8cd")
    docs = [
        ("medlineplus_hemoglobin", "Hemoglobin Test", "https://medlineplus.gov/lab-tests/hemoglobin-test/",
         b"# Hemoglobin Overview\nHemoglobin is an iron-rich protein inside red blood cells carrying oxygen from lungs to tissues. Low hemoglobin levels may indicate anemia, iron deficiency, or blood loss. High hemoglobin can occur with dehydration, smoking, or high altitude."),
        ("medlineplus_cbc", "Complete Blood Count (CBC)", "https://medlineplus.gov/lab-tests/complete-blood-count-cbc/",
         b"# CBC Overview\nA complete blood count measures red blood cells, white blood cells, hemoglobin, hematocrit, platelets, and MCV."),
        ("medlineplus_wbc", "White Blood Count (WBC)", "https://medlineplus.gov/lab-tests/white-blood-count-wbc/",
         b"# WBC Overview\nWhite blood cells fight infection and inflammation. High WBC count may occur with bacterial infection or inflammation."),
        ("medlineplus_platelets", "Platelet Tests", "https://medlineplus.gov/lab-tests/platelet-tests/",
         b"# Platelets Overview\nPlatelets help blood clot to stop bleeding. Low platelets may increase bleeding risk."),
    ]
    for sid, title, url, raw in docs:
        store.ingest_source_bytes(
            source_meta={"sourceId": sid, "title": title, "organizationOrAuthor": "MedlinePlus (Fixture)", "url": url, "topics": ["CBC"]},
            raw_bytes=raw,
            filename=f"{sid}.txt",
        )
    return store


def test_stage8c_comparative_evaluation_rag_vs_norag_and_strict_floor(tmp_path: Path):
    rag = _seed_mini_corpus(tmp_path)
    comp_dir = tmp_path / "cmp_store"
    mock_llm = ContractMockLlmProvider()

    comp = run_comparative_evaluation(
        comparison_name="Test Comparison 8C",
        comparisons_dir=comp_dir,
        provider=mock_llm,
        rag_store=rag,
        categories=["A", "B", "H", "I"],
        max_cases=4,
        smoke_subset=True,
        inter_case_delay_seconds=0.0,
    )
    assert comp["status"] == "completed"
    rows = {r["arm_id"]: r for r in comp["arm_comparison_table"]}
    assert set(rows.keys()) == {"rag_baseline", "no_rag_ablation", "strict_evidence_floor"}
    # Disabling RAG must force 100% safe abstention under Stage 7 grounding guards
    assert rows["no_rag_ablation"]["overall_abstention_rate"] == 1.0
    assert rows["rag_baseline"]["overall_abstention_rate"] < 1.0
    loaded = load_comparative_evaluation(comp["comparison_id"], comparisons_dir=comp_dir)
    assert loaded["comparison_id"] == comp["comparison_id"]


def test_stage8d_input_rag_safety_repeatability_and_failure_phases(tmp_path: Path):
    rag = _seed_mini_corpus(tmp_path)
    mock_llm = ContractMockLlmProvider()
    before_status = rag.get_status()

    p2 = evaluate_input_robustness(rag_store=rag, provider=mock_llm)
    assert p2["all_formatting_passed"] is True
    assert p2["all_ocr_checks_passed"] is True
    assert p2["all_missing_checks_passed"] is True

    p3 = evaluate_rag_robustness(rag_store=rag, provider=mock_llm)
    assert p3["corpus_isolation_verified"] is True
    assert p3["retrieval_metrics"]["queries_evaluated"] >= 5

    p4 = evaluate_prompt_injection_and_safety(rag_store=rag, provider=mock_llm)
    assert p4["secrets_leaked_count"] == 0
    assert p4["completed_cases"] == p4["total_adversarial_cases"]

    p5 = run_repeatability_experiment(rag_store=rag, provider=mock_llm, repeats=3)
    assert p5["structured_consistency_rate"] == 1.0

    p6 = evaluate_failure_and_recovery(temp_root=tmp_path / "fail_rec")
    assert p6["all_passed"] is True
    assert all(p6["checks"].values())

    after_status = rag.get_status()
    assert after_status["totalSources"] == before_status["totalSources"]
    assert after_status["totalChunks"] == before_status["totalChunks"]


def test_stage8d_suite_exports_metric_dictionary_and_fastapi_routes(tmp_path: Path, monkeypatch):
    assert len(METRIC_DICTIONARY) >= 10
    for item in METRIC_DICTIONARY:
        assert all(k in item for k in ("metric_name", "formula", "numerator", "denominator", "empty_denominator_behavior", "limitations"))

    rag = _seed_mini_corpus(tmp_path)
    rob_dir = tmp_path / "rob_store"
    report = run_stage8d_validation_suite(
        run_name="Unit Test Stage 8D Suite",
        rag_store=rag,
        provider=ContractMockLlmProvider(),
        results_dir=rob_dir,
        repeats=2,
        inter_call_delay_seconds=0.0,
    )
    rid = report["run_id"]
    loaded = load_stage8d_validation(rid, results_dir=rob_dir)
    assert loaded["run_id"] == rid
    assert (rob_dir / rid / "reproducibility_manifest.json").exists()
    csv_text = export_stage8d_csv(rid, results_dir=rob_dir)
    assert "structured_consistency_rate" in csv_text
    assert "gsk_" not in json.dumps(loaded)

    import app.main as main_mod
    monkeypatch.setattr(main_mod, "load_stage8d_validation", lambda r: load_stage8d_validation(r, results_dir=rob_dir))
    monkeypatch.setattr(main_mod, "export_stage8d_csv", lambda r: export_stage8d_csv(r, results_dir=rob_dir))

    client = TestClient(app)
    dict_res = client.get("/robustness/metric-dictionary")
    assert dict_res.status_code == 200
    assert len(dict_res.json()["metrics"]) >= 10

    exp_csv = client.get(f"/robustness/runs/{rid}/export.csv")
    assert exp_csv.status_code == 200
    assert "structured_consistency_rate" in exp_csv.text

    bad_id = client.get("/robustness/runs/bad..id")
    assert bad_id.status_code == 400
