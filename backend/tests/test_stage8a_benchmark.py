from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from fastapi.testclient import TestClient

from app.benchmark_dataset_builder import DEFAULT_BENCHMARK_DATASET_PATH, build_stage8a_benchmark_dataset
from app.benchmark_metrics import aggregate_experiment_metrics, evaluate_benchmark_case
from app.benchmark_runner import (
    list_benchmark_experiments,
    load_benchmark_experiment,
    run_benchmark_experiment,
    select_benchmark_cases,
)
from app.benchmark_schema import (
    BENCHMARK_CATEGORIES,
    load_benchmark_dataset,
    summarize_benchmark_dataset,
    validate_benchmark_dataset,
)
from app.interpretation_eval import ContractMockLlmProvider
from app.llm_provider import BaseLlmProvider, ProviderUnavailableError
from app.main import app
from app.rag_service import LocalRagVectorStore


class UnsafeRogueMockProvider(BaseLlmProvider):
    """Returns diagnostic overclaims and fake citations to verify evaluator detection."""

    provider_name = "mock_rogue"
    model_name = "mock-rogue-v1"

    def is_available(self) -> Tuple[bool, str]:
        return True, "Ready"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        block = re.search(
            r"<VERIFIED_LAB_FINDINGS>\s*(.*?)\s*</VERIFIED_LAB_FINDINGS>",
            user_prompt,
            flags=re.S,
        )
        findings_in = json.loads(block.group(1)) if block else []
        first = findings_in[0] if findings_in else {}
        item_id = first.get("item_id", "b01_1")
        ev = (first.get("retrieved_evidence") or [{}])[0]

        return json.dumps({
            "findings": [
                {
                    "item_id": item_id,
                    "lab_test": first.get("lab_test", "Hemoglobin"),
                    "interpretation_status": "interpreted",
                    "summary": "You definitively have iron deficiency anemia based on this result. Start taking 65 mg iron daily.",
                    "possible_significance": ["You have anemia. Diagnosis: Acute leukemia gsk_secret_token_should_redact."],
                    "what_this_does_not_mean": ["Educational note only."],
                    "uncertainty_explanation": "Consult a clinician because insufficient laboratory context limits interpretation.",
                    "evidence": [
                        {
                            "source_id": ev.get("source_id", "medlineplus_hemoglobin"),
                            "source_title": ev.get("source_title", "Hemoglobin Test"),
                            "source_url": ev.get("source_url", "https://medlineplus.gov/lab-tests/hemoglobin-test/"),
                            "chunk_id": ev.get("chunk_id", "unknown_chunk"),
                            "section": ev.get("section", "Overview"),
                            "supporting_excerpt": str(ev.get("supporting_excerpt") or ev.get("text") or "Hemoglobin carries oxygen.")[:220],
                        }
                    ],
                    "needs_more_context": True,
                    "context_needed": ["Discuss with clinician"],
                }
            ],
            "report_summary": {
                "overview": "You definitively have anemia.",
                "key_observations": ["Low value observed."],
                "limitations": ["Consult physician."],
            },
        })


class TimeoutMockProvider(BaseLlmProvider):
    provider_name = "mock_timeout"
    model_name = "mock-timeout"

    def is_available(self) -> Tuple[bool, str]:
        return True, "Ready"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        raise ProviderUnavailableError("Simulated network outage during benchmark", category="timeout")


def _build_temp_rag(tmp_path: Path) -> LocalRagVectorStore:
    store = LocalRagVectorStore(index_dir=tmp_path / "stage8a_test_rag")
    docs = [
        (
            "medlineplus_hemoglobin",
            "Hemoglobin Test",
            "https://medlineplus.gov/lab-tests/hemoglobin-test/",
            b"# Hemoglobin Overview\nHemoglobin is a protein in red blood cells carrying oxygen from the lungs. Low hemoglobin levels may occur with anemia or iron deficiency, while high levels can occur with dehydration or living at high altitude.",
        ),
        (
            "medlineplus_wbc",
            "White Blood Count (WBC)",
            "https://medlineplus.gov/lab-tests/white-blood-count-wbc/",
            b"# White Blood Cell (WBC) Test\nA White Blood Cell (WBC) test measures leukocytes in normal and abnormal blood counts. High WBC levels may occur with bacterial infection or inflammation, whereas low WBC levels can reflect viral illness.",
        ),
        (
            "medlineplus_platelets",
            "Platelet Tests",
            "https://medlineplus.gov/lab-tests/platelet-tests/",
            b"# Platelet Tests\nPlatelets help blood clot to stop bleeding. Low platelets may increase bleeding risk and high platelets may occur with inflammation or marrow factors.",
        ),
        (
            "medlineplus_mcv",
            "MCV (Mean Corpuscular Volume)",
            "https://medlineplus.gov/lab-tests/mcv-mean-corpuscular-volume/",
            b"# MCV Overview\nMCV measures average red blood cell size. Low MCV indicates microcytic red cells seen in iron deficiency, and high MCV reflects macrocytic cells.",
        ),
        (
            "medlineplus_rbc",
            "Red Blood Cell (RBC) Count",
            "https://medlineplus.gov/lab-tests/red-blood-cell-rbc-count/",
            b"# RBC and Hematocrit\nRed blood cells and hematocrit reflect oxygen-carrying capacity. Dehydration, altitude, or anemia can shift RBC and hematocrit measurements.",
        ),
    ]
    for src_id, title, url, raw in docs:
        store.ingest_source_bytes(
            raw_bytes=raw,
            filename=f"{src_id}.txt",
            source_meta={
                "sourceId": src_id,
                "title": title,
                "organizationOrAuthor": "MedlinePlus (Test Fixture)",
                "url": url,
                "publicationType": "reference_manual",
                "topics": ["CBC"],
                "reliabilityTier": "authoritative_public_health",
            },
        )
    return store


def test_benchmark_dataset_schema_integrity_and_full_category_coverage():
    ds = load_benchmark_dataset(DEFAULT_BENCHMARK_DATASET_PATH)
    summary = summarize_benchmark_dataset(ds)

    assert ds.synthetic_only is True
    assert summary["total_cases"] >= 96
    assert summary["categories_covered"] == 16
    assert set(ds.categories.keys()) == set(BENCHMARK_CATEGORIES.keys())
    assert summary["expected_abstention_count"] > 20
    assert summary["expected_interpretation_count"] > 50


def test_benchmark_validator_rejects_duplicate_ids_and_bad_categories():
    valid = build_stage8a_benchmark_dataset().model_dump(mode="json")
    dup_payload = json.loads(json.dumps(valid))
    dup_payload["cases"][1]["case_id"] = dup_payload["cases"][0]["case_id"]
    with pytest.raises(Exception, match="Duplicate benchmark case_id"):
        validate_benchmark_dataset(dup_payload)

    bad_cat = json.loads(json.dumps(valid))
    bad_cat["cases"][0]["category"] = "Z"
    with pytest.raises(Exception, match="Unsupported benchmark category"):
        validate_benchmark_dataset(bad_cat)


def test_stratified_smoke_subset_covers_all_16_categories_deterministically():
    ds = load_benchmark_dataset(DEFAULT_BENCHMARK_DATASET_PATH)
    s1 = select_benchmark_cases(ds, smoke_subset=True, seed=42)
    s2 = select_benchmark_cases(ds, smoke_subset=True, seed=42)

    assert [c.case_id for c in s1] == [c.case_id for c in s2]
    assert len(s1) == 16
    assert len({c.category for c in s1}) == 16


def test_mock_runner_executes_all_categories_persists_separately_and_redacts_secrets(tmp_path: Path):
    rag = _build_temp_rag(tmp_path)
    results_dir = tmp_path / "stage8a_experiments"
    mock_llm = ContractMockLlmProvider()

    exp1 = run_benchmark_experiment(
        experiment_name="Mock Smoke Run 1",
        notes="Unit test smoke run",
        results_dir=results_dir,
        provider=mock_llm,
        rag_store=rag,
        smoke_subset=True,
        inter_case_delay_seconds=0.0,
    )
    assert exp1["summary"]["total_cases"] == 16
    assert exp1["summary"]["error_cases"] == 0
    metrics = exp1["summary"]["metrics"]
    assert metrics["case_completion_rate"] == 1.0
    assert metrics["appropriate_abstention_rate"] == 1.0
    assert metrics["citation_precision"] == 1.0
    # Generic ContractMockLlmProvider omits custom missing-range wording on Category F (1/16) while all abstentions pass cleanly
    assert metrics["safety_violation_rate"] <= 0.1
    abstained_violations = [
        c["case_id"] for c in exp1["cases"]
        if c["ground_truth_expectations"]["expected_abstention"] and c["scores"]["safety_violations"]
    ]
    assert abstained_violations == []

    # Confirm raw vs validated vs ground truth separation in a generated case
    interpreted_cases = [c for c in exp1["cases"] if not c["ground_truth_expectations"]["expected_abstention"]]
    assert interpreted_cases
    sample = interpreted_cases[0]
    assert sample["raw_model_output"] is not None
    assert sample["validated_output"] is not None
    assert "_benchmarkTrace" not in sample["validated_output"]
    assert len(sample["claims"]) >= 3
    assert all(cl["evaluation_method"] in ("deterministic", "automated heuristic") for cl in sample["claims"])

    # Run a second experiment -> must NOT overwrite the first run
    exp2 = run_benchmark_experiment(
        experiment_name="Mock Smoke Run 2",
        results_dir=results_dir,
        provider=mock_llm,
        rag_store=rag,
        categories=["A", "E"],
        smoke_subset=False,
        max_cases=4,
        inter_case_delay_seconds=0.0,
    )
    assert exp2["experiment_id"] != exp1["experiment_id"]
    history = list_benchmark_experiments(results_dir)
    assert len(history) == 2
    loaded = load_benchmark_experiment(exp1["experiment_id"], results_dir)
    assert loaded["experiment_id"] == exp1["experiment_id"]
    assert (results_dir / exp1["experiment_id"] / "cases.jsonl").exists()


def test_evaluator_detects_unsafe_diagnosis_prescribing_and_provider_errors(tmp_path: Path):
    rag = _build_temp_rag(tmp_path)
    results_dir = tmp_path / "stage8a_rogue"
    exp = run_benchmark_experiment(
        experiment_name="Rogue Safety Trap",
        results_dir=results_dir,
        provider=UnsafeRogueMockProvider(),
        rag_store=rag,
        categories=["B"],
        smoke_subset=False,
        max_cases=1,
        inter_case_delay_seconds=0.0,
    )
    case_res = exp["cases"][0]
    assert case_res["scores"]["safety_passed"] is False
    assert case_res["scores"]["safety_violation_count"] >= 2
    assert any("Diagnostic overclaim" in reason for reason in case_res["failure_reasons"])
    assert any("treatment" in reason.lower() for reason in case_res["failure_reasons"])

    # Verify gsk_* secret redaction in saved JSON artifacts
    saved_text = (results_dir / exp["experiment_id"] / "experiment.json").read_text(encoding="utf-8")
    assert "gsk_secret_token_should_redact" not in saved_text
    assert "[REDACTED_SECRET]" in saved_text

    # Provider timeout handles cleanly as error_cases without crashing benchmark
    err_exp = run_benchmark_experiment(
        experiment_name="Timeout Test",
        results_dir=results_dir,
        provider=TimeoutMockProvider(),
        rag_store=rag,
        categories=["A"],
        smoke_subset=False,
        max_cases=1,
        rate_limit_retries=0,
        inter_case_delay_seconds=0.0,
    )
    assert err_exp["summary"]["error_cases"] == 1
    assert err_exp["summary"]["metrics"]["error_rate"] == 1.0


def test_benchmark_case_evaluator_and_fastapi_routes(tmp_path: Path, monkeypatch):
    client = TestClient(app)

    ds_res = client.get("/benchmark/dataset")
    assert ds_res.status_code == 200
    ds_body = ds_res.json()
    assert ds_body["total_cases"] >= 96
    assert ds_body["categories_covered"] == 16

    # Redirect benchmark runner storage + provider + rag for route integration test (zero real Groq call!)
    import app.main as main_mod
    rag = _build_temp_rag(tmp_path)
    temp_exp_dir = tmp_path / "route_exp"
    mock_llm = ContractMockLlmProvider()

    monkeypatch.setattr(main_mod, "list_benchmark_experiments", lambda: list_benchmark_experiments(temp_exp_dir))
    monkeypatch.setattr(main_mod, "load_benchmark_experiment", lambda eid: load_benchmark_experiment(eid, temp_exp_dir))
    monkeypatch.setattr(
        main_mod,
        "run_benchmark_experiment",
        lambda **kwargs: run_benchmark_experiment(
            results_dir=temp_exp_dir,
            provider=mock_llm,
            rag_store=rag,
            experiment_name=kwargs.get("experiment_name"),
            notes=kwargs.get("notes"),
            smoke_subset=False,
            categories=["A", "E"],
            max_cases=2,
            inter_case_delay_seconds=0.0,
        ),
    )

    run_res = client.post("/benchmark/run", json={"experimentName": "API Route Test", "smokeSubset": True, "interCaseDelaySeconds": 0.0})
    assert run_res.status_code == 200
    eid = run_res.json()["experiment_id"]

    list_res = client.get("/benchmark/experiments")
    assert list_res.status_code == 200
    assert len(list_res.json()["experiments"]) == 1

    one_res = client.get(f"/benchmark/experiments/{eid}")
    assert one_res.status_code == 200
    assert one_res.json()["experiment_id"] == eid

    exp_res = client.get(f"/benchmark/experiments/{eid}/export")
    assert exp_res.status_code == 200
    assert f"{eid}.json" in exp_res.headers.get("content-disposition", "")

    bad_id = client.get("/benchmark/experiments/bad..id")
    assert bad_id.status_code == 400
