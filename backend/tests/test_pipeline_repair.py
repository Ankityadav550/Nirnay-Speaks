from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Tuple

import pymupdf
import pytest

from app.interpretation_eval import ContractMockLlmProvider
from app.interpretation_service import interpret_lab_report
from app.llm_provider import BaseLlmProvider, UnconfiguredLlmProvider
from app.ocr_extraction import extract_and_parse_report, parse_laboratory_values
from app.rag_service import LocalRagVectorStore


def _make_separate_column_pdf_bytes(rows: List[Tuple[str, str, str, str]]) -> bytes:
    """
    Create a realistic digital PDF where each table column (Test, Result, Unit, Range)
    is inserted as its own separate text block at horizontal coordinates on the same baseline,
    which naive `get_text("text")` often splits across 4 vertical lines.
    """
    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    page.insert_text((45, y), "SYNTHETIC CLINICAL DIAGNOSTICS", fontsize=12)
    y += 22
    page.insert_text((45, y), "Patient Age: 34 Years   Date: 29-11-2026   ID: SYN-001", fontsize=9)
    y += 24
    for t_name, val, unit, rng in rows:
        page.insert_text((45, y), t_name, fontsize=10)
        page.insert_text((230, y), val, fontsize=10)
        page.insert_text((310, y), unit, fontsize=10)
        page.insert_text((400, y), rng, fontsize=10)
        y += 18
    data = doc.tobytes()
    doc.close()
    return data


def _make_multiline_stacked_pdf_bytes(cells: List[str]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    for c in cells:
        page.insert_text((50, y), c, fontsize=10)
        y += 16
    data = doc.tobytes()
    doc.close()
    return data


def _seed_repair_rag(tmp_path: Path) -> LocalRagVectorStore:
    store = LocalRagVectorStore(index_dir=tmp_path / "rag_repair")
    store.ingest_source_bytes(
        source_meta={
            "sourceId": "medlineplus_hemoglobin",
            "title": "Hemoglobin Test",
            "url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
            "topics": ["Hemoglobin", "Anemia"],
        },
        raw_bytes=(
            b"# Hemoglobin Overview\n"
            b"Hemoglobin is a protein in red blood cells that carries oxygen from the lungs to tissues. "
            b"Low hemoglobin levels may be seen with anemia or blood loss, while high hemoglobin can occur with dehydration."
        ),
        filename="hgb.txt",
    )
    store.ingest_source_bytes(
        source_meta={
            "sourceId": "medlineplus_mcv",
            "title": "Mean Corpuscular Volume (MCV) Test",
            "url": "https://medlineplus.gov/lab-tests/mcv-mean-corpuscular-volume/",
            "topics": ["Mean Corpuscular Volume", "MCV"],
        },
        raw_bytes=(
            b"# Mean Corpuscular Volume (MCV)\n"
            b"Mean Corpuscular Volume (MCV) measures the average size of red blood cells. "
            b"Low Mean Corpuscular Volume (MCV) indicates smaller red blood cells and may be evaluated alongside hemoglobin."
        ),
        filename="mcv.txt",
    )
    return store


def test_repair_separate_column_digital_pdf_and_biochemistry_panel():
    pdf = _make_separate_column_pdf_bytes([
        ("Hemoglobin", "10.4", "g/dL", "12.0 - 16.0"),
        ("Hematocrit", "42.5%", "", "36.0 - 46.0"),
        ("WBC", "7.8", "10^3/uL", "4.5 - 11.0"),
        ("FBS", "112", "mg/dL", "70 - 99"),
        ("HbA1c", "6.2%", "", "4.0 - 5.6"),
        ("Creatinine", "0.95", "mg/dL", "0.7 - 1.3"),
        ("ALP", "92", "U/L", "44 - 147"),
        ("SGPT", "31", "U/L", "7 - 56"),
        ("VLDL", "28", "mg/dL", "2 - 30"),
        ("Uric Acid", "5.4", "mg/dL", "3.5 - 7.2"),
        ("FT3", "3.1", "pg/mL", "2.3 - 4.2"),
        ("FT4", "1.2", "ng/dL", "0.8 - 1.8"),
    ])
    res = extract_and_parse_report(pdf, "application/pdf")
    assert res["extractionMethod"] == "pdf_text"
    vals = res["structuredValues"]
    names = {v["testName"]: v for v in vals}

    assert len(vals) >= 12
    assert names["Hemoglobin"]["value"] == 10.4
    assert names["Hematocrit"]["value"] == 42.5
    assert names["Hematocrit"]["unit"] == "%"
    assert names["Fasting Blood Sugar"]["value"] == 112.0
    assert names["HbA1c"]["value"] == 6.2
    assert names["Creatinine"]["value"] == 0.95
    assert names["Alkaline Phosphatase"]["value"] == 92.0
    assert names["ALT"]["value"] == 31.0
    assert names["VLDL Cholesterol"]["value"] == 28.0
    assert names["Uric Acid"]["value"] == 5.4
    assert names["FT3"]["value"] == 3.1
    assert names["FT4"]["value"] == 1.2
    # Must NOT leak patient age (34) or date numbers as a lab analyte
    assert all("age" not in k.lower() and "date" not in k.lower() for k in names)


def test_repair_stacked_cell_and_partial_extraction_preserves_valid_rows():
    pdf = _make_multiline_stacked_pdf_bytes([
        "SYNTHETIC HEMATOLOGY PANEL",
        "Hemoglobin",
        "13.9 g/dL",
        "13.5 - 17.5",
        "MCV",
        "88.0 fL 80.0 - 100.0",
        "Corrupted unparseable line $$$ ???",
        "Platelets   240   10^3/uL",   # missing reference range
    ])
    res = extract_and_parse_report(pdf, "application/pdf")
    vals = res["structuredValues"]
    by_name = {v["testName"]: v for v in vals}

    assert "Hemoglobin" in by_name
    assert by_name["Hemoglobin"]["value"] == 13.9
    assert by_name["Hemoglobin"]["referenceRange"] == "13.5 - 17.5"
    assert "Mean Corpuscular Volume" in by_name
    assert "Platelet Count" in by_name
    assert by_name["Platelet Count"]["referenceRange"] is None
    assert by_name["Platelet Count"]["reviewStatus"] == "needs_review"


class _FalseNormalThenFixedProvider(BaseLlmProvider):
    provider_name = "mock_contradict"
    model_name = "mock-repair"

    def __init__(self) -> None:
        self.calls = 0

    def is_available(self) -> Tuple[bool, str]:
        return True, "Ready"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        match = re.search(r"<VERIFIED_LAB_FINDINGS>\s*(.*?)\s*</VERIFIED_LAB_FINDINGS>", user_prompt, re.S)
        items = json.loads(match.group(1))
        if self.calls == 1:
            # Attempt 1 tries to claim everything looks normal on a low Hemoglobin report!
            findings_bad = []
            for idx, it in enumerate(items):
                ev = it["retrieved_evidence"][0]
                cite = {
                    "source_id": ev["source_id"],
                    "source_title": ev["source_title"],
                    "source_url": ev["source_url"],
                    "chunk_id": ev["chunk_id"],
                    "section": ev.get("section", ""),
                    "supporting_excerpt": ev["excerpt_text"][:200],
                }
                findings_bad.append({
                    "item_id": it["item_id"],
                    "lab_test": it["lab_test"],
                    "interpretation_status": "interpreted",
                    "summary": (
                        "Hemoglobin is within the normal reference range at 10.4 g/dL."
                        if idx == 0
                        else f"{it['lab_test']} looks completely normal."
                    ),
                    "possible_significance": ["Red blood cell measurement."],
                    "what_this_does_not_mean": ["Does not diagnose anemia alone."],
                    "uncertainty_explanation": "Clinical context needed.",
                    "evidence": [cite],
                    "needs_more_context": True,
                    "context_needed": ["Symptoms"],
                })
            return json.dumps({
                "findings": findings_bad,
                "report_summary": {
                    "overview": "All results are normal and everything looks good.",
                    "key_observations": [],
                    "limitations": [],
                },
            })

        findings_good = []
        for it in items:
            ev = it["retrieved_evidence"][0]
            cite = {
                "source_id": ev["source_id"],
                "source_title": ev["source_title"],
                "source_url": ev["source_url"],
                "chunk_id": ev["chunk_id"],
                "section": ev.get("section", ""),
                "supporting_excerpt": ev["excerpt_text"][:200],
            }
            val = it["reported_value"]
            unit = it.get("reported_unit") or ""
            rng = it.get("reference_range") or "reported range"
            findings_good.append({
                "item_id": it["item_id"],
                "lab_test": it["lab_test"],
                "interpretation_status": "interpreted",
                "summary": f"Your {it['lab_test']} is {val} {unit}, which is below the lab range of {rng}.",
                "plain_language_meaning": f"{it['lab_test']} reflects red blood cell oxygen-carrying properties.",
                "possible_significance": [f"Low {it['lab_test']} may warrant evaluation for anemia or nutritional deficiency."],
                "what_this_does_not_mean": ["A low number alone does not prove a specific diagnosis."],
                "uncertainty_explanation": "Single measurement; symptoms and history matter.",
                "evidence": [cite],
                "needs_more_context": True,
                "context_needed": ["Fatigue or dietary history"],
            })

        return json.dumps({
            "findings": findings_good,
            "report_summary": {
                "overview": "Your Hemoglobin (10.4 g/dL) and Mean Corpuscular Volume (74.0 fL) are lower than the supplied reference ranges.",
                "plain_language_summary": "Two red-cell markers (Hemoglobin and Mean Corpuscular Volume) are below range and worth discussing with your doctor.",
                "results_needing_attention": [
                    "Hemoglobin: 10.4 g/dL (below 12.0 - 16.0 g/dL)",
                    "Mean Corpuscular Volume: 74.0 fL (below 80.0 - 100.0 fL)",
                ],
                "results_within_range": [],
                "overall_pattern": "Tentative pattern: low Hemoglobin alongside low Mean Corpuscular Volume may warrant red-cell follow-up.",
                "questions_for_doctor": ["Should we check iron levels alongside these Hemoglobin and MCV results?"],
                "key_observations": ["Hemoglobin: 10.4 g/dL (low)", "Mean Corpuscular Volume: 74.0 fL (low)"],
                "limitations": ["Single test cannot diagnose the cause."],
            },
        })


def test_repair_stage7_rejects_false_normal_contradiction_retries_and_populates_layman_sections(tmp_path: Path):
    rag = _seed_repair_rag(tmp_path)
    before_sources = rag.get_status()["totalSources"]

    report_payload = {
        "reportId": "rep_repair_ground_1",
        "confirmedByUser": True,
        "processingStatus": "confirmed",
        "structuredValues": [
            {
                "itemId": "h1",
                "testName": "Hemoglobin",
                "value": 10.4,
                "unit": "g/dL",
                "referenceRange": "12.0 - 16.0 g/dL",
                "referenceLow": 12.0,
                "referenceHigh": 16.0,
                "reportedFlag": "Low",
                "reviewStatus": "confirmed",
            },
            {
                "itemId": "m1",
                "testName": "Mean Corpuscular Volume",
                "value": 74.0,
                "unit": "fL",
                "referenceRange": "80.0 - 100.0 fL",
                "referenceLow": 80.0,
                "referenceHigh": 100.0,
                "reportedFlag": "Low",
                "reviewStatus": "confirmed",
            },
        ],
    }

    provider = _FalseNormalThenFixedProvider()
    res = interpret_lab_report(report_payload, provider=provider, rag_store=rag, require_confirmed=True)
    assert provider.calls == 2
    assert res["overallStatus"] == "supported_interpretation"
    assert res["generationMode"] == "ai_evidence_grounded"
    assert res["coverageMeta"]["completeCoverage"] is True
    assert res["coverageMeta"]["abnormalCount"] == 2
    assert res["coverageMeta"]["abnormalMentionedInSummary"] is True
    assert res["reportSummary"]["questions_for_doctor"]
    assert res["reportSummary"]["results_needing_attention"]
    assert res["findings"][0]["plain_language_meaning"]

    # Rules-based deterministic fallback when LLM is offline still produces report-specific sections cleanly
    fallback_res = interpret_lab_report(
        report_payload,
        provider=UnconfiguredLlmProvider("Offline"),
        rag_store=rag,
        require_confirmed=True,
    )
    assert fallback_res["generationMode"] == "rules_based_fallback"
    assert fallback_res["overallStatus"] == "generation_unavailable"
    assert "Rules-Based Report Summary" in fallback_res["reportSummary"]["overview"]
    assert len(fallback_res["reportSummary"]["results_needing_attention"]) == 2
    assert "Tentative pattern" in fallback_res["reportSummary"]["overall_pattern"]
    assert len(fallback_res["reportSummary"]["questions_for_doctor"]) >= 1

    # Patient values never leaked into FAISS store
    assert rag.get_status()["totalSources"] == before_sources
