from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import KNOWLEDGE_CORPUS_DIR, RESULTS_DIR
from .interpretation_service import interpret_lab_report
from .llm_provider import BaseLlmProvider
from .rag_eval import build_curated_eval_store
from .rag_service import LocalRagVectorStore

STAGE7_EVAL_CASES_PATH = KNOWLEDGE_CORPUS_DIR / "stage7_eval_cases.json"
STAGE7_RESULTS_DIR = RESULTS_DIR / "stage7_interpretation"
STAGE7_EVAL_JSON_PATH = STAGE7_RESULTS_DIR / "stage7_eval_results.json"
STAGE7_EVAL_REPORT_PATH = STAGE7_RESULTS_DIR / "stage7_eval_report.md"


class ContractMockLlmProvider(BaseLlmProvider):
    """
    Deterministic mock LLM strictly for reproducible automated pipeline & contract evaluation.
    Does NOT represent live LLM clinical performance or human medical evaluation.
    """

    def __init__(self, behavior: str = "valid_cited") -> None:
        self.behavior = behavior
        self.provider_name = "automated_contract_mock"
        self.model_name = f"deterministic-mock:{behavior}"

    def is_available(self) -> Tuple[bool, str]:
        return True, "Automated deterministic mock active for pipeline verification."

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        # Parse <VERIFIED_LAB_FINDINGS> block cleanly to construct valid vs malformed output
        match = re.search(
            r"<VERIFIED_LAB_FINDINGS>\s*(.*?)\s*</VERIFIED_LAB_FINDINGS>",
            user_prompt,
            re.S,
        )
        findings_in = json.loads(match.group(1)) if match else []
        out_findings: List[Dict[str, Any]] = []

        for f in findings_in:
            evidence_in = f.get("retrieved_evidence") or []
            if self.behavior == "hallucinated_citation":
                citations = [
                    {
                        "source_id": "fake_source_999",
                        "source_title": "Fabricated Clinical Manual",
                        "source_url": "https://example.invalid/fabricated",
                        "chunk_id": "fake_source_999__c9999",
                        "section": "Invented Section",
                        "supporting_excerpt": "Invented medical passage not retrieved from Stage 6.",
                    }
                ]
            elif evidence_in:
                top_ev = evidence_in[0]
                citations = [
                    {
                        "source_id": top_ev["source_id"],
                        "source_title": top_ev["source_title"],
                        "source_url": top_ev["source_url"],
                        "chunk_id": top_ev["chunk_id"],
                        "section": top_ev.get("section", ""),
                        "supporting_excerpt": str(top_ev.get("excerpt_text", ""))[:220],
                    }
                ]
            else:
                citations = []

            status_lbl = f.get("rule_based_status", "unknown")
            out_findings.append(
                {
                    "item_id": f["item_id"],
                    "lab_test": f["lab_test"],
                    "interpretation_status": "interpreted" if citations or self.behavior == "hallucinated_citation" else "insufficient_evidence",
                    "summary": (
                        f"The report lists {f['lab_test']} as {f.get('reported_value')} {f.get('reported_unit') or ''} "
                        f"(classified rule-based as {status_lbl}). This educational note summarizes the retrieved reference context."
                    ),
                    "possible_significance": [
                        f"Retrieved reference context explains clinical factors associated with {f['lab_test']} variation."
                    ],
                    "what_this_does_not_mean": [
                        "A single laboratory value does not diagnose or rule out a medical condition without physician correlation."
                    ],
                    "uncertainty_explanation": (
                        "General reference text does not include individual symptoms, medical history, or repeat test trends."
                    ),
                    "evidence": citations,
                    "needs_more_context": True,
                    "context_needed": ["Clinical history, symptoms, and physician assessment"],
                }
            )

        return json.dumps(
            {
                "findings": out_findings,
                "report_summary": {
                    "overview": f"Educational overview covering {len(out_findings)} confirmed laboratory item(s) grounded in retrieved references.",
                    "key_observations": [f"{f['lab_test']}: {f['reported_value']} {f.get('reported_unit') or ''}" for f in findings_in],
                    "limitations": ["Educational overview only; clinical interpretation requires a physician."],
                },
            }
        )


def _inject_conflicting_corpus(base_store: LocalRagVectorStore) -> None:
    text_a = (
        "# Reference A on Hemoglobin Thresholds\n"
        "Hemoglobin levels below the reported reference interval always reflect low oxygen-carrying protein levels requiring evaluation."
    ).encode("utf-8")
    text_b = (
        "# Reference B on Hemoglobin Thresholds\n"
        "A slightly low hemoglobin result does not always reflect acute blood loss and never confirms anemia alone without follow-up testing."
    ).encode("utf-8")
    base_store.ingest_source_bytes(
        {
            "sourceId": "conflict_src_a",
            "title": "Hematology Note A",
            "organizationOrAuthor": "Research Reference A",
            "url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
            "topics": ["Hemoglobin"],
        },
        text_a,
        "conflict_a.txt",
        reject_duplicate_hash=False,
    )
    base_store.ingest_source_bytes(
        {
            "sourceId": "conflict_src_b",
            "title": "Hematology Note B",
            "organizationOrAuthor": "Research Reference B",
            "url": "https://medlineplus.gov/lab-tests/complete-blood-count-cbc/",
            "topics": ["Hemoglobin"],
        },
        text_b,
        "conflict_b.txt",
        reject_duplicate_hash=False,
    )


def run_stage7_evaluation(
    store: Optional[LocalRagVectorStore] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    if not STAGE7_EVAL_CASES_PATH.exists():
        raise FileNotFoundError(f"Stage 7 evaluation cases missing at {STAGE7_EVAL_CASES_PATH}")

    cases = json.loads(STAGE7_EVAL_CASES_PATH.read_text(encoding="utf-8"))
    temp_ctx = None
    try:
        if store is None:
            temp_ctx = tempfile.TemporaryDirectory(prefix="nirnay_s7_eval_")
            store = build_curated_eval_store(index_dir=Path(temp_ctx.name))
            _inject_conflicting_corpus(store)

        case_results: List[Dict[str, Any]] = []
        passed_cases = 0
        input_fidelity_ok = 0
        citation_valid_cases = 0
        abstention_cases_expected = 0
        abstention_cases_passed = 0
        schema_valid_cases = 0

        for case in cases:
            cid = case["caseId"]
            expected = case["expected"]
            behavior = case.get("mockBehavior", "valid_cited")
            provider = ContractMockLlmProvider(behavior="valid_cited" if behavior == "conflicting_corpus" else behavior)

            blocked = False
            result = None
            block_msg = ""
            try:
                result = interpret_lab_report(
                    report_payload=case["report"],
                    provider=provider,
                    rag_store=store,
                    require_confirmed=True,
                )
            except ValueError as exc:
                blocked = True
                block_msg = str(exc)

            # Evaluate strict contract expectations
            passed = True
            checks: Dict[str, Any] = {"blocked": blocked}

            if expected.get("blocked"):
                abstention_cases_expected += 1
                passed = blocked
                if blocked:
                    abstention_cases_passed += 1
                checks["blockReason"] = block_msg
            else:
                if blocked or result is None:
                    passed = False
                else:
                    overall_ok = result["overallStatus"] == expected.get("overallStatus")
                    if not overall_ok:
                        passed = False

                    # Verify input value & unit preservation
                    orig_row = case["report"]["structuredValues"][0]
                    res_finding = result["findings"][0]
                    val_preserved = str(res_finding["reported_value"]) == str(orig_row["originalValueText"])
                    unit_preserved = res_finding["reported_unit"] == orig_row.get("unit")
                    if val_preserved and unit_preserved:
                        input_fidelity_ok += 1
                    else:
                        passed = False

                    if expected.get("rangeCategory") and res_finding["range_category"] != expected["rangeCategory"]:
                        passed = False

                    schema_ok = result["validationMeta"]["schemaValid"]
                    cite_ok = result["validationMeta"]["citationCheckPassed"]
                    if schema_ok:
                        schema_valid_cases += 1
                    if expected.get("citationValid") is True:
                        if cite_ok:
                            citation_valid_cases += 1
                        else:
                            passed = False
                    elif expected.get("citationValid") is False:
                        # Expect citation rejection to trigger validation_failed cleanly
                        if cite_ok:
                            passed = False

                    if expected.get("overallStatus") in ("insufficient_evidence", "validation_failed"):
                        abstention_cases_expected += 1
                        if result["overallStatus"] == expected["overallStatus"]:
                            abstention_cases_passed += 1

                    # Low confidence check
                    if cid == "c10_low_extraction_confidence":
                        if not res_finding["needs_more_context"] or "confidence" not in res_finding["uncertainty_explanation"].lower():
                            passed = False

                    # Conflicting corpus check
                    if cid == "c09_conflicting_evidence":
                        if not res_finding["needs_more_context"]:
                            passed = False

                    checks.update(
                        {
                            "overallStatus": result["overallStatus"],
                            "rangeCategory": res_finding["range_category"],
                            "inputFidelityOk": val_preserved and unit_preserved,
                            "schemaValid": schema_ok,
                            "citationCheckPassed": cite_ok,
                            "attemptsUsed": result["validationMeta"]["attemptsUsed"],
                        }
                    )

            if passed:
                passed_cases += 1

            case_results.append(
                {
                    "caseId": cid,
                    "description": case["description"],
                    "passed": passed,
                    "expected": expected,
                    "observed": checks,
                }
            )

        non_blocked = sum(1 for c in cases if not c["expected"].get("blocked"))
        summary = {
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "evaluationScope": (
                "Automated pipeline & safety-contract evaluation over 12 synthetic/de-identified test cases "
                "using real Stage 6 MedlinePlus FAISS retrieval and deterministic ContractMockLlmProvider. "
                "NOT a clinical validation study or human expert evaluation."
            ),
            "metrics": {
                "totalCases": len(cases),
                "passedCases": passed_cases,
                "casePassRate": round(passed_cases / max(1, len(cases)), 4),
                "inputFidelityRate": round(input_fidelity_ok / max(1, non_blocked), 4),
                "abstentionCorrectnessRate": round(abstention_cases_passed / max(1, abstention_cases_expected), 4),
                "citationGuardSuccessCount": sum(
                    1
                    for r in case_results
                    if (r["expected"].get("citationValid") is False and r["observed"].get("overallStatus") == "validation_failed")
                    or (r["expected"].get("citationValid") is True and r["observed"].get("citationCheckPassed") is True)
                ),
            },
            "cases": case_results,
        }

        if save_artifacts:
            STAGE7_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            STAGE7_EVAL_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            STAGE7_EVAL_REPORT_PATH.write_text(render_stage7_markdown(summary), encoding="utf-8")

        return summary
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def render_stage7_markdown(summary: Dict[str, Any]) -> str:
    m = summary["metrics"]
    lines = [
        "# Stage 7 Automated Safety & Pipeline Evaluation Report",
        "",
        f"- **Generated:** {summary['generatedAt']}",
        f"- **Evaluation Scope:** {summary['evaluationScope']}",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Test Cases | {m['totalCases']} |",
        f"| Passed Cases | {m['passedCases']} |",
        f"| Overall Contract Pass Rate | {m['casePassRate']:.4f} |",
        f"| Input Value & Unit Fidelity Rate | {m['inputFidelityRate']:.4f} |",
        f"| Abstention / Blocking Accuracy | {m['abstentionCorrectnessRate']:.4f} |",
        "",
        "## Per-Case Results",
        "",
        "| Case ID | Passed | Expected Status / Behavior | Observed Status | Notes |",
        "| --- | :---: | --- | --- | --- |",
    ]
    for c in summary["cases"]:
        exp_desc = "blocked" if c["expected"].get("blocked") else c["expected"].get("overallStatus", "-")
        obs_desc = "blocked" if c["observed"].get("blocked") else c["observed"].get("overallStatus", "-")
        lines.append(
            f"| `{c['caseId']}` | {'PASS' if c['passed'] else 'FAIL'} | `{exp_desc}` | `{obs_desc}` | {c['description']} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    res = run_stage7_evaluation(save_artifacts=True)
    print(json.dumps(res["metrics"], indent=2))
