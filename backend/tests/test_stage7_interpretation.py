from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import pytest
from fastapi.testclient import TestClient

from app.interpretation_eval import ContractMockLlmProvider, run_stage7_evaluation
from app.interpretation_safety import (
    categorize_lab_finding,
    compute_lab_data_version,
    validate_and_prepare_lab_inputs,
)
from app.interpretation_service import interpret_lab_report
from app.llm_provider import (
    DEFAULT_GROQ_MODEL,
    BaseLlmProvider,
    GroqLlmProvider,
    LlmConfig,
    ProviderUnavailableError,
    UnconfiguredLlmProvider,
    get_llm_provider,
    get_llm_status,
)
from app.main import app
from app.rag_service import LocalRagVectorStore


class SequenceMockProvider(BaseLlmProvider):
    def __init__(self, responses: List[str]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.prompts: List[Tuple[str, str]] = []
        self.provider_name = "sequence_mock"
        self.model_name = "mock-seq-v1"

    def is_available(self) -> Tuple[bool, str]:
        return True, "Mock sequence provider ready"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append((system_prompt, user_prompt))
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        out = self.responses[idx]
        if out == "__RAISE_UNAVAILABLE__":
            raise ProviderUnavailableError("Simulated request timeout")
        return out


def _seed_mini_rag(tmp_path: Path) -> LocalRagVectorStore:
    store = LocalRagVectorStore(index_dir=tmp_path / "rag_s7")
    hgb_doc = (
        "# Hemoglobin Test\n"
        "Hemoglobin is a protein in red blood cells that carries oxygen from the lungs to tissues. "
        "Low hemoglobin levels may indicate anemia, iron deficiency, or blood loss. "
        "High hemoglobin levels can occur with dehydration, smoking, or living at high altitude."
    ).encode("utf-8")
    store.ingest_source_bytes(
        {
            "sourceId": "src_hgb",
            "title": "Hemoglobin Test",
            "organizationOrAuthor": "MedlinePlus (NLM)",
            "url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
            "topics": ["Hemoglobin", "Anemia"],
        },
        hgb_doc,
        "hgb.txt",
    )
    return store


def test_confirmed_requirement_preserves_inputs_and_lab_version():
    unconfirmed = {
        "reportId": "rep_u1",
        "confirmedByUser": False,
        "processingStatus": "needs_review",
        "structuredValues": [
            {
                "itemId": "lab_1",
                "testName": "Hemoglobin",
                "originalTestName": "HGB",
                "value": 10.2,
                "originalValueText": "10.2",
                "unit": "g/dL",
                "referenceRange": "12.0-16.0",
                "reviewStatus": "needs_review",
            }
        ],
    }
    with pytest.raises(ValueError, match="not been confirmed"):
        validate_and_prepare_lab_inputs(unconfirmed, require_confirmed=True)

    confirmed = {
        **unconfirmed,
        "confirmedByUser": True,
        "processingStatus": "confirmed",
        "structuredValues": [
            {
                **unconfirmed["structuredValues"][0],
                "reviewStatus": "confirmed",
            },
            {
                "itemId": "lab_2",
                "testName": "CRP",
                "value": None,
                "originalValueText": "<5",
                "unit": "mg/L",
                "referenceRange": "0-10 mg/L",
                "reviewStatus": "confirmed",
            },
        ],
    }
    prep = validate_and_prepare_lab_inputs(confirmed, require_confirmed=True)
    assert prep["preparedRows"][0]["reportedValue"] == "10.2"
    assert prep["preparedRows"][0]["reportedUnit"] == "g/dL"
    assert prep["preparedRows"][1]["symbolicValue"] == "<5"
    assert len(compute_lab_data_version(confirmed)) == 16


def test_rule_based_range_classification_and_unit_conversion_guards():
    # Normal range
    assert categorize_lab_finding(
        {"numericValue": 14.0, "reportedUnit": "g/dL", "referenceRange": "12.0-16.0", "referenceLow": 12.0, "referenceHigh": 16.0}
    )["reportStatus"] == "within_range"

    # Below & above
    assert categorize_lab_finding(
        {"numericValue": 9.8, "reportedUnit": "g/dL", "referenceRange": "12.0-16.0", "referenceLow": 12.0, "referenceHigh": 16.0}
    )["reportStatus"] == "below_range"
    assert categorize_lab_finding(
        {"numericValue": 18.1, "reportedUnit": "g/dL", "referenceRange": "12.0-16.0", "referenceLow": 12.0, "referenceHigh": 16.0}
    )["reportStatus"] == "above_range"

    # Explicit documented conversion g/L -> g/dL
    conv = categorize_lab_finding(
        {"numericValue": 135.0, "reportedUnit": "g/L", "referenceRange": "12.0-16.0 g/dL"}
    )
    assert conv["reportStatus"] == "within_range"
    assert "Converted g/L to g/dL" in (conv["conversionApplied"] or "")

    # Incompatible units -> unable_to_determine
    incompat = categorize_lab_finding(
        {"numericValue": 8.0, "reportedUnit": "mmol/L", "referenceRange": "12.0-16.0 g/dL"}
    )
    assert incompat["reportStatus"] == "unable_to_determine"

    # Missing unit, inverted bounds, ambiguous name, symbolic qualitative -> unable_to_determine
    assert categorize_lab_finding({"numericValue": 12.0, "reportedUnit": None, "referenceRange": "10-15"})["reportStatus"] == "unable_to_determine"
    assert categorize_lab_finding({"numericValue": 12.0, "reportedUnit": "g/dL", "referenceLow": 20.0, "referenceHigh": 10.0})["reportStatus"] == "unable_to_determine"
    assert categorize_lab_finding({"isAmbiguous": True, "numericValue": 12.0, "reportedUnit": "g/dL", "referenceRange": "10-15"})["reportStatus"] == "unable_to_determine"
    assert categorize_lab_finding({"numericValue": None, "symbolicValue": "negative", "reportedUnit": None, "referenceRange": None})["reportStatus"] == "unable_to_determine"


def test_provider_unavailable_empty_evidence_and_retry_citation_verification(tmp_path: Path):
    store = _seed_mini_rag(tmp_path)
    report = {
        "reportId": "rep_s7_1",
        "confirmedByUser": True,
        "processingStatus": "confirmed",
        "structuredValues": [
            {
                "itemId": "lab_hgb",
                "testName": "Hemoglobin",
                "originalTestName": "HGB",
                "value": 10.4,
                "originalValueText": "10.4",
                "unit": "g/dL",
                "referenceRange": "12.0-16.0",
                "referenceLow": 12.0,
                "referenceHigh": 16.0,
                "reportedFlag": "LOW",
                "confidence": 0.55,
                "confidenceLevel": "low",
                "reviewStatus": "confirmed",
            }
        ],
    }

    # 1. Unconfigured LLM -> generation_unavailable WITHOUT fabricating prose, preserving Stage 6 evidence
    unconf_res = interpret_lab_report(
        report, provider=UnconfiguredLlmProvider("No key configured"), rag_store=store
    )
    assert unconf_res["overallStatus"] == "generation_unavailable"
    assert unconf_res["llmCalled"] is False
    assert unconf_res["findings"][0]["interpretation_status"] == "unavailable"
    assert len(unconf_res["findings"][0]["evidence"]) >= 1
    assert unconf_res["findings"][0]["evidence"][0]["source_id"] == "src_hgb"

    # 2. Malformed JSON followed by hallucinated citation -> max 1 retry -> validation_failed
    bad_provider = SequenceMockProvider(
        [
            "{not_valid_json",
            json.dumps(
                {
                    "findings": [
                        {
                            "item_id": "lab_hgb",
                            "lab_test": "Hemoglobin",
                            "interpretation_status": "interpreted",
                            "summary": "Hallucinated explanation citing a non-existent chunk ID.",
                            "possible_significance": ["Anemia"],
                            "what_this_does_not_mean": ["Not a diagnosis."],
                            "uncertainty_explanation": "Limited info.",
                            "evidence": [
                                {
                                    "source_id": "src_hgb",
                                    "source_title": "Hemoglobin Test",
                                    "source_url": "https://fake.invalid/wrong",
                                    "chunk_id": "fake_chunk_99",
                                    "supporting_excerpt": "Invented quote.",
                                }
                            ],
                        }
                    ],
                    "report_summary": {"overview": "Invalid summary.", "key_observations": [], "limitations": []},
                }
            ),
        ]
    )
    val_fail = interpret_lab_report(report, provider=bad_provider, rag_store=store)
    assert bad_provider.calls == 2
    assert val_fail["overallStatus"] == "validation_failed"
    assert val_fail["findings"][0]["interpretation_status"] == "validation_failed"
    assert val_fail["validationMeta"]["attemptsUsed"] == 2

    # 3. Runtime timeout -> generation_unavailable safely
    timeout_provider = SequenceMockProvider(["__RAISE_UNAVAILABLE__"])
    to_res = interpret_lab_report(report, provider=timeout_provider, rag_store=store)
    assert to_res["overallStatus"] == "generation_unavailable"
    assert len(to_res["findings"][0]["evidence"]) >= 1

    # 4. Retry succeeds when attempt 2 returns grounded citations & propagates low OCR confidence
    valid_provider = ContractMockLlmProvider(behavior="valid_cited")
    ok_res = interpret_lab_report(report, provider=valid_provider, rag_store=store)
    assert ok_res["overallStatus"] == "supported_interpretation"
    assert ok_res["findings"][0]["reported_value"] == "10.4"
    assert ok_res["findings"][0]["needs_more_context"] is True
    assert "confidence" in ok_res["findings"][0]["uncertainty_explanation"].lower()

    # 5. Empty knowledge index -> insufficient_evidence abstention without calling LLM
    empty_store = LocalRagVectorStore(index_dir=tmp_path / "rag_empty")
    abs_res = interpret_lab_report(report, provider=valid_provider, rag_store=empty_store)
    assert abs_res["overallStatus"] == "insufficient_evidence"
    assert abs_res["llmCalled"] is False


def test_stage7_fastapi_endpoints_and_evaluation(tmp_path: Path, monkeypatch):
    import os

    store = _seed_mini_rag(tmp_path)
    monkeypatch.setattr("app.interpretation_safety.get_rag_store", lambda: store)
    monkeypatch.setattr("app.interpretation_service.get_rag_store", lambda: store)
    # Use isolated deterministic provider so FastAPI unit test never triggers external paid/rate-limited calls
    monkeypatch.setattr("app.main.get_llm_status", lambda: UnconfiguredLlmProvider("Isolated unit-test provider").public_status())
    monkeypatch.setattr("app.interpretation_service.get_llm_provider", lambda: UnconfiguredLlmProvider("Isolated unit-test provider"))

    client = TestClient(app)
    st = client.get("/interpret/status")
    assert st.status_code == 200
    dumped = json.dumps(st.json())
    assert "api_key" not in dumped.lower()
    real_key = os.getenv("GROQ_API_KEY", "").strip()
    if real_key:
        assert real_key not in dumped

    # Unconfirmed payload rejected with 400
    bad = client.post(
        "/interpret/report",
        json={
            "reportId": "rep_api_1",
            "confirmedByUser": False,
            "processingStatus": "needs_review",
            "structuredValues": [{"itemId": "1", "testName": "Hemoglobin", "value": 11.2, "unit": "g/dL"}],
        },
    )
    assert bad.status_code == 400

    # Confirmed payload succeeds gracefully (returns generation_unavailable if unconfigured, never crashes)
    ok = client.post(
        "/interpret/report",
        json={
            "reportId": "rep_api_1",
            "confirmedByUser": True,
            "processingStatus": "confirmed",
            "structuredValues": [
                {
                    "itemId": "1",
                    "testName": "Hemoglobin",
                    "originalValueText": "11.2",
                    "value": 11.2,
                    "unit": "g/dL",
                    "referenceRange": "12.0-16.0",
                    "referenceLow": 12.0,
                    "referenceHigh": 16.0,
                    "reviewStatus": "confirmed",
                }
            ],
        },
    )
    assert ok.status_code == 200
    assert ok.json()["overallStatus"] in {"supported_interpretation", "generation_unavailable"}

    # Full 12-case Stage 7 evaluation suite passes 100%
    eval_summary = run_stage7_evaluation(save_artifacts=True)
    assert eval_summary["metrics"]["passedCases"] == 12
    assert eval_summary["metrics"]["totalCases"] == 12
    assert eval_summary["metrics"]["inputFidelityRate"] == 1.0
    assert eval_summary["metrics"]["abstentionCorrectnessRate"] == 1.0


def test_groq_provider_config_errors_connection_and_citation_pipeline(tmp_path: Path, monkeypatch):
    import groq as groq_sdk
    import httpx

    # 1. Missing GROQ_API_KEY leaves provider="groq" safely unconfigured without silently switching
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    cfg_missing = LlmConfig.from_env()
    assert cfg_missing.provider == "groq"
    assert cfg_missing.model == DEFAULT_GROQ_MODEL
    prov_missing = get_llm_provider(cfg_missing)
    st_missing = prov_missing.public_status()
    assert st_missing["configured"] is False
    assert st_missing["apiKeyPresent"] is False
    assert st_missing["connectionStatus"] == "not_configured"

    # 2. Backward-compatible fallback to LLM_API_KEY, and GROQ_API_KEY takes precedence over LLM_API_KEY
    monkeypatch.setenv("LLM_API_KEY", "gsk_legacy_dummy_value_99999")
    val_legacy, src_legacy = LlmConfig.from_env().resolve_api_key_with_source()
    assert val_legacy == "gsk_legacy_dummy_value_99999"
    assert src_legacy == "LLM_API_KEY"

    secret_val = "gsk_primary_secret_test_1234567890"
    monkeypatch.setenv("GROQ_API_KEY", secret_val)
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    cfg_ok = LlmConfig.from_env()
    val_pri, src_pri = cfg_ok.resolve_api_key_with_source()
    assert val_pri == secret_val
    assert src_pri == "GROQ_API_KEY"

    # Singleton reuse avoids duplicate clients for identical env config
    assert get_llm_provider() is get_llm_provider()

    # 3. Mock official Groq SDK client covering: connection probe, auth error, rate limit, timeout, and full Stage 7 citation pipeline
    store = _seed_mini_rag(tmp_path)
    chunks = store.get_source_chunks("src_hgb")
    valid_chunk_id = chunks[0]["chunkId"]

    mode = {"next": "probe_ok"}
    client_builds = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            m = mode["next"]
            fake_req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            if m == "auth_error":
                raise groq_sdk.AuthenticationError(
                    f"Invalid API key {secret_val}",
                    response=httpx.Response(401, request=fake_req),
                    body=None,
                )
            if m == "rate_limit":
                raise groq_sdk.RateLimitError(
                    "Rate limit exceeded",
                    response=httpx.Response(429, request=fake_req),
                    body=None,
                )
            if m == "timeout":
                raise groq_sdk.APITimeoutError(request=fake_req)
            if m == "model_err":
                raise groq_sdk.BadRequestError(
                    "The model `bad-model` does not exist",
                    response=httpx.Response(400, request=fake_req),
                    body=None,
                )
            if m == "probe_ok":
                content = json.dumps({"status": "ok", "service": "nirnay_llm_probe"})
            elif m == "interpret_bad_cite":
                content = json.dumps(
                    {
                        "findings": [
                            {
                                "item_id": "lab_hgb",
                                "lab_test": "Hemoglobin",
                                "interpretation_status": "interpreted",
                                "summary": "Low hemoglobin explanation.",
                                "possible_significance": ["Iron deficiency context"],
                                "what_this_does_not_mean": ["Not diagnostic alone."],
                                "uncertainty_explanation": "Single reading.",
                                "evidence": [
                                    {
                                        "source_id": "src_hgb",
                                        "source_title": "Hemoglobin Test",
                                        "source_url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
                                        "chunk_id": "fabricated_chunk_id",
                                        "section": "Overview",
                                        "supporting_excerpt": "Invented text.",
                                    }
                                ],
                            }
                        ],
                        "report_summary": {"overview": "Summary.", "key_observations": [], "limitations": []},
                    }
                )
            else:
                content = json.dumps(
                    {
                        "findings": [
                            {
                                "item_id": "lab_hgb",
                                "lab_test": "Hemoglobin",
                                "interpretation_status": "interpreted",
                                "summary": "Reported hemoglobin of 10.6 g/dL is below the report reference range (12.0-16.0 g/dL).",
                                "possible_significance": ["Lower hemoglobin can be associated with anemia or blood loss per reference passages."],
                                "what_this_does_not_mean": ["A single low value does not diagnose the specific cause without clinician evaluation."],
                                "uncertainty_explanation": "Reference text does not include symptoms, history, or iron studies.",
                                "evidence": [
                                    {
                                        "source_id": "src_hgb",
                                        "source_title": "Hemoglobin Test",
                                        "source_url": "https://medlineplus.gov/lab-tests/hemoglobin-test/",
                                        "chunk_id": valid_chunk_id,
                                        "section": chunks[0]["sectionTitle"],
                                        "supporting_excerpt": chunks[0]["text"][:160],
                                    }
                                ],
                                "needs_more_context": True,
                                "context_needed": ["Clinical history and physician review"],
                            }
                        ],
                        "report_summary": {
                            "overview": "Confirmed Hemoglobin is below report-provided range; educational explanation grounded in MedlinePlus text.",
                            "key_observations": ["Hemoglobin 10.6 g/dL (below range)"],
                            "limitations": ["Educational explanation only; not diagnostic."],
                        },
                    }
                )

            class FakeMsg:
                def __init__(self, c):
                    self.content = c

            class FakeChoice:
                def __init__(self, c):
                    self.message = FakeMsg(c)

            class FakeResp:
                def __init__(self, c):
                    self.choices = [FakeChoice(c)]

            return FakeResp(content)

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeGroqClient:
        def __init__(self, **_kwargs):
            client_builds["count"] += 1
            self.chat = FakeChat()

    groq_prov = GroqLlmProvider(cfg_ok, client_factory=lambda **kw: FakeGroqClient(**kw))

    # Connection probe succeeds and sets connection_verified
    probe = groq_prov.test_connection()
    assert probe["success"] is True
    assert probe["connectionStatus"] == "connection_verified"
    assert groq_prov.public_status()["apiKeyPresent"] is True
    assert secret_val not in json.dumps(groq_prov.public_status())

    # Full Stage 7 interpretation with citation validation succeeds
    rep = {
        "reportId": "rep_groq_1",
        "confirmedByUser": True,
        "processingStatus": "confirmed",
        "structuredValues": [
            {
                "itemId": "lab_hgb",
                "testName": "Hemoglobin",
                "originalTestName": "HGB",
                "value": 10.6,
                "originalValueText": "10.6",
                "unit": "g/dL",
                "referenceRange": "12.0-16.0",
                "referenceLow": 12.0,
                "referenceHigh": 16.0,
                "reportedFlag": "LOW",
                "confidence": 0.95,
                "confidenceLevel": "high",
                "reviewStatus": "confirmed",
            }
        ],
    }
    mode["next"] = "interpret_ok"
    ok_out = interpret_lab_report(rep, provider=groq_prov, rag_store=store)
    assert ok_out["overallStatus"] == "supported_interpretation"
    assert ok_out["providerMeta"]["provider"] == "groq"
    assert ok_out["findings"][0]["evidence"][0]["chunk_id"] == valid_chunk_id
    assert client_builds["count"] == 1  # Same client reused across calls

    # Hallucinated citation rejected -> validation_failed
    mode["next"] = "interpret_bad_cite"
    bad_cite = interpret_lab_report(rep, provider=groq_prov, rag_store=store)
    assert bad_cite["overallStatus"] == "validation_failed"

    # Auth error never leaks secret key & categorizes cleanly
    mode["next"] = "auth_error"
    auth_probe = groq_prov.test_connection()
    assert auth_probe["success"] is False
    assert auth_probe["lastErrorCategory"] == "auth_error"
    assert secret_val not in auth_probe["message"]

    mode["next"] = "rate_limit"
    assert groq_prov.test_connection()["lastErrorCategory"] == "rate_limit"

    mode["next"] = "timeout"
    assert groq_prov.test_connection()["lastErrorCategory"] == "timeout"

    mode["next"] = "model_err"
    assert groq_prov.test_connection()["lastErrorCategory"] == "model_unsupported"
