import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.llm_provider import ProviderUnavailableError
from app.interpretation_service import answer_general_question


class MockProvider:
    def __init__(self, response):
        self.response = response
        self.prompt = ""

    def is_available(self):
        return True, "available"

    def generate_json(self, _system_prompt, user_prompt):
        self.prompt = user_prompt
        return json.dumps(self.response)


class MockRagStore:
    def retrieve(self, **_kwargs):
        return {
            "results": [{
                "chunkId": "chunk-cbc-1",
                "text": "A complete blood count measures several types of cells in blood.",
                "source": {
                    "sourceId": "medline-cbc",
                    "title": "Complete Blood Count",
                    "url": "https://example.test/cbc",
                },
                "metadata": {"sectionTitle": "Overview"},
            }]
        }


def test_general_chat_uses_ai_and_returns_only_retrieved_citations():
    provider = MockProvider({
        "answer": "A CBC measures several types of cells in your blood.",
        "sources": [{"chunk_id": "chunk-cbc-1"}, {"chunk_id": "invented-id"}],
    })
    with patch("app.interpretation_service.get_rag_store", return_value=MockRagStore()), patch(
        "app.interpretation_service.get_llm_provider", return_value=provider
    ):
        result = answer_general_question({
            "question": "What is a CBC?",
            "conversationContext": [{"role": "user", "content": "I am curious"}],
        })

    assert result["answer"].startswith("A CBC")
    assert [source["chunk_id"] for source in result["sources"]] == ["chunk-cbc-1"]
    assert "CONFIRMED_REPORT_VALUES" not in provider.prompt
    assert "I am curious" in provider.prompt
    assert result["sources"][0]["source_url"] == "https://example.test/cbc"


def test_general_chat_rejects_unavailable_provider_instead_of_faking_response():
    with patch("app.interpretation_service.get_rag_store", return_value=MockRagStore()), patch(
        "app.interpretation_service.get_llm_provider",
        return_value=type("Unavailable", (), {
            "is_available": lambda _self: (False, "Provider is not configured")
        })(),
    ):
        with pytest.raises(ProviderUnavailableError):
            answer_general_question({"question": "What is a CBC?"})


def test_general_chat_endpoint_validates_question_and_returns_clean_provider_error():
    client = TestClient(app)
    empty = client.post("/chat", json={"question": ""})
    assert empty.status_code == 422

    with patch("app.main.answer_general_question", side_effect=ProviderUnavailableError(
        "Assistant unavailable", category="rate_limit"
    )):
        limited = client.post("/chat", json={"question": "What is a CBC?"})
    assert limited.status_code == 429
    assert limited.json()["detail"] == "Assistant unavailable"
