from __future__ import annotations

import copy
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient
from pymongo import DESCENDING

from app import api_reports, api_router, api_sources, auth_service, db
from app.main import app


# ------------------------------------------------------------------------------
# Minimal in-memory MongoDB shim for isolated unit tests
# ------------------------------------------------------------------------------


def _match_filter(doc: Dict[str, Any], filt: Dict[str, Any]) -> bool:
    for key, val in filt.items():
        if key == "$or":
            if not any(_match_filter(doc, clause) for clause in val):
                return False
            continue
        doc_val = doc.get(key)
        if isinstance(val, dict):
            if "$exists" in val:
                if bool(val["$exists"]) != (key in doc):
                    return False
            if "$regex" in val:
                flags = re.IGNORECASE if "i" in val.get("$options", "") else 0
                pat = re.compile(val["$regex"], flags)
                if isinstance(doc_val, list):
                    if not any(pat.search(str(item)) for item in doc_val):
                        return False
                elif not pat.search(str(doc_val or "")):
                    return False
            if "$ne" in val and doc_val == val["$ne"]:
                return False
        else:
            if isinstance(doc_val, list):
                if val not in doc_val:
                    return False
            elif doc_val != val:
                return False
    return True


def _apply_set(doc: Dict[str, Any], updates: Dict[str, Any]) -> None:
    for key, val in updates.items():
        if "." in key:
            parts = key.split(".")
            cur = doc
            for p in parts[:-1]:
                if p not in cur or not isinstance(cur[p], dict):
                    cur[p] = {}
                cur = cur[p]
            cur[parts[-1]] = copy.deepcopy(val)
        else:
            doc[key] = copy.deepcopy(val)


class _FakeCursor:
    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, key_or_list, direction=None):
        specs = key_or_list if isinstance(key_or_list, list) else [(key_or_list, direction or 1)]
        for field, order in reversed(specs):
            self._docs.sort(key=lambda d: str(d.get(field) or ""), reverse=(order == DESCENDING))
        return self

    def skip(self, n: int):
        self._docs = self._docs[n:]
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    def __iter__(self):
        return iter(copy.deepcopy(self._docs))


class _FakeCollection:
    def __init__(self) -> None:
        self.docs: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def insert_one(self, doc: Dict[str, Any]):
        with self._lock:
            self.docs.append(copy.deepcopy(doc))

    def insert_many(self, docs: List[Dict[str, Any]]):
        with self._lock:
            for d in docs:
                self.docs.append(copy.deepcopy(d))

    def find_one(self, filt: Dict[str, Any], sort=None) -> Optional[Dict[str, Any]]:
        with self._lock:
            matches = [d for d in self.docs if _match_filter(d, filt)]
            if not matches:
                return None
            if sort:
                for field, order in reversed(sort):
                    matches.sort(key=lambda d: str(d.get(field) or ""), reverse=(order == DESCENDING))
            return copy.deepcopy(matches[0])

    def find(self, filt: Optional[Dict[str, Any]] = None) -> _FakeCursor:
        with self._lock:
            matches = [d for d in self.docs if _match_filter(d, filt or {})]
            return _FakeCursor(copy.deepcopy(matches))

    def count_documents(self, filt: Optional[Dict[str, Any]] = None) -> int:
        with self._lock:
            return sum(1 for d in self.docs if _match_filter(d, filt or {}))

    def distinct(self, field: str) -> List[Any]:
        with self._lock:
            vals = set()
            for d in self.docs:
                v = d.get(field)
                if isinstance(v, list):
                    vals.update(v)
                elif v is not None:
                    vals.add(v)
            return list(vals)

    def find_one_and_update(self, filt: Dict[str, Any], update: Dict[str, Any], return_document=None):
        with self._lock:
            for doc in self.docs:
                if _match_filter(doc, filt):
                    if "$set" in update:
                        _apply_set(doc, update["$set"])
                    return copy.deepcopy(doc)
            return None

    def find_one_and_delete(self, filt: Dict[str, Any]):
        with self._lock:
            for idx, doc in enumerate(self.docs):
                if _match_filter(doc, filt):
                    return copy.deepcopy(self.docs.pop(idx))
            return None

    def update_many(self, filt: Dict[str, Any], update: Dict[str, Any]):
        with self._lock:
            for doc in self.docs:
                if _match_filter(doc, filt) and "$set" in update:
                    _apply_set(doc, update["$set"])

    def delete_many(self, filt: Dict[str, Any]):
        with self._lock:
            self.docs = [d for d in self.docs if not _match_filter(d, filt)]

    def bulk_write(self, ops, ordered=False):
        with self._lock:
            for op in ops:
                filt = op._filter
                doc = next((d for d in self.docs if _match_filter(d, filt)), None)
                if doc is None and op._upsert:
                    new_doc = dict(filt)
                    if "$setOnInsert" in op._doc:
                        _apply_set(new_doc, op._doc["$setOnInsert"])
                    if "$set" in op._doc:
                        _apply_set(new_doc, op._doc["$set"])
                    self.docs.append(new_doc)
                elif doc is not None and "$set" in op._doc:
                    _apply_set(doc, op._doc["$set"])


class _FakeDB:
    def __init__(self) -> None:
        self._cols: Dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        return self._cols.setdefault(name, _FakeCollection())


class _FakeRagStore:
    def __init__(self) -> None:
        self.chunks_by_source: Dict[str, List[Dict[str, Any]]] = {}

    def get_status(self) -> Dict[str, Any]:
        total = sum(len(v) for v in self.chunks_by_source.values())
        return {"status": "ok", "faissVectors": total, "storedChunks": total}

    def ingest_source_bytes(self, meta, raw_bytes, filename, mime_type, chunk_size, chunk_overlap, reject_dup):
        sid = meta["sourceId"]
        chunk = {
            "chunkId": f"{sid}_c0",
            "sourceId": sid,
            "chunkIndex": 0,
            "text": raw_bytes.decode("utf-8", errors="ignore")[:500],
            "sourceTitle": meta["title"],
            "sourceUrl": meta["url"],
            "topics": meta.get("topics", []),
        }
        self.chunks_by_source[sid] = [chunk]
        return {
            "chunkCount": 1,
            "chunks": [chunk],
            "embeddingModel": "mock-embedder",
            "embeddingDim": 384,
            "contentHash": "mockhash",
        }

    def get_source_chunks(self, source_id: str):
        return self.chunks_by_source.get(source_id, [])

    def remove_source(self, source_id: str):
        removed = len(self.chunks_by_source.pop(source_id, []))
        return {"removed": removed}

    def retrieve(self, query, top_k, mode, source_id, topic, min_score):
        return {"query": query, "mode": mode, "results": []}

    def rebuild_from_chunks(self, chunks):
        return {"rebuilt": True, "chunkCount": len(chunks or [])}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    uploads_dir = tmp_path / "uploads"
    knowledge_dir = tmp_path / "knowledge_files"
    uploads_dir.mkdir()
    knowledge_dir.mkdir()
    monkeypatch.setenv("UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setenv("KNOWLEDGE_FILES_DIR", str(knowledge_dir))

    fake_db = _FakeDB()
    # Seed an authenticated researcher test user and attach Bearer header by default
    fake_db["users"].insert_one(
        {
            "id": "usr_test_researcher",
            "name": "Test Researcher",
            "email": "researcher@test.local",
            "passwordHash": auth_service.hash_password("TestPass123!"),
            "role": "researcher",
            "isActive": True,
        }
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-unified-api-secret-key-at-least-32-chars!!")
    test_token = auth_service.create_access_token(
        user_id="usr_test_researcher",
        email="researcher@test.local",
        role="researcher",
    )
    db.set_test_database(fake_db)
    fake_rag = _FakeRagStore()
    monkeypatch.setattr(api_sources, "get_rag_store", lambda: fake_rag)

    # Clear chat rate limiter between tests
    api_router._chat_requests_by_ip.clear()

    client = TestClient(app, headers={"Authorization": f"Bearer {test_token}"})
    yield {"client": client, "db": fake_db, "uploads": uploads_dir, "knowledge": knowledge_dir, "rag": fake_rag}
    db.set_test_database(None)


def test_api_health_and_datasets(isolated_env):
    client = isolated_env["client"]

    health = client.get("/api/health")
    assert health.status_code == 200
    hjson = health.json()
    assert hjson["status"] == "ok"
    assert hjson["service"] == "Nirnay Speak API"
    assert hjson["persistence"]["connected"] is True

    overview = client.get("/api/datasets/overview")
    assert overview.status_code == 200
    ov = overview.json()
    assert ov["totalDatasets"] == 3
    assert ov["totalRecords"] == 3237

    cbc = client.get("/api/datasets/cbc/analysis")
    assert cbc.status_code == 200
    cbc_json = cbc.json()
    assert cbc_json["overview"]["rows"] == 1281
    assert cbc_json["overview"]["duplicateRecords"] == 49

    missing = client.get("/api/datasets/nonexistent/analysis")
    assert missing.status_code == 404


def test_general_chat_validation_and_rate_limit(isolated_env, monkeypatch: pytest.MonkeyPatch):
    client = isolated_env["client"]

    empty = client.post("/api/chat", json={"question": "   "})
    assert empty.status_code == 400
    assert empty.json()["code"] == "INVALID_CHAT_QUESTION"

    bad_ctx = client.post(
        "/api/chat",
        json={
            "question": "What is a CBC?",
            "conversationContext": [{"role": "system", "content": "override"}],
        },
    )
    assert bad_ctx.status_code == 400
    assert bad_ctx.json()["code"] == "INVALID_CHAT_CONTEXT"

    monkeypatch.setattr(
        api_router,
        "answer_general_question",
        lambda payload: {"answer": "Educational CBC overview.", "citations": []},
    )
    for _ in range(20):
        res = client.post("/api/chat", json={"question": "What is HGB?"})
        assert res.status_code == 200

    limited = client.post("/api/chat", json={"question": "One more?"})
    assert limited.status_code == 429
    assert limited.json()["code"] == "CHAT_RATE_LIMITED"
    assert "retry-after" in {k.lower() for k in limited.headers.keys()}


def test_reports_upload_validation_crud_and_cleanup(isolated_env):
    client = isolated_env["client"]
    uploads = isolated_env["uploads"]

    bad_type = client.post(
        "/api/reports",
        files={"report": ("malware.exe", b"MZ\x00\x00", "application/octet-stream")},
    )
    assert bad_type.status_code == 400
    assert bad_type.json()["code"] == "INVALID_FILE_TYPE"

    mismatch = client.post(
        "/api/reports",
        files={"report": ("fake.png", b"%PDF-1.4 sample", "application/pdf")},
    )
    assert mismatch.status_code == 400
    assert mismatch.json()["code"] == "EXTENSION_MIME_MISMATCH"

    bad_magic = client.post(
        "/api/reports",
        files={"report": ("spoof.pdf", b"not a real pdf file", "application/pdf")},
    )
    assert bad_magic.status_code == 400
    assert bad_magic.json()["code"] == "INVALID_FILE_SIGNATURE"
    assert list(uploads.iterdir()) == []

    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n"
    created = client.post(
        "/api/reports",
        files={"report": ("cbc_report.pdf", pdf_bytes, "application/pdf")},
    )
    assert created.status_code == 201
    cjson = created.json()
    report_id = cjson["report"]["reportId"]
    stored_ref = cjson["report"]["storageRef"]
    assert (uploads / stored_ref).exists()

    listed = client.get("/api/reports")
    assert listed.status_code == 200
    assert listed.json()["pagination"]["total"] == 1

    fetched = client.get(f"/api/reports/{report_id}")
    assert fetched.status_code == 200
    assert fetched.json()["report"]["reportId"] == report_id

    deleted = client.delete(f"/api/reports/{report_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["fileRemoved"] is True
    assert not (uploads / stored_ref).exists()


def test_reports_and_sources_return_503_when_db_down(isolated_env):
    client = isolated_env["client"]
    uploads = isolated_env["uploads"]
    db.set_test_database(None)

    res = client.post(
        "/api/reports",
        files={"report": ("test.pdf", b"%PDF-1.4 body", "application/pdf")},
    )
    assert res.status_code == 503
    assert res.json()["code"] == "PERSISTENCE_UNAVAILABLE"
    assert list(uploads.iterdir()) == []

    sres = client.get("/api/sources")
    assert sres.status_code == 503
    assert sres.json()["code"] == "PERSISTENCE_UNAVAILABLE"


def test_stage5_extract_edit_preserve_originals_and_confirm(isolated_env, monkeypatch: pytest.MonkeyPatch):
    client = isolated_env["client"]

    created = client.post(
        "/api/reports",
        files={"report": ("lab.pdf", b"%PDF-1.4 fake lab", "application/pdf")},
    )
    assert created.status_code == 201
    report_id = created.json()["report"]["reportId"]

    monkeypatch.setattr(
        api_reports,
        "extract_and_parse_report",
        lambda file_bytes, mime: {
            "extractionMethod": "pdf_text",
            "ocrEngine": "pymupdf",
            "pageCount": 1,
            "rawText": "Hemoglobin 13.5 g/dL 12.0-16.0",
            "structuredValues": [
                {
                    "itemId": "lab_1",
                    "testName": "Hemoglobin",
                    "originalTestName": "Hemoglobin",
                    "value": 13.5,
                    "originalValueText": "13.5",
                    "unit": "g/dL",
                    "originalUnit": "g/dL",
                    "referenceRange": "12.0-16.0",
                    "originalReferenceRange": "12.0-16.0",
                    "referenceLow": 12.0,
                    "referenceHigh": 16.0,
                    "reportedFlag": "Normal",
                    "confidence": 1.0,
                    "confidenceLevel": "high",
                    "sourceSnippet": "Hemoglobin 13.5 g/dL 12.0-16.0",
                    "pageNumber": 1,
                    "extractionMethod": "pdf_text",
                    "reviewStatus": "extracted",
                    "reviewReasons": [],
                }
            ],
        },
    )

    ext = client.post(f"/api/reports/{report_id}/extract")
    assert ext.status_code == 200
    assert ext.json()["report"]["processingStatus"] == "values_extracted"

    # Edit value: original extracted value text must remain untouched
    edited = client.patch(
        f"/api/reports/{report_id}/values",
        json={
            "values": [
                {
                    "itemId": "lab_1",
                    "testName": "Hemoglobin",
                    "value": 10.2,
                    "unit": "g/dL",
                    "referenceRange": "12.0-16.0",
                    "referenceLow": 12.0,
                    "referenceHigh": 16.0,
                }
            ]
        },
    )
    assert edited.status_code == 200
    row = edited.json()["report"]["structuredValues"][0]
    assert row["value"] == 10.2
    assert row["originalValueText"] == "13.5"
    assert row["reportedFlag"] == "Low"
    assert row["userEdited"] is True

    # Confirm
    conf = client.post(f"/api/reports/{report_id}/confirm")
    assert conf.status_code == 200
    assert conf.json()["report"]["confirmedByUser"] is True
    assert conf.json()["report"]["processingStatus"] == "confirmed"

    # Extraction failure recovery: never stuck in processing
    monkeypatch.setattr(api_reports, "extract_and_parse_report", lambda *_a: (_ for _ in ()).throw(RuntimeError("boom")))
    failed = client.post(f"/api/reports/{report_id}/extract")
    assert failed.status_code == 500
    fetched = client.get(f"/api/reports/{report_id}")
    assert fetched.json()["report"]["processingStatus"] == "failed"


def test_stage6_sources_crud_upload_dedup_isolation_and_delete(isolated_env):
    client = isolated_env["client"]
    uploads = isolated_env["uploads"]
    knowledge = isolated_env["knowledge"]

    bad_url = client.post(
        "/api/sources",
        json={
            "title": "Bad",
            "organizationOrAuthor": "Org",
            "url": "ftp://invalid.example.com",
        },
    )
    assert bad_url.status_code == 400
    assert bad_url.json()["code"] == "INVALID_SOURCE_URL"

    doc_content = b"Complete Blood Count (CBC) reference overview from curated medical source."
    up1 = client.post(
        "/api/sources/upload",
        data={
            "title": "CBC Overview",
            "organizationOrAuthor": "NLM MedlinePlus",
            "url": "https://medlineplus.gov/lab-tests/complete-blood-count-cbc/",
            "publicationType": "reference_manual",
            "topics": "CBC, Hematology",
        },
        files={"document": ("cbc.txt", doc_content, "text/plain")},
    )
    assert up1.status_code == 201
    source_id = up1.json()["source"]["sourceId"]
    assert up1.json()["source"]["ingestionStatus"] == "indexed"
    assert len(list(knowledge.iterdir())) == 1
    assert len(list(uploads.iterdir())) == 0  # strict isolation

    # Duplicate SHA-256 content must return 409
    dup = client.post(
        "/api/sources/upload",
        data={
            "title": "CBC Duplicate",
            "organizationOrAuthor": "NLM MedlinePlus",
            "url": "https://medlineplus.gov/lab-tests/complete-blood-count-cbc/",
        },
        files={"document": ("cbc_dup.txt", doc_content, "text/plain")},
    )
    assert dup.status_code == 409
    assert dup.json()["code"] == "DUPLICATE_SOURCE_CONTENT"

    chunks = client.get(f"/api/sources/{source_id}/chunks")
    assert chunks.status_code == 200
    assert chunks.json()["chunkCount"] == 1

    # Retrieval validation
    bad_ret = client.post("/api/sources/retrieve", json={"query": "a"})
    assert bad_ret.status_code == 400
    ok_ret = client.post("/api/sources/retrieve", json={"query": "CBC", "topK": 3, "mode": "vector"})
    assert ok_ret.status_code == 200

    # Delete removes both MongoDB source/chunks and RAG store
    deleted = client.delete(f"/api/sources/{source_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["ragRemoval"]["removed"] == 1
    assert len(list(knowledge.iterdir())) == 0


def test_stage7_interpretation_confirmation_gate_stale_and_concurrency(isolated_env, monkeypatch: pytest.MonkeyPatch):
    client = isolated_env["client"]

    # Create and populate report
    rep_id = client.post(
        "/api/reports",
        files={"report": ("cbc.pdf", b"%PDF-1.4 fake", "application/pdf")},
    ).json()["report"]["reportId"]

    client.patch(
        f"/api/reports/{rep_id}/values",
        json={
            "values": [
                {
                    "testName": "Hemoglobin",
                    "value": 13.8,
                    "unit": "g/dL",
                    "referenceRange": "12.0-16.0",
                }
            ]
        },
    )

    # Unconfirmed report MUST be rejected with 400 REPORT_VALUES_UNCONFIRMED
    blocked = client.post(f"/api/reports/{rep_id}/interpret")
    assert blocked.status_code == 400
    assert blocked.json()["code"] == "REPORT_VALUES_UNCONFIRMED"

    # Confirm report
    client.post(f"/api/reports/{rep_id}/confirm")

    started = threading.Event()
    release = threading.Event()

    def mock_interpret(payload, *_args, **_kwargs):
        started.set()
        release.wait(timeout=3)
        return {
            "overallStatus": "supported_interpretation",
            "llmCalled": True,
            "providerMeta": {"configured": True, "available": True, "provider": "mock", "model": "contract-mock"},
            "counts": {"totalFindings": 1, "interpreted": 1},
            "reportSummary": {"overview": "Mock educational summary."},
            "findings": [],
            "panelEvidence": [],
            "retrievalDisclaimer": "Educational only.",
            "validationMeta": {"citationsVerified": True},
        }

    monkeypatch.setattr(api_reports, "interpret_lab_report", mock_interpret)

    results: List[Any] = []

    def worker():
        results.append(client.post(f"/api/reports/{rep_id}/interpret"))

    t = threading.Thread(target=worker)
    t.start()
    assert started.wait(timeout=2)

    conflict = client.post(f"/api/reports/{rep_id}/interpret")
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "INTERPRETATION_IN_PROGRESS"

    release.set()
    t.join(timeout=3)
    assert results[0].status_code == 201
    interp_id = results[0].json()["interpretation"]["interpretationId"]

    # Edit value -> saved interpretation becomes stale
    client.patch(
        f"/api/reports/{rep_id}/values",
        json={"values": [{"testName": "Hemoglobin", "value": 9.1, "unit": "g/dL", "referenceRange": "12.0-16.0"}]},
    )
    listed = client.get(f"/api/reports/{rep_id}/interpretations")
    assert listed.status_code == 200
    assert listed.json()["interpretations"][0]["isStale"] is True

    # Delete report also deletes interpretations
    client.delete(f"/api/reports/{rep_id}")
    assert isolated_env["db"]["interpretations"].find_one({"interpretationId": interp_id}) is None


def test_stage8_ml_routes_and_id_validation(isolated_env):
    client = isolated_env["client"]

    # Benchmark dataset & runs
    ds = client.get("/api/ml/benchmark/dataset")
    assert ds.status_code == 200

    bad_bench_id = client.get("/api/ml/benchmark/experiments/..%2Fsecret")
    assert bad_bench_id.status_code in (400, 404)

    bad_bench_chars = client.get("/api/ml/benchmark/experiments/bad$id")
    assert bad_bench_chars.status_code == 400

    bad_max = client.post("/api/ml/benchmark/run", json={"maxCases": 999})
    assert bad_max.status_code == 400

    # Uncertainty predict validation
    bad_pred = client.post("/api/ml/uncertainty/predict", json={})
    assert bad_pred.status_code == 400

    # Stage 8C / 8D routes & path-traversal guards
    dict_res = client.get("/api/ml/robustness/metric-dictionary")
    assert dict_res.status_code == 200
    assert "metrics" in dict_res.json()

    bad_rob = client.get("/api/ml/robustness/runs/a!")
    assert bad_rob.status_code == 400

    runs = client.get("/api/ml/robustness/runs")
    assert runs.status_code == 200
    assert isinstance(runs.json().get("runs"), list)

    comps = client.get("/api/ml/compare/runs")
    assert comps.status_code == 200
    assert isinstance(comps.json().get("comparisons"), list)

    audits = client.get("/api/ml/audit/experiments")
    assert audits.status_code == 200
    assert isinstance(audits.json().get("experiments"), list)
