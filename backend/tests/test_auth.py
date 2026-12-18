from __future__ import annotations

import copy
import re
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient
from pymongo import DESCENDING
from pymongo.errors import DuplicateKeyError

from app import api_sources, auth_service, db
from app.main import app


def _match_filter(doc: Dict[str, Any], filt: Dict[str, Any]) -> bool:
    for key, val in filt.items():
        if key == "$or":
            if not any(_match_filter(doc, clause) for clause in val):
                return False
            continue
        doc_val = doc.get(key)
        if isinstance(val, dict):
            if "$exists" in val:
                exists = key in doc
                if bool(val["$exists"]) != exists:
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
    def __init__(self, unique_fields: Optional[List[str]] = None) -> None:
        self.docs: List[Dict[str, Any]] = []
        self._unique_fields = unique_fields or []
        self._lock = threading.Lock()

    def insert_one(self, doc: Dict[str, Any]):
        with self._lock:
            for field in self._unique_fields:
                if field in doc and any(d.get(field) == doc[field] for d in self.docs):
                    raise DuplicateKeyError(f"Duplicate value for unique field {field}")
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
            return copy.deepcopy(matches[0])

    def find(self, filt: Optional[Dict[str, Any]] = None) -> _FakeCursor:
        with self._lock:
            return _FakeCursor([copy.deepcopy(d) for d in self.docs if _match_filter(d, filt or {})])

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


class _FakeDB:
    def __init__(self) -> None:
        self._cols: Dict[str, _FakeCollection] = {
            "users": _FakeCollection(unique_fields=["id", "email"]),
        }

    def __getitem__(self, name: str) -> _FakeCollection:
        return self._cols.setdefault(name, _FakeCollection())


class _NoopRagStore:
    def get_status(self):
        return {"status": "ok", "faissVectors": 0, "storedChunks": 0}

    def rebuild_from_chunks(self, chunks):
        return {"rebuilt": True, "chunkCount": len(chunks or [])}

    def remove_source(self, source_id):
        return {"removed": 0}


@pytest.fixture
def auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    uploads = tmp_path / "uploads"
    knowledge = tmp_path / "knowledge_files"
    uploads.mkdir()
    knowledge.mkdir()
    monkeypatch.setenv("UPLOADS_DIR", str(uploads))
    monkeypatch.setenv("KNOWLEDGE_FILES_DIR", str(knowledge))
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-random-secret-key-at-least-32-chars!!")
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60")

    fake_db = _FakeDB()
    db.set_test_database(fake_db)
    monkeypatch.setattr(api_sources, "get_rag_store", lambda: _NoopRagStore())

    client = TestClient(app)
    yield {"client": client, "db": fake_db}
    db.set_test_database(None)


def _register(client: TestClient, name: str, email: str, password: str = "StrongPass123!"):
    return client.post("/api/auth/register", json={"name": name, "email": email, "password": password})


def _auth_header(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_public_endpoints_accessible_without_token(auth_env):
    client = auth_env["client"]
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/datasets/overview").status_code == 200
    assert client.get("/api/ml/status").status_code == 200
    assert client.get("/api/ml/robustness/metric-dictionary").status_code == 200


def test_register_login_me_and_duplicate_email(auth_env):
    client = auth_env["client"]
    fake_db = auth_env["db"]

    # Weak password rejected
    weak = _register(client, "Asha", "asha@example.com", "short")
    assert weak.status_code == 400
    assert weak.json()["code"] == "WEAK_PASSWORD"

    # Successful registration always assigns "user" role and lowercases email
    reg = _register(client, "Asha Verma", "Asha@Example.com", "StrongPass123!")
    assert reg.status_code == 201
    rjson = reg.json()
    assert rjson["token_type"] == "bearer"
    assert rjson["user"]["email"] == "asha@example.com"
    assert rjson["user"]["role"] == "user"
    assert "passwordHash" not in rjson["user"]

    stored = fake_db["users"].find_one({"email": "asha@example.com"})
    assert stored is not None
    assert stored["passwordHash"].startswith("$argon2")

    # Duplicate email (case-insensitive) rejected with 409
    dup = _register(client, "Duplicate", "ASHA@example.com", "AnotherPass123!")
    assert dup.status_code == 409
    assert dup.json()["code"] == "EMAIL_ALREADY_EXISTS"

    # Login wrong password -> 401
    bad_pw = client.post("/api/auth/login", json={"email": "asha@example.com", "password": "wrong"})
    assert bad_pw.status_code == 401
    assert bad_pw.json()["code"] == "INVALID_CREDENTIALS"

    # Login unknown user -> 401
    unknown = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "StrongPass123!"})
    assert unknown.status_code == 401

    # Login success -> 200
    ok = client.post("/api/auth/login", json={"email": "Asha@example.com", "password": "StrongPass123!"})
    assert ok.status_code == 200
    token = ok.json()["access_token"]

    # GET /api/auth/me with valid token -> 200 (no passwordHash)
    me = client.get("/api/auth/me", headers=_auth_header(token))
    assert me.status_code == 200
    assert me.json()["user"]["email"] == "asha@example.com"
    assert "passwordHash" not in me.json()["user"]


def test_missing_invalid_and_expired_tokens_return_401(auth_env):
    client = auth_env["client"]
    reg = _register(client, "Token User", "token@example.com")
    user_id = reg.json()["user"]["id"]

    # Missing token
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/reports").status_code == 401
    assert client.post("/api/chat", json={"question": "Hello"}).status_code == 401

    # Invalid token
    assert client.get("/api/auth/me", headers=_auth_header("not.a.jwt")).status_code == 401

    # Expired token
    expired = auth_service.create_access_token(
        user_id=user_id,
        email="token@example.com",
        role="user",
        expires_delta=timedelta(seconds=-10),
    )
    exp_res = client.get("/api/auth/me", headers=_auth_header(expired))
    assert exp_res.status_code == 401
    assert exp_res.json()["code"] == "TOKEN_EXPIRED"


def test_cross_user_report_isolation_and_legacy_records(auth_env):
    client = auth_env["client"]
    fake_db = auth_env["db"]

    a_res = _register(client, "Alice", "alice@example.com").json()
    b_res = _register(client, "Bob", "bob@example.com").json()
    r_res = _register(client, "Dr. Rao", "rao@example.com").json()
    # Promote Dr. Rao to researcher in test DB
    fake_db["users"].find_one_and_update({"id": r_res["user"]["id"]}, {"$set": {"role": "researcher"}})

    # Seed a legacy report with NO ownerId
    fake_db["reports"].insert_one(
        {
            "reportId": "rep_legacy_001",
            "originalFilename": "legacy.pdf",
            "fileType": "pdf",
            "mimeType": "application/pdf",
            "fileSize": 100,
            "storageName": "legacy.pdf",
            "processingStatus": "uploaded",
            "structuredValues": [],
        }
    )

    # Alice uploads her own report
    up = client.post(
        "/api/reports",
        files={"report": ("alice.pdf", b"%PDF-1.4 alice", "application/pdf")},
        headers=_auth_header(a_res["access_token"]),
    )
    assert up.status_code == 201
    alice_rep_id = up.json()["report"]["reportId"]
    assert up.json()["report"]["ownerId"] == a_res["user"]["id"]

    # Alice sees only her report (not legacy)
    alice_list = client.get("/api/reports", headers=_auth_header(a_res["access_token"])).json()
    assert alice_list["pagination"]["total"] == 1
    assert alice_list["reports"][0]["reportId"] == alice_rep_id

    # Bob cannot list, read, edit, confirm, interpret, or delete Alice's report
    bob_hdr = _auth_header(b_res["access_token"])
    assert client.get("/api/reports", headers=bob_hdr).json()["pagination"]["total"] == 0
    assert client.get(f"/api/reports/{alice_rep_id}", headers=bob_hdr).status_code == 403
    assert client.patch(f"/api/reports/{alice_rep_id}/values", json={"values": []}, headers=bob_hdr).status_code == 403
    assert client.post(f"/api/reports/{alice_rep_id}/confirm", headers=bob_hdr).status_code == 403
    assert client.post(f"/api/reports/{alice_rep_id}/interpret", headers=bob_hdr).status_code == 403
    assert client.delete(f"/api/reports/{alice_rep_id}", headers=bob_hdr).status_code == 403

    # Standard user cannot access legacy report without ownerId
    assert client.get("/api/reports/rep_legacy_001", headers=bob_hdr).status_code == 403

    # Researcher CAN see legacy report without ownerId (and NOT Alice's private report)
    res_hdr = _auth_header(r_res["access_token"])
    assert client.get("/api/reports/rep_legacy_001", headers=res_hdr).status_code == 200
    assert client.get(f"/api/reports/{alice_rep_id}", headers=res_hdr).status_code == 403


def test_rbac_blocks_standard_user_from_privileged_routes(auth_env):
    client = auth_env["client"]
    fake_db = auth_env["db"]

    user_reg = _register(client, "Regular User", "user@example.com").json()
    res_reg = _register(client, "Researcher", "researcher@example.com").json()
    fake_db["users"].find_one_and_update({"id": res_reg["user"]["id"]}, {"$set": {"role": "researcher"}})

    user_hdr = _auth_header(user_reg["access_token"])
    res_hdr = _auth_header(res_reg["access_token"])

    # Stage 6 writes blocked for standard user -> 403
    assert (
        client.post(
            "/api/sources",
            json={"title": "Test", "organizationOrAuthor": "Org", "url": "https://example.com"},
            headers=user_hdr,
        ).status_code
        == 403
    )
    assert client.post("/api/sources/index/rebuild", headers=user_hdr).status_code == 403
    assert client.post("/api/sources/curated/seed", headers=user_hdr).status_code == 403
    assert client.delete("/api/sources/src_any", headers=user_hdr).status_code == 403

    # Stage 8 mutating routes blocked for standard user -> 403
    assert client.post("/api/ml/train", headers=user_hdr).status_code == 403
    assert client.post("/api/ml/benchmark/run", json={}, headers=user_hdr).status_code == 403
    assert (
        client.patch(
            "/api/ml/audit/experiments/exp_001/cases/case_001/claims/clm_001/review",
            json={"human_reviewed_status": "supported", "reviewer_reason": "Looks good"},
            headers=user_hdr,
        ).status_code
        == 403
    )

    # Researcher IS allowed to create a source and rebuild index
    created_src = client.post(
        "/api/sources",
        json={"title": "CBC Ref", "organizationOrAuthor": "NLM", "url": "https://medlineplus.gov/cbc"},
        headers=res_hdr,
    )
    assert created_src.status_code == 201
    rebuilt = client.post("/api/sources/index/rebuild", headers=res_hdr)
    assert rebuilt.status_code == 200
