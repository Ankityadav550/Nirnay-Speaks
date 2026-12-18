from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from pymongo import ASCENDING, DESCENDING, ReturnDocument

from .api_errors import ApiError
from .config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, KNOWLEDGE_CORPUS_DIR
from .db import get_collection, is_persistence_ready
from .file_storage import resolve_safe_knowledge_path, safe_delete_knowledge_file
from .rag_eval import EVAL_JSON_PATH, run_retrieval_evaluation
from .rag_service import get_rag_store, load_curated_corpus_manifest

PUBLICATION_TYPES = [
    "guideline",
    "journal_article",
    "reference_manual",
    "clinical_database",
    "textbook",
    "other",
]

SOURCE_STATUSES = [
    "manual_reference",
    "metadata_verified",
    "pending_review",
    "archived",
    "queued",
    "processing",
    "indexed",
    "failed",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(val: Any) -> Any:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
        return val.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return val


def _strip_mongo_id(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not doc:
        return None
    return {k: v for k, v in doc.items() if k != "_id"}


def _persistence_unavailable_error() -> ApiError:
    return ApiError(
        "Database persistence is unavailable. Configure and start MongoDB to manage sources.",
        status_code=503,
        code="PERSISTENCE_UNAVAILABLE",
    )


def validate_http_url(raw_url: Any) -> str:
    value = str(raw_url or "").strip()
    if not value:
        raise ApiError("Source URL is required.", status_code=400, code="INVALID_SOURCE_URL")
    try:
        parsed = urlparse(value)
    except Exception as exc:
        raise ApiError("Source URL must be a valid web URL.", status_code=400, code="INVALID_SOURCE_URL") from exc
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ApiError("Source URL must use http:// or https://.", status_code=400, code="INVALID_SOURCE_URL")
    return value


def _normalize_topics(raw_topics: Any) -> List[str]:
    if isinstance(raw_topics, list):
        items = [str(t).strip() for t in raw_topics if str(t).strip()]
    elif isinstance(raw_topics, str):
        items = [t.strip() for t in raw_topics.split(",") if t.strip()]
    else:
        return []
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
        if len(out) >= 15:
            break
    return out


def _validate_and_normalize_source_payload(payload: Dict[str, Any], partial: bool = False) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    if not partial or "title" in payload:
        title = str(payload.get("title") or "").strip()
        if not title:
            raise ApiError("Source title is required.", status_code=400, code="INVALID_SOURCE_INPUT")
        clean["title"] = title

    if not partial or "organizationOrAuthor" in payload:
        org = str(payload.get("organizationOrAuthor") or "").strip()
        if not org:
            raise ApiError("Organization or author is required.", status_code=400, code="INVALID_SOURCE_INPUT")
        clean["organizationOrAuthor"] = org

    if not partial or "url" in payload:
        clean["url"] = validate_http_url(payload.get("url"))

    if "publicationType" in payload and payload.get("publicationType") is not None:
        pub_type = str(payload.get("publicationType")).strip()
        if pub_type not in PUBLICATION_TYPES:
            raise ApiError(f"Invalid publication type: {pub_type}", status_code=400, code="INVALID_SOURCE_INPUT")
        clean["publicationType"] = pub_type
    elif not partial:
        clean["publicationType"] = "guideline"

    if "status" in payload and payload.get("status") is not None:
        st = str(payload.get("status")).strip()
        if st not in SOURCE_STATUSES:
            raise ApiError(f"Invalid source status: {st}", status_code=400, code="INVALID_SOURCE_INPUT")
        clean["status"] = st
    elif not partial:
        clean["status"] = "manual_reference"

    if "topics" in payload:
        clean["topics"] = _normalize_topics(payload.get("topics"))
    elif not partial:
        clean["topics"] = []

    for str_field in ("description", "publicationDate", "notes", "licenseInfo", "retrievalDate"):
        if str_field in payload:
            clean[str_field] = str(payload.get(str_field) or "").strip()
    if "reliabilityTier" in payload:
        clean["reliabilityTier"] = str(payload.get("reliabilityTier") or "").strip() or "curated"
    if "version" in payload:
        clean["version"] = str(payload.get("version") or "").strip() or "1.0"
    return clean


def serialize_source(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    raw = _strip_mongo_id(doc)
    if not raw:
        return None
    return {
        "sourceId": raw.get("sourceId"),
        "title": raw.get("title"),
        "organizationOrAuthor": raw.get("organizationOrAuthor"),
        "url": raw.get("url"),
        "publicationType": raw.get("publicationType"),
        "topics": raw.get("topics") if isinstance(raw.get("topics"), list) else [],
        "description": raw.get("description") or "",
        "publicationDate": raw.get("publicationDate") or "",
        "dateAdded": _iso(raw.get("dateAdded") or raw.get("createdAt")),
        "notes": raw.get("notes") or "",
        "status": raw.get("status") or "manual_reference",
        "evidenceRole": raw.get("evidenceRole") or "manual_reference_only",
        "ingestionStatus": raw.get("ingestionStatus") or "not_ingested",
        "ingestionError": raw.get("ingestionError") or "",
        "indexedAt": _iso(raw.get("indexedAt")),
        "chunkCount": raw.get("chunkCount") or 0,
        "contentHash": raw.get("contentHash") or "",
        "retrievalDate": raw.get("retrievalDate") or "",
        "version": raw.get("version") or "1.0",
        "licenseInfo": raw.get("licenseInfo") or "",
        "reliabilityTier": raw.get("reliabilityTier") or "curated",
        "hasUploadedDocument": bool(raw.get("storageName") or raw.get("curatedSlug")),
        "originalFilename": raw.get("originalFilename") or "",
        "curatedSlug": raw.get("curatedSlug") or "",
        "createdAt": _iso(raw.get("createdAt")),
        "updatedAt": _iso(raw.get("updatedAt")),
    }


def _persist_source_chunks(source_id: str, chunks: List[Dict[str, Any]]) -> None:
    chunk_col = get_collection("sourcechunks")
    if chunk_col is None:
        return
    chunk_col.delete_many({"sourceId": source_id})
    if chunks:
        now = _utcnow()
        docs = [{**c, "createdAt": c.get("createdAt") or now, "updatedAt": now} for c in chunks]
        chunk_col.insert_many(docs)


def list_sources(
    search: str = "",
    publication_type: str = "all",
    topic: str = "all",
    ingestion_status: str = "all",
) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    assert sources is not None

    filt: Dict[str, Any] = {}
    clean_search = str(search or "").strip()
    if clean_search:
        escaped = re.escape(clean_search)
        filt["$or"] = [
            {"title": {"$regex": escaped, "$options": "i"}},
            {"organizationOrAuthor": {"$regex": escaped, "$options": "i"}},
            {"description": {"$regex": escaped, "$options": "i"}},
            {"topics": {"$regex": escaped, "$options": "i"}},
        ]
    if publication_type and publication_type != "all":
        filt["publicationType"] = publication_type
    if topic and topic != "all":
        filt["topics"] = topic
    if ingestion_status and ingestion_status != "all":
        filt["ingestionStatus"] = ingestion_status

    docs = list(sources.find(filt).sort([("dateAdded", DESCENDING), ("createdAt", DESCENDING)]))
    all_topics = sorted(t for t in sources.distinct("topics") if t)
    return {
        "sources": [serialize_source(d) for d in docs],
        "total": len(docs),
        "availableTopics": all_topics,
    }


def create_source(payload: Dict[str, Any]) -> Dict[str, Any]:
    clean = _validate_and_normalize_source_payload(payload, partial=False)
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    assert sources is not None

    now = _utcnow()
    source_id = f"src_{uuid.uuid4()}"
    doc: Dict[str, Any] = {
        "sourceId": source_id,
        **clean,
        "description": clean.get("description", ""),
        "publicationDate": clean.get("publicationDate", ""),
        "notes": clean.get("notes", ""),
        "licenseInfo": clean.get("licenseInfo", ""),
        "retrievalDate": clean.get("retrievalDate", ""),
        "reliabilityTier": clean.get("reliabilityTier", "curated"),
        "version": clean.get("version", "1.0"),
        "dateAdded": now,
        "evidenceRole": "manual_reference_only",
        "ingestionStatus": "not_ingested",
        "ingestionError": "",
        "indexedAt": None,
        "chunkCount": 0,
        "contentHash": "",
        "storageName": "",
        "originalFilename": "",
        "mimeType": "",
        "curatedSlug": "",
        "createdAt": now,
        "updatedAt": now,
    }
    sources.insert_one(doc)
    inline_text = str(payload.get("documentText") or "").strip()
    if len(inline_text) >= 20:
        return ingest_source_document_text(source_id, inline_text, str(payload.get("filename") or f"{source_id}.txt"))
    return serialize_source(doc)  # type: ignore[return-value]


def upload_and_ingest_source(
    original_filename: str,
    mime_type: str,
    storage_name: str,
    payload: Dict[str, Any],
    store: Any = None,
) -> Dict[str, Any]:
    if not is_persistence_ready():
        safe_delete_knowledge_file(storage_name)
        raise _persistence_unavailable_error()
    try:
        clean = _validate_and_normalize_source_payload(payload, partial=False)
    except Exception:
        safe_delete_knowledge_file(storage_name)
        raise

    sources = get_collection("sources")
    assert sources is not None
    full_path = resolve_safe_knowledge_path(storage_name)
    raw_bytes = full_path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    duplicate = sources.find_one({"contentHash": content_hash})
    if duplicate:
        safe_delete_knowledge_file(storage_name)
        raise ApiError(
            f'Duplicate knowledge document detected: matches existing source "{duplicate.get("title")}" ({duplicate.get("sourceId")}).',
            status_code=409,
            code="DUPLICATE_SOURCE_CONTENT",
        )

    now = _utcnow()
    source_id = f"src_{uuid.uuid4()}"
    retrieval_date = clean.get("retrievalDate") or _iso(now)
    doc: Dict[str, Any] = {
        "sourceId": source_id,
        **clean,
        "description": clean.get("description", ""),
        "publicationDate": clean.get("publicationDate", ""),
        "notes": clean.get("notes", ""),
        "licenseInfo": clean.get("licenseInfo", ""),
        "reliabilityTier": clean.get("reliabilityTier", "curated"),
        "version": clean.get("version", "1.0"),
        "retrievalDate": retrieval_date,
        "dateAdded": now,
        "status": "processing",
        "ingestionStatus": "processing",
        "ingestionError": "",
        "evidenceRole": "rag_knowledge_source",
        "indexedAt": None,
        "chunkCount": 0,
        "contentHash": content_hash,
        "storageName": storage_name,
        "originalFilename": original_filename,
        "mimeType": mime_type,
        "curatedSlug": "",
        "createdAt": now,
        "updatedAt": now,
    }
    sources.insert_one(doc)

    rag_store = store or get_rag_store()
    chunk_size = int(payload.get("chunkSize") or DEFAULT_CHUNK_SIZE)
    chunk_overlap = int(payload.get("chunkOverlap") or DEFAULT_CHUNK_OVERLAP)
    try:
        rag_result = rag_store.ingest_source_bytes(
            {
                "sourceId": source_id,
                "title": clean["title"],
                "organizationOrAuthor": clean["organizationOrAuthor"],
                "url": clean["url"],
                "publicationType": clean["publicationType"],
                "topics": clean["topics"],
                "licenseInfo": clean.get("licenseInfo", ""),
                "reliabilityTier": clean.get("reliabilityTier", "curated"),
                "retrievalDate": retrieval_date,
                "version": clean.get("version", "1.0"),
            },
            raw_bytes,
            original_filename,
            mime_type,
            chunk_size,
            chunk_overlap,
            True,
        )
        chunks = rag_result.get("chunks") or []
        _persist_source_chunks(source_id, chunks)
        updated = sources.find_one_and_update(
            {"sourceId": source_id},
            {
                "$set": {
                    "status": "indexed",
                    "ingestionStatus": "indexed",
                    "ingestionError": "",
                    "indexedAt": _utcnow(),
                    "chunkCount": rag_result.get("chunkCount") or len(chunks),
                    "contentHash": content_hash or rag_result.get("contentHash") or "",
                    "updatedAt": _utcnow(),
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return {
            "source": serialize_source(updated),
            "ingestion": {
                "chunkCount": rag_result.get("chunkCount"),
                "embeddingModel": rag_result.get("embeddingModel"),
                "embeddingDim": rag_result.get("embeddingDim"),
                "contentHash": rag_result.get("contentHash"),
            },
        }
    except Exception as exc:
        sources.find_one_and_update(
            {"sourceId": source_id},
            {
                "$set": {
                    "status": "failed",
                    "ingestionStatus": "failed",
                    "ingestionError": str(exc) or "Document ingestion failed.",
                    "updatedAt": _utcnow(),
                }
            },
        )
        if isinstance(exc, ApiError):
            raise
        if isinstance(exc, ValueError):
            raise ApiError(str(exc), status_code=400, code="RAG_INGESTION_FAILED") from exc
        raise ApiError(f"RAG ingestion failed: {exc}", status_code=500, code="RAG_INGESTION_FAILED") from exc


def ingest_source_document_text(source_id: str, text: str, filename: str = "reference.txt", store: Any = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    assert sources is not None
    existing = sources.find_one({"sourceId": str(source_id or "").strip()})
    if not existing:
        raise ApiError("Source not found.", status_code=404, code="SOURCE_NOT_FOUND")

    sources.find_one_and_update(
        {"sourceId": existing["sourceId"]},
        {"$set": {"status": "processing", "ingestionStatus": "processing", "ingestionError": "", "updatedAt": _utcnow()}},
    )
    rag_store = store or get_rag_store()
    try:
        rag_result = rag_store.ingest_source_bytes(
            {
                "sourceId": existing["sourceId"],
                "title": existing["title"],
                "organizationOrAuthor": existing["organizationOrAuthor"],
                "url": existing["url"],
                "publicationType": existing["publicationType"],
                "topics": existing.get("topics") or [],
                "licenseInfo": existing.get("licenseInfo") or "",
                "reliabilityTier": existing.get("reliabilityTier") or "curated",
                "retrievalDate": existing.get("retrievalDate") or _iso(_utcnow()),
                "version": existing.get("version") or "1.0",
            },
            text.encode("utf-8"),
            filename,
            "text/plain",
            DEFAULT_CHUNK_SIZE,
            DEFAULT_CHUNK_OVERLAP,
            True,
        )
        chunks = rag_result.get("chunks") or []
        _persist_source_chunks(existing["sourceId"], chunks)
        updated = sources.find_one_and_update(
            {"sourceId": existing["sourceId"]},
            {
                "$set": {
                    "status": "indexed",
                    "ingestionStatus": "indexed",
                    "ingestionError": "",
                    "evidenceRole": "rag_knowledge_source",
                    "indexedAt": _utcnow(),
                    "chunkCount": rag_result.get("chunkCount") or len(chunks),
                    "contentHash": rag_result.get("contentHash") or "",
                    "updatedAt": _utcnow(),
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return serialize_source(updated)  # type: ignore[return-value]
    except Exception as exc:
        sources.find_one_and_update(
            {"sourceId": existing["sourceId"]},
            {
                "$set": {
                    "status": "failed",
                    "ingestionStatus": "failed",
                    "ingestionError": str(exc) or "Text ingestion failed.",
                    "updatedAt": _utcnow(),
                }
            },
        )
        if isinstance(exc, ValueError):
            raise ApiError(str(exc), status_code=400, code="RAG_INGESTION_FAILED") from exc
        raise


def _ingest_curated_entry(slug: str, source_id: Optional[str] = None, store: Any = None) -> Dict[str, Any]:
    manifest = load_curated_corpus_manifest()
    entry = next((m for m in manifest if m["slug"] == slug), None)
    if not entry:
        raise ApiError(f"Curated corpus entry '{slug}' not found.", status_code=404, code="CURATED_NOT_FOUND")
    fpath = KNOWLEDGE_CORPUS_DIR / entry["filename"]
    if not fpath.exists():
        raise ApiError(f"Curated file '{entry['filename']}' missing on disk.", status_code=404, code="CURATED_FILE_MISSING")
    raw_bytes = fpath.read_bytes()
    resolved_id = source_id or entry["slug"]
    meta = {
        "sourceId": resolved_id,
        "title": entry["title"],
        "organizationOrAuthor": entry["organizationOrAuthor"],
        "url": entry["url"],
        "publicationType": entry["publicationType"],
        "topics": entry["topics"],
        "licenseInfo": entry["licenseInfo"],
        "reliabilityTier": entry["reliabilityTier"],
        "retrievalDate": entry["retrievalDate"],
        "version": "1.0",
    }
    rag_store = store or get_rag_store()
    return rag_store.ingest_source_bytes(
        meta,
        raw_bytes,
        entry["filename"],
        "text/html",
        DEFAULT_CHUNK_SIZE,
        DEFAULT_CHUNK_OVERLAP,
        False,
    )


def reprocess_source(source_id: str, options: Dict[str, Any], store: Any = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    assert sources is not None
    doc = sources.find_one({"sourceId": str(source_id or "").strip()})
    if not doc:
        raise ApiError("Source not found.", status_code=404, code="SOURCE_NOT_FOUND")

    sources.find_one_and_update(
        {"sourceId": doc["sourceId"]},
        {"$set": {"status": "processing", "ingestionStatus": "processing", "ingestionError": "", "updatedAt": _utcnow()}},
    )
    rag_store = store or get_rag_store()
    try:
        if doc.get("curatedSlug"):
            rag_result = _ingest_curated_entry(doc["curatedSlug"], doc["sourceId"], store=rag_store)
        elif doc.get("storageName"):
            full_path = resolve_safe_knowledge_path(doc["storageName"])
            if not full_path.exists():
                raise ApiError("Stored knowledge file is missing on disk.", status_code=404, code="KNOWLEDGE_FILE_MISSING")
            buf = full_path.read_bytes()
            chunk_size = int(options.get("chunkSize") or DEFAULT_CHUNK_SIZE)
            chunk_overlap = int(options.get("chunkOverlap") or DEFAULT_CHUNK_OVERLAP)
            rag_result = rag_store.ingest_source_bytes(
                {
                    "sourceId": doc["sourceId"],
                    "title": doc["title"],
                    "organizationOrAuthor": doc["organizationOrAuthor"],
                    "url": doc["url"],
                    "publicationType": doc["publicationType"],
                    "topics": doc.get("topics") or [],
                    "licenseInfo": doc.get("licenseInfo") or "",
                    "reliabilityTier": doc.get("reliabilityTier") or "curated",
                    "retrievalDate": doc.get("retrievalDate") or _iso(_utcnow()),
                    "version": doc.get("version") or "1.0",
                },
                buf,
                doc.get("originalFilename") or doc["storageName"],
                doc.get("mimeType") or "text/plain",
                chunk_size,
                chunk_overlap,
                False,
            )
        else:
            raise ApiError(
                "This reference only has URL metadata and no uploaded/curated document attached to index.",
                status_code=400,
                code="NO_INGESTIBLE_DOCUMENT",
            )
        chunks = rag_result.get("chunks") or []
        _persist_source_chunks(doc["sourceId"], chunks)
        updated = sources.find_one_and_update(
            {"sourceId": doc["sourceId"]},
            {
                "$set": {
                    "status": "indexed",
                    "ingestionStatus": "indexed",
                    "ingestionError": "",
                    "evidenceRole": "rag_knowledge_source",
                    "indexedAt": _utcnow(),
                    "chunkCount": rag_result.get("chunkCount") or len(chunks),
                    "contentHash": rag_result.get("contentHash") or doc.get("contentHash") or "",
                    "updatedAt": _utcnow(),
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return {"source": serialize_source(updated), "chunkCount": updated.get("chunkCount", 0)}
    except Exception as exc:
        sources.find_one_and_update(
            {"sourceId": doc["sourceId"]},
            {
                "$set": {
                    "status": "failed",
                    "ingestionStatus": "failed",
                    "ingestionError": str(exc) or "Reprocessing failed.",
                    "updatedAt": _utcnow(),
                }
            },
        )
        if isinstance(exc, ApiError):
            raise
        raise ApiError(str(exc) or "Reprocessing failed.", status_code=400 if isinstance(exc, ValueError) else 500) from exc


def get_source_chunks(source_id: str, store: Any = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    chunk_col = get_collection("sourcechunks")
    assert sources is not None
    doc = sources.find_one({"sourceId": str(source_id or "").strip()})
    if not doc:
        raise ApiError("Source not found.", status_code=404, code="SOURCE_NOT_FOUND")
    chunks: List[Dict[str, Any]] = []
    if chunk_col is not None:
        raw_chunks = list(chunk_col.find({"sourceId": doc["sourceId"]}).sort("chunkIndex", ASCENDING))
        chunks = [_strip_mongo_id(c) for c in raw_chunks if c]  # type: ignore[misc]
        for ch in chunks:
            for dt_field in ("createdAt", "updatedAt"):
                if dt_field in ch:
                    ch[dt_field] = _iso(ch[dt_field])
    if not chunks and doc.get("ingestionStatus") == "indexed":
        try:
            rag_store = store or get_rag_store()
            chunks = rag_store.get_source_chunks(doc["sourceId"])
        except Exception:
            pass
    return {
        "source": serialize_source(doc),
        "chunkCount": len(chunks),
        "chunks": chunks,
    }


def update_source(source_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    clean = _validate_and_normalize_source_payload(payload, partial=True)
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    assert sources is not None
    clean["updatedAt"] = _utcnow()
    doc = sources.find_one_and_update(
        {"sourceId": str(source_id or "").strip()},
        {"$set": clean},
        return_document=ReturnDocument.AFTER,
    )
    if not doc:
        raise ApiError("Source not found.", status_code=404, code="SOURCE_NOT_FOUND")
    return serialize_source(doc)  # type: ignore[return-value]


def delete_source(source_id: str, store: Any = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    chunk_col = get_collection("sourcechunks")
    assert sources is not None
    doc = sources.find_one_and_delete({"sourceId": str(source_id or "").strip()})
    if not doc:
        raise ApiError("Source not found.", status_code=404, code="SOURCE_NOT_FOUND")
    if doc.get("storageName"):
        safe_delete_knowledge_file(doc["storageName"])
    if chunk_col is not None:
        chunk_col.delete_many({"sourceId": doc["sourceId"]})
    rag_removal = None
    if doc.get("ingestionStatus") == "indexed" or (doc.get("chunkCount") or 0) > 0 or store is not None:
        try:
            rag_store = store or get_rag_store()
            rag_removal = rag_store.remove_source(doc["sourceId"])
        except Exception as exc:
            rag_removal = {"warning": str(exc)}
    return {"deleted": True, "sourceId": doc["sourceId"], "ragRemoval": rag_removal}


def retrieve_evidence(payload: Dict[str, Any], store: Any = None) -> Dict[str, Any]:
    query = str(payload.get("query") or "").strip()
    if len(query) < 2:
        raise ApiError("Search query must be at least 2 characters.", status_code=400, code="INVALID_RETRIEVAL_QUERY")
    raw_top_k = payload.get("topK", 5)
    try:
        top_k_num = float(raw_top_k)
    except (TypeError, ValueError) as exc:
        raise ApiError("topK must be an integer between 1 and 20.", status_code=400, code="INVALID_TOP_K") from exc
    if not math.isfinite(top_k_num) or top_k_num < 1 or top_k_num > 20:
        raise ApiError("topK must be an integer between 1 and 20.", status_code=400, code="INVALID_TOP_K")
    mode = str(payload.get("mode") or "vector").strip().lower()
    if mode not in ("vector", "keyword", "hybrid"):
        raise ApiError("mode must be one of vector, keyword, or hybrid.", status_code=400, code="INVALID_RETRIEVAL_MODE")
    source_id = str(payload.get("sourceId")).strip() if payload.get("sourceId") else None
    topic = str(payload.get("topic")).strip() if payload.get("topic") and payload.get("topic") != "all" else None
    min_score = float(payload["minScore"]) if payload.get("minScore") is not None else None
    rag_store = store or get_rag_store()
    try:
        return rag_store.retrieve(query, int(top_k_num), mode, source_id, topic, min_score)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400, code="RAG_RETRIEVAL_ERROR") from exc


def get_knowledge_index_status(store: Any = None) -> Dict[str, Any]:
    try:
        rag_store = store or get_rag_store()
        return {"available": True, **rag_store.get_status()}
    except Exception as exc:
        return {"available": False, "status": "unavailable", "message": str(exc)}


def rebuild_knowledge_index_from_db(store: Any = None) -> Dict[str, Any]:
    rag_store = store or get_rag_store()
    chunk_col = get_collection("sourcechunks")
    if not is_persistence_ready() or chunk_col is None:
        return rag_store.rebuild_from_chunks(None)
    raw_chunks = list(chunk_col.find({}).sort([("sourceId", ASCENDING), ("chunkIndex", ASCENDING)]))
    chunks = [_strip_mongo_id(c) for c in raw_chunks if c]
    return rag_store.rebuild_from_chunks(chunks)


def fetch_curated_manifest() -> Dict[str, Any]:
    manifest = load_curated_corpus_manifest()
    enriched = [{**entry, "fileExists": (KNOWLEDGE_CORPUS_DIR / entry["filename"]).exists()} for entry in manifest]
    return {"sources": enriched}


def seed_curated_knowledge_corpus(store: Any = None) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()
    sources = get_collection("sources")
    assert sources is not None
    curated_list = fetch_curated_manifest().get("sources") or []
    results = []
    rag_store = store or get_rag_store()

    for entry in curated_list:
        or_clauses: List[Dict[str, Any]] = [{"curatedSlug": entry["slug"]}]
        if entry.get("contentHash"):
            or_clauses.append({"contentHash": entry["contentHash"]})
        existing = sources.find_one({"$or": or_clauses})
        source_id = existing["sourceId"] if existing else entry["slug"]
        if not existing:
            now = _utcnow()
            sources.insert_one(
                {
                    "sourceId": source_id,
                    "title": entry["title"],
                    "organizationOrAuthor": entry["organizationOrAuthor"],
                    "url": entry["url"],
                    "publicationType": entry.get("publicationType") or "reference_manual",
                    "topics": entry.get("topics") or [],
                    "description": f"Authoritative NLM MedlinePlus medical test overview for {entry['title']}.",
                    "publicationDate": "",
                    "notes": "",
                    "retrievalDate": entry.get("retrievalDate") or "",
                    "version": "1.0",
                    "licenseInfo": entry.get("licenseInfo") or "",
                    "reliabilityTier": entry.get("reliabilityTier") or "authoritative_public_health",
                    "status": "processing",
                    "ingestionStatus": "processing",
                    "ingestionError": "",
                    "evidenceRole": "rag_knowledge_source",
                    "curatedSlug": entry["slug"],
                    "storageName": "",
                    "originalFilename": entry["filename"],
                    "mimeType": "text/html",
                    "contentHash": entry.get("contentHash") or "",
                    "chunkCount": 0,
                    "indexedAt": None,
                    "dateAdded": now,
                    "createdAt": now,
                    "updatedAt": now,
                }
            )
        try:
            rag_result = _ingest_curated_entry(entry["slug"], source_id, store=rag_store)
            chunks = rag_result.get("chunks") or []
            _persist_source_chunks(source_id, chunks)
            sources.find_one_and_update(
                {"sourceId": source_id},
                {
                    "$set": {
                        "status": "indexed",
                        "ingestionStatus": "indexed",
                        "ingestionError": "",
                        "indexedAt": _utcnow(),
                        "chunkCount": rag_result.get("chunkCount") or len(chunks),
                        "contentHash": rag_result.get("contentHash") or entry.get("contentHash") or "",
                        "evidenceRole": "rag_knowledge_source",
                        "updatedAt": _utcnow(),
                    }
                },
            )
            results.append({"slug": entry["slug"], "sourceId": source_id, "status": "indexed", "chunkCount": rag_result.get("chunkCount")})
        except Exception as exc:
            sources.find_one_and_update(
                {"sourceId": source_id},
                {"$set": {"status": "failed", "ingestionStatus": "failed", "ingestionError": str(exc), "updatedAt": _utcnow()}},
            )
            results.append({"slug": entry["slug"], "sourceId": source_id, "status": "failed", "error": str(exc)})
    return {"seededCount": sum(1 for r in results if r["status"] == "indexed"), "results": results}


def fetch_rag_evaluation() -> Dict[str, Any]:
    if not EVAL_JSON_PATH.exists():
        raise ApiError("Stage 6 retrieval evaluation report not generated yet.", status_code=404, code="RAG_EVAL_NOT_FOUND")
    return json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))


def run_rag_evaluation_sync() -> Dict[str, Any]:
    return run_retrieval_evaluation(None, True)
