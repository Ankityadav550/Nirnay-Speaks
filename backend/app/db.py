from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from . import config

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_client: Optional[MongoClient] = None
_db: Optional[Database] = None

_db_state: Dict[str, Any] = {
    "configured": False,
    "connected": False,
    "state": "unconfigured",
    "lastError": None,
}


def _extract_db_name(uri: str) -> str:
    parsed = urlparse(uri)
    path = (parsed.path or "").lstrip("/")
    if path:
        return path.split("/")[0]
    return "nidaan_speaks"


def _ensure_indexes(db: Database) -> None:
    """Create indexes mirroring the original Mongoose schemas."""
    try:
        reports = db["reports"]
        reports.create_index([("reportId", ASCENDING)], unique=True)
        reports.create_index([("processingStatus", ASCENDING)])
        reports.create_index([("uploadTimestamp", DESCENDING)])
        reports.create_index([("ownerId", ASCENDING)])

        interps = db["interpretations"]
        interps.create_index([("interpretationId", ASCENDING)], unique=True)
        interps.create_index([("reportId", ASCENDING)])
        interps.create_index([("ownerId", ASCENDING)])
        interps.create_index([("labDataVersion", ASCENDING)])
        interps.create_index([("overallStatus", ASCENDING)])
        interps.create_index([("isStale", ASCENDING)])
        interps.create_index([("generatedAt", DESCENDING)])
        interps.create_index([("reportId", ASCENDING), ("generatedAt", DESCENDING)])

        users = db["users"]
        users.create_index([("id", ASCENDING)], unique=True)
        users.create_index([("email", ASCENDING)], unique=True)

        sources = db["sources"]
        sources.create_index([("sourceId", ASCENDING)], unique=True)
        sources.create_index([("publicationType", ASCENDING)])
        sources.create_index([("dateAdded", DESCENDING)])
        sources.create_index([("status", ASCENDING)])
        sources.create_index([("ingestionStatus", ASCENDING)])
        sources.create_index([("contentHash", ASCENDING)])

        chunks = db["sourcechunks"]
        chunks.create_index([("chunkId", ASCENDING)], unique=True)
        chunks.create_index([("sourceId", ASCENDING)])
        chunks.create_index([("sourceId", ASCENDING), ("chunkIndex", ASCENDING)])

        claims = db["claimevaluations"]
        claims.create_index([("experimentId", ASCENDING)])
        claims.create_index([("caseId", ASCENDING)])
        claims.create_index([("reportId", ASCENDING)])
        claims.create_index([("interpretationId", ASCENDING)])
        claims.create_index([("claimId", ASCENDING)])
        claims.create_index([("supportStatus", ASCENDING)])
        claims.create_index([("citationAuditStatus", ASCENDING)])
        claims.create_index([("humanReviewStatus", ASCENDING)])
        claims.create_index([("auditedAt", DESCENDING)])
        claims.create_index([("experimentId", ASCENDING), ("caseId", ASCENDING), ("claimId", ASCENDING)])
        claims.create_index([("reportId", ASCENDING), ("interpretationId", ASCENDING), ("claimId", ASCENDING)])
    except Exception as exc:
        logger.warning("Failed to ensure MongoDB indexes: %s", exc)


def connect_database(uri: Optional[str] = None) -> Dict[str, Any]:
    global _client, _db
    resolved_uri = (uri if uri is not None else os.getenv("MONGODB_URI", config.MONGODB_URI) or "").strip()

    with _lock:
        if not resolved_uri:
            _client = None
            _db = None
            _db_state.update(
                configured=False,
                connected=False,
                state="unconfigured",
                lastError="MONGODB_URI is not configured.",
            )
            return get_persistence_status()

        _db_state["configured"] = True
        _db_state["state"] = "connecting"

        try:
            client = MongoClient(
                resolved_uri,
                serverSelectionTimeoutMS=4000,
                connectTimeoutMS=4000,
            )
            client.admin.command("ping")
            db_name = _extract_db_name(resolved_uri)
            db = client[db_name]
            _ensure_indexes(db)
            _client = client
            _db = db
            _db_state.update(connected=True, state="connected", lastError=None)
            logger.info("MongoDB connected (%s)", db_name)
        except Exception as exc:
            _client = None
            _db = None
            _db_state.update(
                connected=False,
                state="unavailable",
                lastError=str(exc) or "Unable to reach MongoDB server.",
            )
            logger.warning("MongoDB connection unavailable: %s", _db_state["lastError"])

    return get_persistence_status()


def disconnect_database() -> None:
    global _client, _db
    with _lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:
                pass
        _client = None
        _db = None
        _db_state["connected"] = False
        _db_state["state"] = "disconnected" if _db_state["configured"] else "unconfigured"


def is_persistence_ready() -> bool:
    return _db is not None and bool(_db_state.get("connected"))


def get_database() -> Optional[Database]:
    if not is_persistence_ready():
        return None
    return _db


def get_collection(name: str):
    db = get_database()
    if db is None:
        return None
    return db[name]


def get_persistence_status() -> Dict[str, Any]:
    configured = bool(_db_state["configured"] or os.getenv("MONGODB_URI", config.MONGODB_URI))
    ready = is_persistence_ready()
    if ready:
        message = "MongoDB persistence connected"
    elif configured:
        message = f"MongoDB unavailable ({_db_state.get('lastError') or 'check mongod service'})"
    else:
        message = "MONGODB_URI is not configured in backend/.env"
    return {
        "configured": configured,
        "connected": ready,
        "state": "connected" if ready else _db_state.get("state", "unconfigured"),
        "message": message,
    }


def set_test_database(db: Any) -> None:
    """Inject a test/in-memory database handle (used by pytest fixtures)."""
    global _db
    with _lock:
        if db is None:
            _db = None
            _db_state.update(connected=False, state="unavailable", lastError="test disconnect")
        else:
            _db = db
            _db_state.update(configured=True, connected=True, state="connected", lastError=None)


def ping_safe() -> bool:
    if _client is None:
        return False
    try:
        _client.admin.command("ping")
        return True
    except PyMongoError:
        return False
