from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Dict, List

from . import config
from .api_errors import ApiError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_KNOWLEDGE_BYTES = 15 * 1024 * 1024  # 15 MB

ALLOWED_MIME_TO_TYPE: Dict[str, Dict[str, object]] = {
    "application/pdf": {"fileType": "pdf", "extensions": [".pdf"], "canonicalExt": ".pdf"},
    "image/png": {"fileType": "png", "extensions": [".png"], "canonicalExt": ".png"},
    "image/jpeg": {"fileType": "jpeg", "extensions": [".jpg", ".jpeg"], "canonicalExt": ".jpg"},
}

KNOWLEDGE_MIME_TO_EXT: Dict[str, Dict[str, object]] = {
    "application/pdf": {"extensions": [".pdf"], "canonicalExt": ".pdf"},
    "text/plain": {"extensions": [".txt", ".md"], "canonicalExt": ".txt"},
    "text/markdown": {"extensions": [".md", ".txt"], "canonicalExt": ".md"},
    "text/html": {"extensions": [".html", ".htm"], "canonicalExt": ".html"},
}

_UNSAFE_FILENAME_CHARS = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')


def get_uploads_directory() -> Path:
    raw = os.getenv("UPLOADS_DIR")
    return Path(raw).resolve() if raw else config.UPLOADS_DIR.resolve()


def ensure_uploads_directory() -> Path:
    directory = get_uploads_directory()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_knowledge_files_directory() -> Path:
    raw = os.getenv("KNOWLEDGE_FILES_DIR")
    return Path(raw).resolve() if raw else config.KNOWLEDGE_FILES_DIR.resolve()


def ensure_knowledge_files_directory() -> Path:
    directory = get_knowledge_files_directory()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def sanitize_display_filename(originalname: str) -> str:
    base = Path(str(originalname or "report").replace("\\", "/")).name
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", base).strip()
    return (cleaned[:200] or "report")


def is_allowed_extension_for_mime(originalname: str, mime_type: str) -> bool:
    rule = ALLOWED_MIME_TO_TYPE.get(mime_type)
    if not rule:
        return False
    ext = Path(str(originalname or "")).suffix.lower()
    extensions: List[str] = rule["extensions"]  # type: ignore[assignment]
    return ext in extensions


def build_safe_storage_name(mime_type: str) -> str:
    rule = ALLOWED_MIME_TO_TYPE.get(mime_type)
    if not rule:
        raise ApiError("Unsupported file MIME type.", status_code=400, code="INVALID_FILE_TYPE")
    return f"{uuid.uuid4()}{rule['canonicalExt']}"


def verify_magic_bytes(data: bytes, mime_type: str) -> bool:
    if len(data) < 4:
        return False
    if mime_type == "application/pdf":
        return len(data) >= 5 and data[:5] == b"%PDF-"
    if mime_type == "image/png":
        return len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n"
    if mime_type == "image/jpeg":
        return data[:3] == b"\xff\xd8\xff"
    return False


def verify_file_magic_bytes(file_path: Path, mime_type: str) -> bool:
    try:
        with open(file_path, "rb") as fh:
            header = fh.read(8)
        return verify_magic_bytes(header, mime_type)
    except OSError:
        return False


def _resolve_safe_path(base_dir: Path, storage_name: str, label: str = "storage") -> Path:
    raw = str(storage_name or "")
    safe_name = Path(raw.replace("\\", "/")).name
    if not safe_name or safe_name != raw or ".." in safe_name or "/" in raw or "\\" in raw:
        raise ApiError(f"Invalid {label} reference.", status_code=400, code="INVALID_STORAGE_KEY")
    base_resolved = base_dir.resolve()
    resolved = (base_resolved / safe_name).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ApiError("Path traversal rejected.", status_code=400, code="INVALID_STORAGE_KEY") from exc
    return resolved


def resolve_safe_stored_path(storage_name: str) -> Path:
    return _resolve_safe_path(get_uploads_directory(), storage_name, "storage")


def safe_delete_stored_file(storage_name: str) -> bool:
    if not storage_name:
        return False
    try:
        target = resolve_safe_stored_path(storage_name)
        if target.exists() and target.is_file():
            target.unlink()
            return True
        return False
    except Exception:
        return False


def is_allowed_knowledge_extension(originalname: str, mime_type: str) -> bool:
    rule = KNOWLEDGE_MIME_TO_EXT.get(mime_type)
    if not rule:
        return False
    ext = Path(str(originalname or "")).suffix.lower()
    extensions: List[str] = rule["extensions"]  # type: ignore[assignment]
    return ext in extensions


def build_safe_knowledge_storage_name(mime_type: str, originalname: str = "") -> str:
    rule = KNOWLEDGE_MIME_TO_EXT.get(mime_type)
    if not rule:
        raise ApiError(
            "Unsupported knowledge document type. Allowed: PDF, TXT, MD, HTML.",
            status_code=400,
            code="INVALID_KNOWLEDGE_FILE_TYPE",
        )
    ext = Path(str(originalname or "")).suffix.lower()
    extensions: List[str] = rule["extensions"]  # type: ignore[assignment]
    chosen_ext = ext if ext in extensions else str(rule["canonicalExt"])
    return f"{uuid.uuid4()}{chosen_ext}"


def verify_knowledge_signature(data: bytes, mime_type: str) -> bool:
    if mime_type == "application/pdf":
        return verify_magic_bytes(data, "application/pdf")
    if mime_type not in KNOWLEDGE_MIME_TO_EXT:
        return False
    return len(data) > 0


def resolve_safe_knowledge_path(storage_name: str) -> Path:
    return _resolve_safe_path(get_knowledge_files_directory(), storage_name, "knowledge storage")


def safe_delete_knowledge_file(storage_name: str) -> bool:
    if not storage_name:
        return False
    try:
        target = resolve_safe_knowledge_path(storage_name)
        if target.exists() and target.is_file():
            target.unlink()
            return True
        return False
    except Exception:
        return False
