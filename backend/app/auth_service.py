from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from pymongo.errors import DuplicateKeyError

from . import config
from .api_errors import ApiError
from .db import get_collection, is_persistence_ready

VALID_ROLES = ("user", "researcher", "admin")
PRIVILEGED_ROLES = ("researcher", "admin")

_password_hash = PasswordHash.recommended()
_bearer_scheme = HTTPBearer(auto_error=False)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(val: Any) -> Any:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
        return val.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return val


def _jwt_secret() -> str:
    env_val = os.getenv("JWT_SECRET_KEY", "").strip()
    return env_val if env_val else config.JWT_SECRET_KEY


def _jwt_algorithm() -> str:
    return (os.getenv("JWT_ALGORITHM") or config.JWT_ALGORITHM or "HS256").strip()


def _jwt_expire_minutes() -> int:
    raw = os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES")
    if raw is not None:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(1, int(config.JWT_ACCESS_TOKEN_EXPIRE_MINUTES))


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    if not plain_password or not hashed_password:
        return False
    try:
        return _password_hash.verify(plain_password, hashed_password)
    except Exception:
        return False


def create_access_token(
    user_id: str,
    email: str,
    role: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    now = _utcnow()
    expire = now + (expires_delta if expires_delta is not None else timedelta(minutes=_jwt_expire_minutes()))
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=_jwt_algorithm())


def decode_access_token(token: str) -> Dict[str, Any]:
    try:
        return jwt.decode(token, _jwt_secret(), algorithms=[_jwt_algorithm()])
    except jwt.ExpiredSignatureError as exc:
        raise ApiError("Authentication token has expired.", status_code=401, code="TOKEN_EXPIRED") from exc
    except jwt.PyJWTError as exc:
        raise ApiError("Invalid authentication token.", status_code=401, code="INVALID_TOKEN") from exc


def serialize_user(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not doc:
        return None
    return {
        "id": doc.get("id"),
        "name": doc.get("name"),
        "email": doc.get("email"),
        "role": doc.get("role") or "user",
        "isActive": bool(doc.get("isActive", True)),
        "createdAt": _iso(doc.get("createdAt")),
    }


def _persistence_unavailable_error() -> ApiError:
    return ApiError(
        "Database persistence is unavailable. Configure and start MongoDB to authenticate users.",
        status_code=503,
        code="PERSISTENCE_UNAVAILABLE",
    )


def register_user(name: str, email: str, password: str) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()

    clean_name = str(name or "").strip()
    clean_email = str(email or "").strip().lower()
    raw_password = str(password or "")

    if len(clean_name) < 2 or len(clean_name) > 120:
        raise ApiError("Name must be between 2 and 120 characters.", status_code=400, code="INVALID_NAME")
    if not clean_email or len(clean_email) > 254 or not _EMAIL_RE.match(clean_email):
        raise ApiError("Please provide a valid email address.", status_code=400, code="INVALID_EMAIL")
    if len(raw_password) < 8:
        raise ApiError("Password must be at least 8 characters long.", status_code=400, code="WEAK_PASSWORD")

    users = get_collection("users")
    assert users is not None

    if users.find_one({"email": clean_email}):
        raise ApiError("An account with this email already exists.", status_code=409, code="EMAIL_ALREADY_EXISTS")

    user_id = f"usr_{uuid.uuid4()}"
    doc: Dict[str, Any] = {
        "id": user_id,
        "name": clean_name,
        "email": clean_email,
        "passwordHash": hash_password(raw_password),
        "role": "user",
        "createdAt": _utcnow(),
        "isActive": True,
    }
    try:
        users.insert_one(doc)
    except DuplicateKeyError as exc:
        raise ApiError("An account with this email already exists.", status_code=409, code="EMAIL_ALREADY_EXISTS") from exc

    token = create_access_token(user_id=user_id, email=clean_email, role="user")
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_user(doc),
    }


def login_user(email: str, password: str) -> Dict[str, Any]:
    if not is_persistence_ready():
        raise _persistence_unavailable_error()

    clean_email = str(email or "").strip().lower()
    raw_password = str(password or "")
    if not clean_email or not raw_password:
        raise ApiError("Invalid email or password.", status_code=401, code="INVALID_CREDENTIALS")

    users = get_collection("users")
    assert users is not None

    doc = users.find_one({"email": clean_email})
    if not doc or not verify_password(raw_password, str(doc.get("passwordHash") or "")):
        raise ApiError("Invalid email or password.", status_code=401, code="INVALID_CREDENTIALS")
    if not doc.get("isActive", True):
        raise ApiError("This account is inactive.", status_code=403, code="ACCOUNT_INACTIVE")

    role = str(doc.get("role") or "user")
    token = create_access_token(user_id=str(doc["id"]), email=str(doc["email"]), role=role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_user(doc),
    }


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Dict[str, Any]:
    if credentials is None or (credentials.scheme or "").lower() != "bearer" or not credentials.credentials:
        raise ApiError("Authentication required.", status_code=401, code="UNAUTHORIZED")

    payload = decode_access_token(credentials.credentials)
    user_id = payload.get("sub")
    if not user_id:
        raise ApiError("Invalid authentication token.", status_code=401, code="INVALID_TOKEN")

    if not is_persistence_ready():
        raise _persistence_unavailable_error()

    users = get_collection("users")
    assert users is not None
    doc = users.find_one({"id": str(user_id)})
    if not doc or not doc.get("isActive", True):
        raise ApiError("User account not found or inactive.", status_code=401, code="UNAUTHORIZED")

    return serialize_user(doc)  # type: ignore[return-value]


def require_roles(*allowed_roles: str) -> Callable[..., Dict[str, Any]]:
    allowed = set(allowed_roles)

    def _checker(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if current_user.get("role") not in allowed:
            raise ApiError(
                "You do not have permission to perform this action.",
                status_code=403,
                code="FORBIDDEN",
            )
        return current_user

    return _checker


def assert_report_access(current_user: Dict[str, Any], report_doc: Dict[str, Any]) -> None:
    role = current_user.get("role") or "user"
    owner_id = report_doc.get("ownerId")
    if role == "admin":
        return
    if not owner_id:
        # Legacy reports without ownerId are visible only to researcher/admin
        if role == "researcher":
            return
        raise ApiError("You do not have access to this report.", status_code=403, code="FORBIDDEN")
    if owner_id != current_user.get("id"):
        raise ApiError("You do not have access to this report.", status_code=403, code="FORBIDDEN")
