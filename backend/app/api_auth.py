from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from .auth_service import get_current_user, login_user, register_user

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register")
async def auth_register(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    result = await run_in_threadpool(
        register_user,
        str(body.get("name") or ""),
        str(body.get("email") or ""),
        str(body.get("password") or ""),
    )
    return JSONResponse(status_code=201, content=result)


@router.post("/login")
async def auth_login(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    return await run_in_threadpool(
        login_user,
        str(body.get("email") or ""),
        str(body.get("password") or ""),
    )


@router.get("/me")
def auth_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": current_user}
