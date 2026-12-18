from __future__ import annotations

from typing import Optional


class ApiError(Exception):
    """Structured error mirroring Express { message, code } API responses."""

    def __init__(self, message: str, status_code: int = 400, code: Optional[str] = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
