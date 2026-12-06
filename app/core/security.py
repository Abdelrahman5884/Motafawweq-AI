"""Constant-time shared-secret verification for internal backend-to-AI calls."""

from __future__ import annotations

import hmac

from fastapi import Depends, Header, HTTPException, status

from app.core.config import Settings, get_settings


def verify_internal_secret(
    x_ai_internal_secret: str | None = Header(default=None, alias="X-AI-Internal-Secret"),
    settings: Settings = Depends(get_settings),
) -> None:
    expected = (settings.ai_internal_secret or "").strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI internal authentication secret is not configured.",
        )

    if not x_ai_internal_secret or not hmac.compare_digest(x_ai_internal_secret, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized AI internal request.",
        )
