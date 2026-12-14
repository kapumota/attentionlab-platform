from __future__ import annotations

import os

from fastapi import APIRouter

from app.schemas import HealthResponse
from app.version import APP_VERSION

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        mode="docker-space" if os.getenv("SPACE_ID") else "local",
    )
