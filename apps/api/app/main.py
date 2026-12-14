from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.http_limits import RequestBodyLimit, RequestRateLimit
from app.routers import capacity, health, llm
from app.version import APP_VERSION

ROUTERS = [health.router, capacity.router, llm.router]


def create_app() -> FastAPI:
    application = FastAPI(
        title="Attention AI Lab API",
        version=APP_VERSION,
        description=(
            "Planificador de capacidad de inferencia (pesos y KV cache frente a VRAM) y estimador lógico del artículo."
        ),
    )
    @application.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, error: RequestValidationError) -> JSONResponse:
        # Excluir el valor original: puede contener NaN, Infinity o un cuerpo enorme.
        detail = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    application.add_middleware(RequestBodyLimit)
    application.add_middleware(RequestRateLimit)
    # El frontend de producción y el proxy Vite usan el mismo origen.
    origins = [value.strip() for value in os.getenv("ATTENTIONLAB_CORS_ORIGINS", "").split(",") if value.strip()]
    if "*" in origins:
        raise ValueError("ATTENTIONLAB_CORS_ORIGINS requiere orígenes explícitos")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    for router in ROUTERS:
        application.include_router(router, prefix="/api")

    static_dir = Path(os.getenv("ATTENTIONLAB_STATIC_DIR", "static"))
    if (static_dir / "index.html").is_file():
        application.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    else:
        @application.get("/")
        def root() -> dict[str, str]:
            return {
                "name": "Attention AI Lab",
                "version": APP_VERSION,
                "message": "API activa. Compila el frontend para servir la app estática.",
                "docs": "/docs",
                "health": "/api/health",
            }

    return application


app = create_app()
