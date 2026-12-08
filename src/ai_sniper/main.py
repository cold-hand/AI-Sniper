"""FastAPI application factory and module entry point."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai_sniper.application import UnknownMethodError
from ai_sniper.domain.layer1 import InsufficientTextError
from ai_sniper.infrastructure import Container, Settings
from ai_sniper.infrastructure.ollama import OllamaError
from ai_sniper.presentation.http.routes import ensemble_router, layer1_router, layer2_router


def create_app(settings: Settings | None = None, *, container: Container | None = None) -> FastAPI:
    """Build the FastAPI app with its composition root (IoC container)."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        state = application.state.container
        if not state.built:
            state.build()
        yield

    app = FastAPI(title="AI-Sniper", version="0.1.0", lifespan=lifespan)
    app.state.container = container or Container(settings or Settings.from_env())
    # CORS: the scoring API is meant to be reachable cross-origin from the
    # browser UI (e.g. vite dev on localhost scoring against a rented GPU box).
    # CORS_ORIGINS is a comma list; default "*" for dev deployments.
    cors_origins = [origin.strip() for origin in os.environ.get("CORS_ORIGINS", "*").split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(layer1_router, prefix="/layer1", tags=["layer-1"])
    app.include_router(layer2_router, prefix="/layer2", tags=["layer-2"])
    app.include_router(ensemble_router, prefix="/ensemble", tags=["ensemble"])
    app.add_exception_handler(InsufficientTextError, _text_error_handler)
    app.add_exception_handler(UnknownMethodError, _unknown_method_handler)
    app.add_exception_handler(OllamaError, _ollama_error_handler)
    return app


def _text_error_handler(_request, exc: InsufficientTextError):
    return _json_error(422, str(exc))


def _unknown_method_handler(_request, exc: UnknownMethodError):
    return _json_error(400, str(exc))


def _ollama_error_handler(_request, exc: OllamaError):
    return _json_error(502, str(exc))


def _json_error(status: int, detail: str):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=status, content={"detail": detail})


# Default ASGI entry point: `uvicorn ai_sniper.main:app`
app = create_app(Settings.from_env())
