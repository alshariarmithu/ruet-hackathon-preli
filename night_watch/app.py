"""Starlette ASGI application exposing GET /health and POST /decide."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .engine import NightWatchEngine
from .rule_compiler import RuleCompiler

logger = logging.getLogger("night_watch")


def create_app(compiler: RuleCompiler | None = None) -> Starlette:
    """Create a configured Night Watch Starlette ASGI app."""
    engine = NightWatchEngine(compiler=compiler)

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"}, status_code=200)

    async def decide(request: Request) -> JSONResponse:
        try:
            raw_body = await request.body()
            status, body = await engine.handle_raw_decide(raw_body)
        except Exception:
            # Safety net: always answer with JSON instead of Starlette's plain-text 500.
            logger.exception("Unhandled error in /decide")
            status, body = 500, {"error": "INTERNAL_ERROR"}
        return JSONResponse(body, status_code=status)

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            engine.close()

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/decide", decide, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
    app.state.engine = engine
    return app


app = create_app()
