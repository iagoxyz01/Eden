"""FastAPI application. ``uvicorn spriteforge.api.app:app`` serves the API and the studio."""

from __future__ import annotations

import mimetypes
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from spriteforge import __version__
from spriteforge.api.v1 import (
    routes_anatomy,
    routes_characters,
    routes_generate,
    routes_jobs,
    routes_learning,
    routes_library,
    routes_models,
)
from spriteforge.backends.base import BackendUnavailable
from spriteforge.config import Settings
from spriteforge.engine import SpriteForge
from spriteforge.intelligence.canon import Canon, Locked
from spriteforge.intelligence.web import SearchFailed
from spriteforge.jobs.queue import LocalJobQueue, QueueFull
from spriteforge.jobs.worker import make_handler
from spriteforge.learning.lab import LearningLab
from spriteforge.licenses import LicenseError
from spriteforge.observability import METRICS, correlation
from spriteforge.production import NotApproved, Production
from spriteforge.storage.artifacts import NotFound

STATIC = Path(__file__).parent / "static"
# Windows takes these from its registry, where they may be missing or wrong.
for _kind, _ending in (("image/webp", ".webp"), ("text/javascript", ".js"), ("text/css", ".css")):
    mimetypes.add_type(_kind, _ending)
ERRORS: list[tuple[type[Exception], int]] = [
    (NotFound, 404), (FileExistsError, 409), (LicenseError, 403), (BackendUnavailable, 503),
    (QueueFull, 429), (Locked, 409), (NotApproved, 409), (ValueError, 422), (KeyError, 422),
    (SearchFailed, 502),
]


def create_app(settings: Settings | None = None, canon: Canon | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Created here, not at import time, so importing the module has no side effects.
        forge = SpriteForge(settings)
        app.state.forge = forge
        app.state.factory = Production(forge, canon)
        app.state.queue = LocalJobQueue(
            forge.workspace.root / "jobs", make_handler(forge, app.state.factory))
        lab = LearningLab(forge.workspace.root)
        app.state.learning = lab
        app.state.queue.on_asset = lab.generated
        try:
            yield
        finally:
            lab.close()
            app.state.queue.close()

    app = FastAPI(title="SpriteForge AI", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def local_origins_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Stop other websites open in the browser from writing to this local server."""
        origin = request.headers.get("origin")
        foreign = origin and origin.split("://", 1)[-1] != request.headers.get("host")
        if foreign and request.method not in ("GET", "HEAD"):
            return JSONResponse({"detail": "cross-origin requests are refused"}, 403)
        size = request.headers.get("content-length", "0")
        packages = request.url.path.endswith(("/assets/import", "/library"))
        limit = Settings.max_upload_bytes * (20 if packages else 2)
        if not size.isdigit() or int(size) > limit:
            return JSONResponse({"detail": "request body is too large"}, 413)
        ident = request.headers.get("x-correlation-id", "")[:64]
        if not re.fullmatch(r"[\w.-]+", ident):
            ident = uuid.uuid4().hex[:16]
        correlation.set(ident)
        started = time.perf_counter()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", "static")
        METRICS.count("spriteforge_http_requests_total", route=route, status=str(response.status_code))
        METRICS.observe("spriteforge_http_seconds", time.perf_counter() - started, route=route)
        response.headers["X-Correlation-ID"] = ident
        return response

    def translate(code: int) -> Callable[[Request, Exception], Response]:
        def handler(_: Request, error: Exception) -> Response:
            text = str(error.args[0]) if error.args else type(error).__name__
            return JSONResponse({"detail": text}, code)

        return handler

    for kind, code in ERRORS:
        app.add_exception_handler(kind, translate(code))
    for module in (routes_models, routes_jobs, routes_generate):
        app.include_router(module.router, prefix="/api/v1")
    # The public API. Older routes answer there too, except where the character API replaces them.
    app.include_router(routes_characters.router, prefix="/v1")
    app.include_router(routes_anatomy.router, prefix="/v1")
    app.include_router(routes_library.router, prefix="/v1")
    app.include_router(routes_learning.router, prefix="/v1")
    for module in (routes_models, routes_jobs, routes_generate):
        app.include_router(module.router, prefix="/v1", include_in_schema=False)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def studio() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
