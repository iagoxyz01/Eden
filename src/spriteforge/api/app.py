"""FastAPI application. ``uvicorn spriteforge.api.app:app`` serves the API and the studio."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from spriteforge import __version__
from spriteforge.api.v1 import routes_generate, routes_jobs, routes_models
from spriteforge.backends.base import BackendUnavailable
from spriteforge.config import Settings
from spriteforge.engine import SpriteForge
from spriteforge.jobs.queue import LocalJobQueue, QueueFull
from spriteforge.jobs.worker import make_handler
from spriteforge.licenses import LicenseError
from spriteforge.storage.artifacts import NotFound

STATIC = Path(__file__).parent / "static"
ERRORS: list[tuple[type[Exception], int]] = [
    (NotFound, 404), (FileExistsError, 409), (LicenseError, 403), (BackendUnavailable, 503),
    (QueueFull, 429), (ValueError, 422), (KeyError, 422),
]


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Created here, not at import time, so importing the module has no side effects.
        forge = SpriteForge(settings)
        app.state.forge = forge
        app.state.queue = LocalJobQueue(forge.workspace.root / "jobs", make_handler(forge))
        yield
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
        packages = request.url.path == "/api/v1/assets/import"
        limit = Settings.max_upload_bytes * (20 if packages else 2)
        if not size.isdigit() or int(size) > limit:
            return JSONResponse({"detail": "request body is too large"}, 413)
        return await call_next(request)

    def translate(code: int) -> Callable[[Request, Exception], Response]:
        def handler(_: Request, error: Exception) -> Response:
            text = str(error.args[0]) if error.args else type(error).__name__
            return JSONResponse({"detail": text}, code)

        return handler

    for kind, code in ERRORS:
        app.add_exception_handler(kind, translate(code))
    for module in (routes_models, routes_jobs, routes_generate):
        app.include_router(module.router, prefix="/api/v1")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def studio() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
