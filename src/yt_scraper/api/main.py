"""FastAPI application factory.

Builds the Container once at startup (fail-fast binary checks happen here), holds
it plus the JobStore on app.state, and maps the scraper's exception hierarchy to
sensible HTTP status codes.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..container import build_container
from ..errors import DependencyError, DownloadError, ScraperError, SkipVideoError
from .jobs import JobStore
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.container = await build_container()
    app.state.jobs = JobStore()
    yield


def _error_response(status_code: int, exc: ScraperError) -> JSONResponse:
    context = {
        key: (f"{value[:500]}…" if isinstance(value, str) and len(value) > 500 else value)
        for key, value in exc.context.items()
    }
    return JSONResponse(
        status_code=status_code,
        content={"error": type(exc).__name__, "message": exc.message, "context": context},
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="yt-scraper",
        version="0.1.0",
        description="Scrape YouTube audio + Hindi subtitles for TTS dataset collection",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.exception_handler(SkipVideoError)
    async def _skip_video(request: Request, exc: SkipVideoError) -> JSONResponse:
        # Not an error condition per se — the video simply isn't usable
        # (no Hindi captions, non-Hindi original audio, auto-dub track, ...).
        return _error_response(422, exc)

    @app.exception_handler(DependencyError)
    async def _dependency(request: Request, exc: DependencyError) -> JSONResponse:
        return _error_response(500, exc)

    @app.exception_handler(DownloadError)
    async def _download(request: Request, exc: DownloadError) -> JSONResponse:
        # Upstream (yt-dlp/YouTube) failure — treat as a bad gateway.
        return _error_response(502, exc)

    @app.exception_handler(ScraperError)
    async def _scraper(request: Request, exc: ScraperError) -> JSONResponse:
        return _error_response(500, exc)

    return app


app = create_app()
