"""FastAPI application: ``uvicorn app.main:app``."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app import __version__
from app.api.routes import router
from app.config import Settings, get_settings
from app.data.sources import DataSourceError
from app.services import Services

log = logging.getLogger("ai_data_analyst")

DESCRIPTION = """\
Ask questions about CSV/Excel files or a SQL database in plain English. An agent
plans the analysis, runs read-only SQL and sandboxed Python, and returns the
answer with its SQL, code, result table and a Plotly chart.

Start with `POST /api/sources/sample` (or upload a file), then
`POST /api/chat/stream` to watch the agent work, or `POST /api/chat` for a single
JSON response.
"""


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or (services.settings if services else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services or Services.build(settings)
        app.state.services = svc
        try:
            svc.sources.load_sample()
        except DataSourceError as exc:  # the app still works with uploads
            log.warning("Sample dataset not loaded: %s", exc)
        if svc.provider_notice:
            log.warning(svc.provider_notice)
        log.info("LLM provider: %s (%s)", svc.provider.name, svc.provider.model)
        yield
        svc.sources.close_all()

    app = FastAPI(
        title="AI Data Analyst Agent",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        # Native OpenTelemetry is off: this app exports no telemetry, and FastAPI 0.165's
        # hook breaks with opentelemetry-api 1.46 (pulled in by the anthropic SDK).
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app


app = create_app()
