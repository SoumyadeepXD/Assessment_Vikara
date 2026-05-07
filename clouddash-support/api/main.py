"""
api/main.py — FastAPI Application Entry Point

Responsibility:
    Bootstrap the FastAPI app with:
    - Lifespan context manager (startup/shutdown) for singleton initialisation
    - CORS middleware
    - Request logging middleware (injects trace_id on every request)
    - Exception handlers for structured JSON error responses
    - /health endpoint for infrastructure readiness checks
    - Router registration under /conversation prefix
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator

import structlog
import yaml
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agents.orchestrator import Orchestrator
from api.models import HealthResponse, ErrorResponse, ErrorDetail
from api.routes import router as conversation_router, set_dependencies
from guardrails.input_guard import InputGuard
from guardrails.output_guard import OutputGuard
from handover.audit_log import get_audit_logger

# ---------------------------------------------------------------------------
# Structlog setup
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(
        logging.getLevelName(os.getenv("LOG_LEVEL", "INFO"))
    ),
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

log: structlog.BoundLogger = structlog.get_logger().bind(module="main")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_SETTINGS_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "settings.yaml")


def _load_settings() -> dict:
    try:
        with open(_SETTINGS_PATH, "r") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


# ---------------------------------------------------------------------------
# Lifespan (replaces deprecated @app.on_event)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Startup: initialise expensive singletons once.
    Shutdown: flush logs, close connections.

    Initialisation order matters:
    1. AuditLogger (just file I/O, always safe first)
    2. Orchestrator (builds Retriever → OllamaEmbedder + VectorStore + all agents)
    3. Guardrails (lightweight, just config + HTTP client setup)
    4. Inject into routes via set_dependencies()
    """
    settings = _load_settings()
    log.info("application_starting", version="1.0.0")

    # Audit logger
    log_dir = os.getenv("LOG_DIR", "./logs")
    audit_logger = get_audit_logger(log_dir=log_dir)

    # Orchestrator — most expensive init (embedder + vector store + agents)
    log.info("orchestrator_initializing")
    orchestrator = Orchestrator(audit_logger=audit_logger)
    log.info("orchestrator_ready", agents=list(orchestrator._agents.keys()))

    # Guardrails
    input_guard = InputGuard()
    output_guard = OutputGuard()

    # Inject singletons into route handlers
    set_dependencies(
        orchestrator=orchestrator,
        input_guard=input_guard,
        output_guard=output_guard,
    )

    # Store on app state for health check access
    app.state.orchestrator = orchestrator
    app.state.audit_logger = audit_logger
    app.state.start_time = datetime.now(timezone.utc)

    log.info("application_ready", host=os.getenv("API_HOST", "0.0.0.0"), port=os.getenv("API_PORT", "8000"))

    yield  # ← app runs here

    log.info("application_shutting_down")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    settings = _load_settings()
    api_settings = settings.get("api", {})

    app = FastAPI(
        title="CloudDash Support API",
        description=(
            "Multi-agent AI customer support system for CloudDash — "
            "a B2B SaaS platform for real-time cloud infrastructure monitoring."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # CORS
    # ------------------------------------------------------------------
    cors_origins = api_settings.get("cors_origins", ["http://localhost:3000"])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Request logging middleware — injects trace_id on every request
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        start = time.monotonic()
        try:
            response = await call_next(request)
            elapsed_ms = int((time.monotonic() - start) * 1000)
            log.info(
                "http_request",
                status_code=response.status_code,
                elapsed_ms=elapsed_ms,
            )
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Processing-Time-Ms"] = str(elapsed_ms)
            return response
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            log.error("http_request_unhandled_error", error=str(exc), elapsed_ms=elapsed_ms)
            raise

    # ------------------------------------------------------------------
    # Global exception handlers
    # ------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        log.error("unhandled_exception", error=str(exc), path=request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred. Please try again.",
                }
            },
        )

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------
    app.include_router(conversation_router, prefix="/conversation", tags=["Conversation"])

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------
    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="System health check",
    )
    async def health_check(request: Request) -> HealthResponse:
        """Check health of all system components."""
        components: dict[str, str] = {}

        # Check Orchestrator
        orchestrator = getattr(request.app.state, "orchestrator", None)
        if orchestrator and orchestrator._agents:
            components["orchestrator"] = f"ok ({len(orchestrator._agents)} agents)"
        else:
            components["orchestrator"] = "error: not initialised"

        # Check ChromaDB
        try:
            count = orchestrator._agents["technical"].retriever.vector_store.count()
            components["vector_store"] = f"ok ({count} chunks)"
        except Exception as exc:
            components["vector_store"] = f"error: {exc}"

        # Check Ollama (embedder ping)
        try:
            import httpx
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{ollama_url}/api/tags")
            components["ollama"] = "ok" if r.status_code == 200 else f"error: {r.status_code}"
        except Exception as exc:
            components["ollama"] = f"error: {exc}"

        overall_status = (
            "ok" if all("error" not in v for v in components.values()) else "degraded"
        )

        return HealthResponse(
            status=overall_status,  # type: ignore[arg-type]
            components=components,
        )

    @app.get("/", tags=["System"], include_in_schema=False)
    async def root():
        return {
            "service": "CloudDash Support API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
        }

    return app


# ---------------------------------------------------------------------------
# App instance (used by uvicorn)
# ---------------------------------------------------------------------------

app = create_app()

# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
        log_level="info",
    )
