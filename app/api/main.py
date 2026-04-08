from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.config import settings
from app.api.exceptions import RAGException, rag_exception_handler
from app.api.routers import health, ingest, query


@asynccontextmanager
async def lifespan(app: FastAPI):

    from app.db.session import init_db
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Retrieval-Augmented Generation system for AFM documents",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── Middleware ────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Exception handlers ───────────────────────────────
    app.add_exception_handler(RAGException, rag_exception_handler)

    # ── Routers ──────────────────────────────────────────
    app.include_router(health.router)
    app.include_router(query.router)
    app.include_router(ingest.router)

    return app


app = create_app()
