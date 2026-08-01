from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_document import get_ollama_client, router as document_router
from app.core.config import get_cors_allowed_origins, get_settings
from app.models.schemas import HealthResponse


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("sovra.document").setLevel(logging.INFO)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Document Intelligence backend for Sovra AI. Uploads documents, "
            "extracts text, creates embeddings, stores a local vector index, "
            "and answers questions using retrieved document context only."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_allowed_origins(settings),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.include_router(document_router)

    @app.get("/", response_model=HealthResponse)
    async def root() -> HealthResponse:
        return await health()

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        ollama_connected = await get_ollama_client(settings).health()
        return HealthResponse(
            status="ok",
            app=settings.app_name,
            version=settings.app_version,
            ollama="connected" if ollama_connected else "disconnected",
            embedding_model=settings.embedding_model,
            llm_model=settings.llm_model,
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
