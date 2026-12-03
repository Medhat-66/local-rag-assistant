from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.query import router as query_router
from app.core.config import get_settings
from app.services.generation import prepare_ollama_client
from app.services.retrieval import load_collection
from app.utils.logging_config import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger = configure_logging(settings.log_level)
    # Load the persistent collection once; embedding model initialization is expensive.
    collection = load_collection(settings)
    ollama_client, ollama_status = prepare_ollama_client(settings, logger)
    app.state.settings = settings
    app.state.logger = logger
    app.state.collection = collection
    app.state.ollama_client = ollama_client
    app.state.ollama_status = ollama_status
    logger.info("Vector store ready: %s", settings.collection_name)
    yield


app = FastAPI(title="RAG Document Assistant", version="1.0.0", lifespan=lifespan)
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(query_router)


@app.get("/health")
def health(request: Request):
    collection = getattr(request.app.state, "collection", None)
    count = collection.count() if collection is not None else 0
    return {
        "status": "ok" if collection is not None else "starting",
        "vector_store": "ready" if collection is not None else "unavailable",
        "generation": getattr(request.app.state, "ollama_status", "unknown"),
        "chunks": count,
    }
