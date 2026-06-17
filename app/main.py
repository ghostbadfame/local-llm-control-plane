from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware  # ← add this
from app.api import router
from app.config import get_settings
from app.dependencies import (
    close_ollama_client,
    create_context_governor,
    create_ollama_client,
    create_token_usage_store,
    create_workspace_tools,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.ollama_client = create_ollama_client(settings)
    app.state.token_usage_store = create_token_usage_store(settings)
    app.state.context_governor = create_context_governor()
    app.state.workspace_tools = create_workspace_tools(settings)
    app.state.token_usage_store.initialize()
    yield
    await close_ollama_client(app.state.ollama_client)


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()
