from fastapi import Depends, Request

from app.config import Settings, get_settings
from app.context_governor import ContextGovernor
from app.direct_workspace_tools import DirectWorkspaceTools
from app.ollama_client import OllamaClient
from app.token_governor import TokenGovernor
from app.token_usage import TokenUsageStore


def get_settings_dependency() -> Settings:
    return get_settings()


def get_ollama_client(request: Request) -> OllamaClient:
    return request.app.state.ollama_client


def create_ollama_client(settings: Settings) -> OllamaClient:
    return OllamaClient(
        base_url=settings.ollama_base_url,
        timeout_seconds=settings.ollama_timeout_seconds,
    )


def get_token_usage_store(request: Request) -> TokenUsageStore:
    return request.app.state.token_usage_store


def create_token_usage_store(settings: Settings) -> TokenUsageStore:
    return TokenUsageStore(settings.token_usage_db_path)


def get_context_governor(request: Request) -> ContextGovernor:
    return request.app.state.context_governor


def create_context_governor() -> ContextGovernor:
    return ContextGovernor()


def get_workspace_tools(request: Request) -> DirectWorkspaceTools:
    return request.app.state.workspace_tools


def create_workspace_tools(settings: Settings) -> DirectWorkspaceTools:
    return DirectWorkspaceTools(settings.workspace_root)


def get_token_governor(
    request: Request,
    settings: Settings = Depends(get_settings_dependency),
) -> TokenGovernor:
    return TokenGovernor(
        client=request.app.state.ollama_client,
        settings=settings,
        usage_store=request.app.state.token_usage_store,
        context_governor=request.app.state.context_governor,
    )


async def close_ollama_client(client: OllamaClient) -> None:
    await client.close()
