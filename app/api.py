import json
from collections.abc import AsyncIterator
from pathlib import Path
from time import perf_counter
from typing import Any, Awaitable, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.config import Settings
from app.context_governor import ContextGovernor
from app.dependencies import (
    get_context_governor,
    get_ollama_client,
    get_settings_dependency,
    get_token_governor,
    get_token_usage_store,
)
from app.edit_service import AtomicEditService
from app.ollama_client import OllamaClient, OllamaClientError
from app.schemas import (
    ApplyDiffRequest,
    ApplyDiffResponse,
    AtomicEditRequest,
    AtomicEditResponse,
    HealthResponse,
    ModelsResponse,
    TaskPayload,
    TaskRequest,
    TaskResponse,
    TaskType,
    UsageReportResponse,
)
from app.service import PreparedTaskRequest, prepare_task_request, run_task
from app.token_governor import TokenGovernor
from app.token_usage import TokenUsageStore
from app.atomic_edit import (
    AtomicDiffBlock,
    apply_atomic_diff_block,
    parse_atomic_diff_blocks,
    summarize_atomic_changes,
)


router = APIRouter()

ResponseType = TypeVar("ResponseType")


async def handle_ollama_errors(operation: Awaitable[ResponseType]) -> ResponseType:
    try:
        return await operation
    except OllamaClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


async def run_task_endpoint(
    task: TaskType,
    payload: TaskPayload,
    client: OllamaClient,
    settings: Settings,
    governor: TokenGovernor,
) -> TaskResponse:
    return await handle_ollama_errors(run_task(task, payload, client, settings, governor))


async def prepare_streaming_task_endpoint(
    task: TaskType,
    payload: TaskPayload,
    settings: Settings,
    governor: TokenGovernor,
) -> PreparedTaskRequest:
    return await handle_ollama_errors(
        prepare_task_request(task, payload, settings, governor, stream=True)
    )


def sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def stream_sse_events(
    task: TaskType,
    prepared_request: PreparedTaskRequest,
    client: OllamaClient,
    governor: TokenGovernor,
    user_id: str,
) -> AsyncIterator[str]:
    metadata = {
        "task": task.value,
        "model": prepared_request.default_model,
        "keep_alive": prepared_request.keep_alive_enabled,
        "keep_alive_value": prepared_request.keep_alive_value,
        "original_prompt_tokens": prepared_request.governed_payload.original_prompt_tokens,
        "prompt_tokens_sent": prepared_request.governed_payload.prompt_tokens_sent,
        "summary_input_tokens": prepared_request.governed_payload.summary_input_tokens,
        "was_summarized": prepared_request.governed_payload.was_summarized,
        "summary_model": prepared_request.governed_payload.summary_model,
    }
    yield sse_event("metadata", metadata)
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    started_at = perf_counter()

    try:
        async for chunk in client.stream_chat(prepared_request.request_payload):
            message = chunk.get("message", {})
            content = message.get("content")
            thinking = message.get("thinking")

            if content:
                content_parts.append(content)
                yield sse_event("token", {"content": content})

            if thinking:
                thinking_parts.append(thinking)
                yield sse_event("thinking", {"thinking": thinking})

            if chunk.get("done"):
                model_used = chunk.get("model", prepared_request.default_model)
                generated_text = "".join(content_parts) + "".join(thinking_parts)
                governor.log_model_usage(
                    user_id=user_id,
                    model_used=model_used,
                    input_tokens=prepared_request.governed_payload.prompt_tokens_sent,
                    output_tokens=governor.resolve_output_tokens(chunk, generated_text),
                    latency_ms=governor.resolve_latency_ms(chunk, started_at),
                )
                yield sse_event(
                    "done",
                    {
                        "task": task.value,
                        "model": model_used,
                        "done": True,
                        "done_reason": chunk.get("done_reason"),
                        "usage": {
                            "total_duration": chunk.get("total_duration"),
                            "load_duration": chunk.get("load_duration"),
                            "prompt_eval_count": chunk.get("prompt_eval_count"),
                            "prompt_eval_duration": chunk.get("prompt_eval_duration"),
                            "eval_count": chunk.get("eval_count"),
                            "eval_duration": chunk.get("eval_duration"),
                        },
                    },
                )
    except OllamaClientError as exc:
        yield sse_event(
            "error",
            {
                "status_code": exc.status_code,
                "detail": exc.message,
            },
        )


@router.get("/health", response_model=HealthResponse)
async def health(
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
) -> HealthResponse:
    data = await handle_ollama_errors(client.list_models())
    return HealthResponse(
        status="ok",
        ollama_base_url=settings.ollama_base_url,
        available_models=len(data.get("models", [])),
    )


@router.get("/api/v1/models", response_model=ModelsResponse)
async def list_models(
    client: OllamaClient = Depends(get_ollama_client),
) -> ModelsResponse:
    data = await handle_ollama_errors(client.list_models())
    return ModelsResponse(models=data.get("models", []))


@router.get("/api/v1/models/running", response_model=ModelsResponse)
async def list_running_models(
    client: OllamaClient = Depends(get_ollama_client),
) -> ModelsResponse:
    data = await handle_ollama_errors(client.running_models())
    return ModelsResponse(models=data.get("models", []))


@router.get("/usage", response_model=UsageReportResponse)
async def usage(
    user_id: str = Query(..., min_length=1),
    usage_store: TokenUsageStore = Depends(get_token_usage_store),
) -> UsageReportResponse:
    return UsageReportResponse(**usage_store.get_usage_report(user_id))


@router.post("/api/v1/tasks", response_model=TaskResponse)
async def run_generic_task(
    payload: TaskRequest,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> TaskResponse:
    return await run_task_endpoint(payload.task, payload, client, settings, governor)


@router.post("/api/v1/tasks/stream")
async def stream_generic_task(
    payload: TaskRequest,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> StreamingResponse:
    prepared_request = await prepare_streaming_task_endpoint(
        payload.task,
        payload,
        settings,
        governor,
    )
    return StreamingResponse(
        stream_sse_events(payload.task, prepared_request, client, governor, payload.user_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/v1/tasks/autocomplete", response_model=TaskResponse)
async def autocomplete(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> TaskResponse:
    return await run_task_endpoint(
        TaskType.autocomplete,
        payload,
        client,
        settings,
        governor,
    )


@router.post("/api/v1/tasks/autocomplete/stream")
async def stream_autocomplete(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> StreamingResponse:
    prepared_request = await prepare_streaming_task_endpoint(
        TaskType.autocomplete,
        payload,
        settings,
        governor,
    )
    return StreamingResponse(
        stream_sse_events(
            TaskType.autocomplete,
            prepared_request,
            client,
            governor,
            payload.user_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/v1/tasks/search", response_model=TaskResponse)
async def search(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> TaskResponse:
    return await run_task_endpoint(TaskType.search, payload, client, settings, governor)


@router.post("/api/v1/tasks/search/stream")
async def stream_search(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> StreamingResponse:
    prepared_request = await prepare_streaming_task_endpoint(
        TaskType.search,
        payload,
        settings,
        governor,
    )
    return StreamingResponse(
        stream_sse_events(
            TaskType.search,
            prepared_request,
            client,
            governor,
            payload.user_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/v1/tasks/logic", response_model=TaskResponse)
async def logic(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> TaskResponse:
    return await run_task_endpoint(TaskType.logic, payload, client, settings, governor)


@router.post("/api/v1/tasks/logic/stream")
async def stream_logic(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> StreamingResponse:
    prepared_request = await prepare_streaming_task_endpoint(
        TaskType.logic,
        payload,
        settings,
        governor,
    )
    return StreamingResponse(
        stream_sse_events(
            TaskType.logic,
            prepared_request,
            client,
            governor,
            payload.user_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/v1/tasks/audit", response_model=TaskResponse)
async def audit(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> TaskResponse:
    return await run_task_endpoint(TaskType.audit, payload, client, settings, governor)


@router.post("/api/v1/tasks/audit/stream")
async def stream_audit(
    payload: TaskPayload,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
) -> StreamingResponse:
    prepared_request = await prepare_streaming_task_endpoint(
        TaskType.audit,
        payload,
        settings,
        governor,
    )
    return StreamingResponse(
        stream_sse_events(
            TaskType.audit,
            prepared_request,
            client,
            governor,
            payload.user_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/v1/edits/atomic", response_model=AtomicEditResponse)
async def atomic_edit(
    payload: AtomicEditRequest,
    client: OllamaClient = Depends(get_ollama_client),
    settings: Settings = Depends(get_settings_dependency),
    governor: TokenGovernor = Depends(get_token_governor),
    context_governor: ContextGovernor = Depends(get_context_governor),
) -> AtomicEditResponse:
    service = AtomicEditService(settings=settings, context_governor=context_governor)
    return await handle_ollama_errors(service.run_atomic_edit(payload, client, governor))


@router.post("/api/v1/edits/apply-diff", response_model=ApplyDiffResponse)
async def apply_atomic_diff(
    payload: ApplyDiffRequest,
    settings: Settings = Depends(get_settings_dependency),
    context_governor: ContextGovernor = Depends(get_context_governor),
) -> ApplyDiffResponse:
    parsed_blocks = (
        parse_atomic_diff_blocks(payload.diff_text)
        if payload.diff_text
        else [
            AtomicDiffBlock(
                file_path=block.file_path,
                search_block=block.search_block,
                replace_block=block.replace_block,
            )
            for block in payload.diff_blocks
        ]
    )
    if not parsed_blocks:
        raise HTTPException(status_code=400, detail="No atomic diff blocks were found to apply.")
    applied_changes = [
        apply_atomic_diff_block(
            workspace_root=Path(settings.workspace_root),
            block=block,
        )
        for block in parsed_blocks
    ]
    context_governor.record_applied_changes(
        payload.user_id,
        applied_changes,
    )
    return ApplyDiffResponse(
        summary=summarize_atomic_changes(applied_changes),
        applied_changes=[
            {
                "file_path": change.file_path,
                "summary": change.summary,
                "unified_diff": change.unified_diff,
                "start_line": change.start_line,
                "end_line": change.end_line,
                "symbol_hint": change.symbol_hint,
            }
            for change in applied_changes
        ],
    )
