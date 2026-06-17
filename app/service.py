from dataclasses import dataclass
from time import perf_counter
from typing import Any

from app.config import Settings
from app.ollama_client import OllamaClient
from app.payload_utils import build_messages
from app.routing import resolve_keep_alive, resolve_route
from app.schemas import (
    TaskPayload,
    TaskResponse,
    TaskType,
    UsageMetrics,
)
from app.token_governor import GovernedPayload, TokenGovernor


@dataclass(frozen=True)
class PreparedTaskRequest:
    request_payload: dict[str, Any]
    default_model: str
    keep_alive_enabled: bool
    keep_alive_value: str | int
    governed_payload: GovernedPayload


def build_chat_request(
    task: TaskType,
    payload: TaskPayload,
    settings: Settings,
    stream: bool = False,
) -> tuple[dict[str, Any], str, bool, str | int]:
    route = resolve_route(task, settings)
    keep_alive_enabled, keep_alive_value = resolve_keep_alive(payload, route)

    request_payload: dict[str, Any] = {
        "model": route.model,
        "messages": build_messages(payload),
        "stream": stream,
        "keep_alive": keep_alive_value,
    }

    if payload.options:
        request_payload["options"] = payload.options

    if payload.think is not None:
        request_payload["think"] = payload.think

    return request_payload, route.model, keep_alive_enabled, keep_alive_value


def build_usage_metrics(response: dict[str, Any]) -> UsageMetrics:
    return UsageMetrics(
        total_duration=response.get("total_duration"),
        load_duration=response.get("load_duration"),
        prompt_eval_count=response.get("prompt_eval_count"),
        prompt_eval_duration=response.get("prompt_eval_duration"),
        eval_count=response.get("eval_count"),
        eval_duration=response.get("eval_duration"),
    )


async def prepare_task_request(
    task: TaskType,
    payload: TaskPayload,
    settings: Settings,
    governor: TokenGovernor,
    stream: bool = False,
) -> PreparedTaskRequest:
    governed_payload = await governor.prepare_payload(payload)
    request_payload, default_model, keep_alive_enabled, keep_alive_value = (
        build_chat_request(task, governed_payload.payload, settings, stream=stream)
    )
    return PreparedTaskRequest(
        request_payload=request_payload,
        default_model=default_model,
        keep_alive_enabled=keep_alive_enabled,
        keep_alive_value=keep_alive_value,
        governed_payload=governed_payload,
    )


async def run_task(
    task: TaskType,
    payload: TaskPayload,
    client: OllamaClient,
    settings: Settings,
    governor: TokenGovernor,
) -> TaskResponse:
    prepared_request = await prepare_task_request(
        task,
        payload,
        settings,
        governor,
    )
    started_at = perf_counter()
    response = await client.chat(prepared_request.request_payload)
    message = response.get("message", {})
    model_used = response.get("model", prepared_request.default_model)
    generated_text = f"{message.get('content', '')}{message.get('thinking', '') or ''}"
    governor.log_model_usage(
        user_id=payload.user_id,
        model_used=model_used,
        input_tokens=prepared_request.governed_payload.prompt_tokens_sent,
        output_tokens=governor.resolve_output_tokens(response, generated_text),
        latency_ms=governor.resolve_latency_ms(response, started_at),
    )

    return TaskResponse(
        task=task,
        model=model_used,
        keep_alive=prepared_request.keep_alive_enabled,
        keep_alive_value=prepared_request.keep_alive_value,
        original_prompt_tokens=prepared_request.governed_payload.original_prompt_tokens,
        prompt_tokens_sent=prepared_request.governed_payload.prompt_tokens_sent,
        summary_input_tokens=prepared_request.governed_payload.summary_input_tokens,
        was_summarized=prepared_request.governed_payload.was_summarized,
        summary_model=prepared_request.governed_payload.summary_model,
        content=message.get("content", ""),
        thinking=message.get("thinking"),
        done=bool(response.get("done", False)),
        done_reason=response.get("done_reason"),
        usage=build_usage_metrics(response),
        raw=response,
    )
