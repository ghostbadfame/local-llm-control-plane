from dataclasses import dataclass

from app.config import Settings
from app.schemas import TaskPayload, TaskType


FAST_TASKS = {TaskType.autocomplete, TaskType.search}
HEAVY_TASKS = {TaskType.logic, TaskType.audit}


@dataclass(frozen=True)
class RouteDecision:
    task: TaskType
    model: str
    default_keep_alive: bool
    default_keep_alive_value: str | int


def resolve_route(task: TaskType, settings: Settings) -> RouteDecision:
    if task in FAST_TASKS:
        return RouteDecision(
            task=task,
            model=settings.fast_model,
            default_keep_alive=True,
            default_keep_alive_value=settings.fast_keep_alive,
        )

    return RouteDecision(
        task=task,
        model=settings.heavy_model,
        default_keep_alive=settings.default_heavy_keep_alive,
        default_keep_alive_value=settings.heavy_keep_alive_when_enabled,
    )


def resolve_keep_alive(
    request: TaskPayload,
    route: RouteDecision,
) -> tuple[bool, str | int]:
    keep_alive_enabled = (
        request.keep_alive
        if request.keep_alive is not None
        else route.default_keep_alive
    )

    if not keep_alive_enabled:
        # For low-VRAM GPUs this forces Ollama to unload the model as soon as
        # the request completes, which frees VRAM immediately.
        return False, 0

    return True, request.keep_alive_ttl or route.default_keep_alive_value
