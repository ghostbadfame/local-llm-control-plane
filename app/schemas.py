from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class TaskType(str, Enum):
    autocomplete = "autocomplete"
    search = "search"
    logic = "logic"
    audit = "audit"


class ChatRole(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"


class ChatMessage(BaseModel):
    role: ChatRole
    content: str = Field(min_length=1)


class TaskPayload(BaseModel):
    user_id: str = Field(default="anonymous", min_length=1)
    prompt: str | None = Field(default=None, min_length=1)
    messages: list[ChatMessage] = Field(default_factory=list)
    system_prompt: str | None = None
    keep_alive: bool | None = Field(
        default=None,
        description="When false, unload the chosen model immediately after the response.",
    )
    keep_alive_ttl: str | int | None = Field(
        default=None,
        description="TTL sent to Ollama when keep_alive is true.",
    )
    think: bool | str | None = Field(
        default=None,
        description='Optional Ollama thinking mode. Supports booleans or values like "high".',
    )
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_prompt_or_messages(self) -> "TaskPayload":
        if not self.prompt and not self.messages:
            raise ValueError("Provide either a prompt or at least one chat message.")
        return self


class TaskRequest(TaskPayload):
    task: TaskType


class UsageMetrics(BaseModel):
    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration: int | None = None
    eval_count: int | None = None
    eval_duration: int | None = None


class TaskResponse(BaseModel):
    task: TaskType
    model: str
    keep_alive: bool
    keep_alive_value: str | int
    original_prompt_tokens: int
    prompt_tokens_sent: int
    summary_input_tokens: int = 0
    was_summarized: bool = False
    summary_model: str | None = None
    content: str
    thinking: str | None = None
    done: bool
    done_reason: str | None = None
    usage: UsageMetrics
    raw: dict[str, Any] | None = None


class CodeContextSnippet(BaseModel):
    path: str
    symbol: str
    start_line: int
    end_line: int
    snippet: str


class AtomicDiffBlockResponse(BaseModel):
    file_path: str
    search_block: str
    replace_block: str


class AppliedAtomicChangeResponse(BaseModel):
    file_path: str
    summary: str
    unified_diff: str
    start_line: int
    end_line: int
    symbol_hint: str | None = None


class AtomicEditRequest(BaseModel):
    user_id: str = Field(default="anonymous", min_length=1)
    file_path: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    symbol: str | None = None
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    apply_changes: bool = True
    keep_alive: bool | None = Field(
        default=None,
        description="When false, unload the chosen model immediately after the response.",
    )
    keep_alive_ttl: str | int | None = Field(
        default=None,
        description="TTL sent to Ollama when keep_alive is true.",
    )
    think: bool | str | None = Field(
        default=None,
        description='Optional Ollama thinking mode. Supports booleans or values like "high".',
    )
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_line_window(self) -> "AtomicEditRequest":
        if (self.start_line is None) != (self.end_line is None):
            raise ValueError("Provide both start_line and end_line together.")
        if (
            self.start_line is not None
            and self.end_line is not None
            and self.end_line < self.start_line
        ):
            raise ValueError("end_line must be greater than or equal to start_line.")
        return self


class AtomicEditResponse(BaseModel):
    task: TaskType
    model: str
    keep_alive: bool
    keep_alive_value: str | int
    original_prompt_tokens: int
    prompt_tokens_sent: int
    summary_input_tokens: int = 0
    was_summarized: bool = False
    summary_model: str | None = None
    raw_text: str
    thinking: str | None = None
    done: bool
    done_reason: str | None = None
    usage: UsageMetrics
    context: CodeContextSnippet
    diff_blocks: list[AtomicDiffBlockResponse]
    applied_changes: list[AppliedAtomicChangeResponse]
    summary: str


class ApplyDiffRequest(BaseModel):
    user_id: str = Field(default="anonymous", min_length=1)
    diff_text: str | None = None
    diff_blocks: list[AtomicDiffBlockResponse] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_payload(self) -> "ApplyDiffRequest":
        if not self.diff_text and not self.diff_blocks:
            raise ValueError("Provide diff_text or at least one diff block.")
        return self


class ApplyDiffResponse(BaseModel):
    summary: str
    applied_changes: list[AppliedAtomicChangeResponse]


class HealthResponse(BaseModel):
    status: str
    ollama_base_url: str
    available_models: int | None = None


class ModelsResponse(BaseModel):
    models: list[dict[str, Any]]


class UsageSummary(BaseModel):
    requests_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    average_latency_ms: float = 0.0


class UsageReportResponse(BaseModel):
    user_id: str
    day: str
    daily: UsageSummary
    total: UsageSummary
