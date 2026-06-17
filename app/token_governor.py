from dataclasses import dataclass
from time import perf_counter

import tiktoken

from app.config import Settings
from app.context_governor import ContextGovernor
from app.ollama_client import OllamaClient
from app.payload_utils import build_messages, format_messages_for_summary
from app.schemas import ChatMessage, TaskPayload
from app.token_usage import TokenUsageStore


@dataclass(frozen=True)
class GovernedPayload:
    payload: TaskPayload
    original_prompt_tokens: int
    prompt_tokens_sent: int
    summary_input_tokens: int
    was_summarized: bool
    summary_model: str | None = None


class TokenGovernor:
    def __init__(
        self,
        client: OllamaClient,
        settings: Settings,
        usage_store: TokenUsageStore,
        context_governor: ContextGovernor | None = None,
    ) -> None:
        self._client = client
        self._settings = settings
        self._usage_store = usage_store
        self._context_governor = context_governor
        self._encoding = self._load_encoding(settings.token_encoding)

    def count_payload_tokens(self, payload: TaskPayload) -> int:
        serialized_messages = build_messages(payload)
        token_input = "\n".join(
            f"{message['role']}:{message['content']}" for message in serialized_messages
        )
        return len(self._encoding.encode(token_input))

    async def prepare_payload(self, payload: TaskPayload) -> GovernedPayload:
        if self._context_governor is not None:
            payload = self._context_governor.prepare_payload(payload)
        original_prompt_tokens = self.count_payload_tokens(payload)
        governed_payload = payload
        summary_input_tokens = 0
        summary_model: str | None = None
        was_summarized = False

        if original_prompt_tokens > self._settings.token_limit:
            governed_payload, summary_input_tokens, summary_model = (
                await self.summarize_payload(payload)
            )
            was_summarized = True

            if self.count_payload_tokens(governed_payload) > self._settings.token_limit:
                fallback_payload, fallback_summary_tokens, fallback_summary_model = (
                    await self.summarize_payload(governed_payload, preserve_latest_prompt=False)
                )
                governed_payload = fallback_payload
                summary_input_tokens += fallback_summary_tokens
                summary_model = fallback_summary_model

        return GovernedPayload(
            payload=governed_payload,
            original_prompt_tokens=original_prompt_tokens,
            prompt_tokens_sent=self.count_payload_tokens(governed_payload),
            summary_input_tokens=summary_input_tokens,
            was_summarized=was_summarized,
            summary_model=summary_model,
        )

    async def summarize_payload(
        self,
        payload: TaskPayload,
        preserve_latest_prompt: bool = True,
    ) -> tuple[TaskPayload, int, str]:
        summary_model = self._settings.summary_model
        summary_source = self._build_summary_source(
            payload,
            preserve_latest_prompt=preserve_latest_prompt,
        )
        summary_messages = [
            {
                "role": "system",
                "content": self._build_summary_instruction(
                    preserve_latest_prompt=preserve_latest_prompt
                ),
            },
            {"role": "user", "content": summary_source},
        ]
        summary_input_tokens = self.count_messages_tokens(summary_messages)
        started_at = perf_counter()
        response = await self._client.chat(
            {
                "model": summary_model,
                "messages": summary_messages,
                "stream": False,
                "keep_alive": self._settings.summary_keep_alive,
            }
        )
        summary_text = response.get("message", {}).get("content", "").strip()
        self.log_model_usage(
            user_id=payload.user_id,
            model_used=summary_model,
            input_tokens=summary_input_tokens,
            output_tokens=self.resolve_output_tokens(response, summary_text),
            latency_ms=self.resolve_latency_ms(response, started_at),
        )

        if preserve_latest_prompt:
            summarized_payload = payload.model_copy(
                update={
                    "system_prompt": (
                        "Use the summarized context faithfully and preserve prior technical"
                        " requirements."
                    ),
                    "messages": [
                        ChatMessage(
                            role="user",
                            content=f"Context summary:\n{summary_text}",
                        ),
                        *self._recent_messages(payload),
                    ],
                }
            )
        else:
            summarized_payload = payload.model_copy(
                update={
                    "system_prompt": (
                        "Answer using the compressed request and summarized context below."
                    ),
                    "messages": [
                        ChatMessage(
                            role="user",
                            content=f"Compressed request and context:\n{summary_text}",
                        )
                    ],
                    "prompt": None,
                }
            )

        return summarized_payload, summary_input_tokens, summary_model

    def _build_summary_source(
        self,
        payload: TaskPayload,
        preserve_latest_prompt: bool,
    ) -> str:
        recent_messages = self._recent_messages(payload) if preserve_latest_prompt else []
        older_messages = payload.messages[: len(payload.messages) - len(recent_messages)]

        sections: list[str] = []
        if payload.system_prompt:
            sections.append(f"SYSTEM PROMPT:\n{payload.system_prompt}")

        if older_messages:
            sections.append(
                "OLDER CONTEXT:\n"
                f"{format_messages_for_summary(older_messages)}"
            )

        if preserve_latest_prompt and recent_messages:
            sections.append(
                "RECENT CONTEXT TO KEEP VERBATIM:\n"
                f"{format_messages_for_summary(recent_messages)}"
            )

        if payload.prompt:
            prompt_label = "LATEST USER PROMPT" if preserve_latest_prompt else "ACTIVE PROMPT"
            sections.append(f"{prompt_label}:\n{payload.prompt}")

        if not sections:
            sections.append("No prior context was provided.")

        return "\n\n".join(sections)

    def _build_summary_instruction(self, preserve_latest_prompt: bool) -> str:
        if preserve_latest_prompt:
            return (
                "Summarize the older conversation context for a 4000-token budget. Keep"
                " requirements, constraints, filenames, code details, decisions, and"
                " unresolved questions. Remove repetition. Return plain text only."
            )

        return (
            "Compress the full request into a compact plain-text brief that preserves all"
            " technical requirements, code details, and user intent for a small context"
            " window."
        )

    def _recent_messages(self, payload: TaskPayload) -> list[ChatMessage]:
        keep_count = self._settings.token_recent_messages_to_keep
        if keep_count <= 0:
            return []
        return payload.messages[-keep_count:]

    def count_messages_tokens(self, messages: list[dict[str, str]]) -> int:
        token_input = "\n".join(
            f"{message['role']}:{message['content']}" for message in messages
        )
        return len(self._encoding.encode(token_input))

    def count_text_tokens(self, text: str) -> int:
        return len(self._encoding.encode(text))

    def resolve_output_tokens(self, response: dict[str, object], fallback_text: str) -> int:
        output_tokens = response.get("eval_count")
        if isinstance(output_tokens, int):
            return output_tokens
        return self.count_text_tokens(fallback_text)

    def resolve_latency_ms(self, response: dict[str, object], started_at: float) -> int:
        total_duration = response.get("total_duration")
        if isinstance(total_duration, int):
            return max(0, total_duration // 1_000_000)
        return max(0, int((perf_counter() - started_at) * 1000))

    def log_model_usage(
        self,
        user_id: str,
        model_used: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
    ) -> None:
        self._usage_store.log_request(
            user_id=user_id,
            model_used=model_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )

    def _load_encoding(self, encoding_name: str) -> tiktoken.Encoding:
        try:
            return tiktoken.get_encoding(encoding_name)
        except ValueError:
            return tiktoken.get_encoding("cl100k_base")
