from __future__ import annotations

import re
from dataclasses import dataclass

from app.atomic_edit import AppliedAtomicChange, parse_atomic_diff_blocks, summarize_atomic_changes
from app.schemas import ChatMessage, TaskPayload


LAST_CHANGE_PATTERN = re.compile(
    r"\b(edit|update|modify|change|fix)\b.*\blast change\b|\blast change\b.*\b(edit|update|modify|change|fix)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LastChangeContext:
    summary: str
    brief: str


class ContextGovernor:
    def __init__(self) -> None:
        self._last_changes: dict[str, LastChangeContext] = {}

    def prepare_payload(self, payload: TaskPayload) -> TaskPayload:
        compacted_messages = [self._compact_message(message) for message in payload.messages]
        updated_payload = payload.model_copy(update={"messages": compacted_messages})

        if self._should_attach_last_change_context(updated_payload):
            last_change = self._last_changes.get(updated_payload.user_id)
            if last_change:
                updated_payload = updated_payload.model_copy(
                    update={
                        "messages": [
                            ChatMessage(
                                role="system",
                                content=(
                                    "Use only the recent edit context below when the user refers"
                                    " to the last change. Do not reconstruct the whole file.\n\n"
                                    f"{last_change.brief}"
                                ),
                            ),
                            *updated_payload.messages,
                        ]
                    }
                )

        return updated_payload

    def record_applied_changes(
        self,
        user_id: str,
        applied_changes: list[AppliedAtomicChange],
    ) -> None:
        if not applied_changes:
            return

        brief_parts = []
        for change in applied_changes:
            brief_parts.append(
                "\n".join(
                    [
                        f"FILE: {change.file_path}",
                        "RECENT OLD LINES:",
                        change.search_block,
                        "RECENT NEW LINES:",
                        change.replace_block,
                    ]
                )
            )

        self._last_changes[user_id] = LastChangeContext(
            summary=summarize_atomic_changes(applied_changes),
            brief="\n\n".join(brief_parts),
        )

    def _compact_message(self, message: ChatMessage) -> ChatMessage:
        if message.role != "assistant":
            return message

        diff_blocks = parse_atomic_diff_blocks(message.content)
        if not diff_blocks:
            return message

        summary = summarize_atomic_changes(diff_blocks)
        return message.model_copy(update={"content": summary})

    def _should_attach_last_change_context(self, payload: TaskPayload) -> bool:
        latest_text = payload.prompt
        if not latest_text:
            for message in reversed(payload.messages):
                if message.role == "user":
                    latest_text = message.content
                    break
        if not latest_text:
            return False
        return bool(LAST_CHANGE_PATTERN.search(latest_text))
