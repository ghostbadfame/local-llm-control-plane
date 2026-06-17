from app.schemas import ChatMessage, TaskPayload


def build_messages(payload: TaskPayload) -> list[dict[str, str]]:
    messages: list[ChatMessage] = []
    if payload.system_prompt:
        messages.append(ChatMessage(role="system", content=payload.system_prompt))

    messages.extend(payload.messages)

    if payload.prompt:
        messages.append(ChatMessage(role="user", content=payload.prompt))

    return [message.model_dump() for message in messages]


def format_messages_for_summary(messages: list[ChatMessage]) -> str:
    return "\n\n".join(
        f"{message.role.value.upper()}:\n{message.content}" for message in messages
    )
