import json
from collections.abc import AsyncIterator
from typing import Any

import httpx


class OllamaClientError(Exception):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class OllamaClient:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post("/api/chat", payload)

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        async for chunk in self._stream_post("/api/chat", payload):
            yield chunk

    async def list_models(self) -> dict[str, Any]:
        return await self._get("/api/tags")

    async def running_models(self) -> dict[str, Any]:
        return await self._get("/api/ps")

    async def _get(self, path: str) -> dict[str, Any]:
        try:
            response = await self._client.get(path)
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"Could not reach Ollama: {exc}") from exc

        return self._decode_response(response)

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"Could not reach Ollama: {exc}") from exc

        return self._decode_response(response)

    async def _stream_post(
        self,
        path: str,
        payload: dict[str, Any],
    ) -> AsyncIterator[dict[str, Any]]:
        try:
            async with self._client.stream("POST", path, json=payload) as response:
                if response.is_error:
                    detail = (await response.aread()).decode().strip()
                    raise OllamaClientError(
                        detail or "Ollama returned an error.",
                        status_code=response.status_code,
                    )

                async for line in response.aiter_lines():
                    if not line:
                        continue

                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaClientError("Ollama returned invalid JSON.") from exc
        except httpx.HTTPError as exc:
            raise OllamaClientError(f"Could not reach Ollama: {exc}") from exc

    def _decode_response(self, response: httpx.Response) -> dict[str, Any]:
        if response.is_error:
            detail = response.text.strip() or "Ollama returned an error."
            raise OllamaClientError(detail, status_code=response.status_code)

        try:
            return response.json()
        except ValueError as exc:
            raise OllamaClientError("Ollama returned invalid JSON.") from exc
