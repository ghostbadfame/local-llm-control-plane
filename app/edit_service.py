from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.atomic_edit import (
    AppliedAtomicChange,
    AtomicDiffBlock,
    apply_atomic_diff_block,
    parse_atomic_diff_blocks,
    resolve_workspace_path,
    summarize_atomic_changes,
)
from app.config import Settings
from app.context_governor import ContextGovernor
from app.ollama_client import OllamaClient
from app.schemas import AtomicEditRequest, AtomicEditResponse, CodeContextSnippet, TaskPayload, TaskType
from app.scout_rag import CodeAwareChunker
from app.service import run_task
from app.token_governor import TokenGovernor


WORD_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


@dataclass(frozen=True)
class ResolvedCodeContext:
    file_path: str
    symbol: str
    start_line: int
    end_line: int
    snippet: str


class AtomicEditService:
    def __init__(self, settings: Settings, context_governor: ContextGovernor) -> None:
        self._settings = settings
        self._context_governor = context_governor
        self._workspace_root = Path(settings.workspace_root).resolve()
        self._chunker = CodeAwareChunker()

    async def run_atomic_edit(
        self,
        request: AtomicEditRequest,
        client: OllamaClient,
        governor: TokenGovernor,
    ) -> AtomicEditResponse:
        code_context = self._resolve_code_context(request)
        prompt = self._build_atomic_prompt(request, code_context)
        task_payload = TaskPayload(
            user_id=request.user_id,
            prompt=prompt,
            system_prompt=self._build_system_prompt(),
            keep_alive=request.keep_alive,
            keep_alive_ttl=request.keep_alive_ttl,
            think=request.think,
            options=request.options,
        )
        task_response = await run_task(
            TaskType.audit,
            task_payload,
            client,
            self._settings,
            governor,
        )

        diff_blocks = parse_atomic_diff_blocks(task_response.content)
        applied_changes: list[AppliedAtomicChange] = []
        if request.apply_changes:
            applied_changes = self.apply_diff_blocks(diff_blocks)
            self._context_governor.record_applied_changes(request.user_id, applied_changes)

        summary = summarize_atomic_changes(applied_changes or diff_blocks)
        return AtomicEditResponse(
            task=task_response.task,
            model=task_response.model,
            keep_alive=task_response.keep_alive,
            keep_alive_value=task_response.keep_alive_value,
            original_prompt_tokens=task_response.original_prompt_tokens,
            prompt_tokens_sent=task_response.prompt_tokens_sent,
            summary_input_tokens=task_response.summary_input_tokens,
            was_summarized=task_response.was_summarized,
            summary_model=task_response.summary_model,
            raw_text=task_response.content,
            thinking=task_response.thinking,
            done=task_response.done,
            done_reason=task_response.done_reason,
            usage=task_response.usage,
            context=CodeContextSnippet(
                path=code_context.file_path,
                symbol=code_context.symbol,
                start_line=code_context.start_line,
                end_line=code_context.end_line,
                snippet=code_context.snippet,
            ),
            diff_blocks=[
                {
                    "file_path": block.file_path,
                    "search_block": block.search_block,
                    "replace_block": block.replace_block,
                }
                for block in diff_blocks
            ],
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
            summary=summary,
        )

    def apply_diff_blocks(self, diff_blocks: list[AtomicDiffBlock]) -> list[AppliedAtomicChange]:
        return [
            apply_atomic_diff_block(self._workspace_root, block)
            for block in diff_blocks
        ]

    def _resolve_code_context(self, request: AtomicEditRequest) -> ResolvedCodeContext:
        resolved_path = resolve_workspace_path(self._workspace_root, request.file_path)
        relative_path = resolved_path.relative_to(self._workspace_root).as_posix()
        source = resolved_path.read_text(encoding="utf-8")
        lines = source.splitlines()

        if request.start_line and request.end_line:
            snippet = "\n".join(lines[request.start_line - 1 : request.end_line])
            return ResolvedCodeContext(
                file_path=relative_path,
                symbol=request.symbol or "line_window",
                start_line=request.start_line,
                end_line=request.end_line,
                snippet=snippet,
            )

        chunks = self._chunker.chunk_file(resolved_path)
        selected_chunk = None
        if request.symbol:
            selected_chunk = next(
                (
                    chunk
                    for chunk in chunks
                    if chunk.symbol == request.symbol or chunk.symbol.endswith(f".{request.symbol}")
                ),
                None,
            )

        if selected_chunk is None and chunks:
            selected_chunk = max(
                chunks,
                key=lambda chunk: self._score_chunk(
                    chunk.content,
                    request.instructions,
                    request.symbol,
                ),
            )

        if selected_chunk is None:
            max_lines = min(len(lines), self._settings.atomic_context_max_lines)
            snippet = "\n".join(lines[:max_lines])
            return ResolvedCodeContext(
                file_path=relative_path,
                symbol=request.symbol or "file_window",
                start_line=1,
                end_line=max_lines,
                snippet=snippet,
            )

        snippet_lines = selected_chunk.content.splitlines()
        if len(snippet_lines) > self._settings.atomic_context_max_lines:
            snippet = "\n".join(snippet_lines[: self._settings.atomic_context_max_lines])
            end_line = selected_chunk.start_line + self._settings.atomic_context_max_lines - 1
        else:
            snippet = selected_chunk.content
            end_line = selected_chunk.end_line

        return ResolvedCodeContext(
            file_path=relative_path,
            symbol=selected_chunk.symbol,
            start_line=selected_chunk.start_line,
            end_line=end_line,
            snippet=snippet,
        )

    def _build_system_prompt(self) -> str:
        return (
            "You are an Atomic Code Editor. NEVER output full file contents. Return only"
            " search-and-replace diff blocks in this exact format:\n\n"
            "FILE: path/to/file\n"
            "<<<< SEARCH\n"
            "exact old code\n"
            "====\n"
            "new code\n"
            ">>>> REPLACE\n\n"
            "Ensure every SEARCH block matches the original snippet exactly, including"
            " indentation. If you need to insert new code, search for nearby surrounding"
            " context and replace that context with the expanded version. Do not include"
            " commentary outside the diff blocks."
        )

    def _build_atomic_prompt(
        self,
        request: AtomicEditRequest,
        code_context: ResolvedCodeContext,
    ) -> str:
        return (
            f"Project workspace root: {self._workspace_root}\n"
            f"Target file: {code_context.file_path}\n"
            f"Target symbol: {code_context.symbol}\n"
            f"Target lines: {code_context.start_line}-{code_context.end_line}\n\n"
            "User request:\n"
            f"{request.instructions}\n\n"
            "Edit only the relevant snippet below unless the change explicitly requires"
            " expanding the surrounding context.\n\n"
            "Current code snippet:\n"
            f"{code_context.snippet}"
        )

    def _score_chunk(self, chunk_text: str, instructions: str, symbol: str | None) -> int:
        terms = [term.lower() for term in WORD_PATTERN.findall(instructions)]
        content = chunk_text.lower()
        score = sum(content.count(term) for term in terms)
        if symbol and symbol.lower() in content:
            score += 5
        return score
