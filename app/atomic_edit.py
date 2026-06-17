from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path


ATOMIC_DIFF_PATTERN = re.compile(
    r"FILE:\s*(?P<path>[^\n]+?)\s*\n"
    r"<<<< SEARCH\n(?P<search>.*?)\n"
    r"====\n(?P<replace>.*?)\n"
    r">>>> REPLACE",
    re.DOTALL,
)

SYMBOL_HINT_PATTERNS = [
    re.compile(r"^\s*async\s+def\s+([A-Za-z_]\w*)", re.MULTILINE),
    re.compile(r"^\s*def\s+([A-Za-z_]\w*)", re.MULTILINE),
    re.compile(r"^\s*class\s+([A-Za-z_]\w*)", re.MULTILINE),
    re.compile(r"^\s*(?:export\s+)?function\s+([A-Za-z_]\w*)", re.MULTILINE),
    re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)", re.MULTILINE),
]


class AtomicEditError(ValueError):
    """Raised when an atomic diff block cannot be parsed or applied."""


@dataclass(frozen=True)
class AtomicDiffBlock:
    file_path: str
    search_block: str
    replace_block: str


@dataclass(frozen=True)
class AppliedAtomicChange:
    file_path: str
    search_block: str
    replace_block: str
    unified_diff: str
    summary: str
    start_line: int
    end_line: int
    symbol_hint: str | None = None


def parse_atomic_diff_blocks(text: str) -> list[AtomicDiffBlock]:
    blocks = [
        AtomicDiffBlock(
            file_path=match.group("path").strip(),
            search_block=_normalize_block(match.group("search")),
            replace_block=_normalize_block(match.group("replace")),
        )
        for match in ATOMIC_DIFF_PATTERN.finditer(text)
    ]
    return [block for block in blocks if block.file_path and block.search_block]


def summarize_atomic_changes(blocks: list[AtomicDiffBlock | AppliedAtomicChange]) -> str:
    if not blocks:
        return "SUCCESS: No atomic edits were generated."

    file_names = sorted({Path(block.file_path).name for block in blocks})
    primary_symbol = next(
        (
            symbol
            for block in blocks
            if isinstance(block, AppliedAtomicChange) and block.symbol_hint
            for symbol in [block.symbol_hint]
        ),
        None,
    )
    if primary_symbol:
        return f"SUCCESS: Updated {primary_symbol} in {file_names[0]}."

    if len(file_names) == 1:
        return f"SUCCESS: Updated {file_names[0]} with atomic diffs."
    return f"SUCCESS: Updated {len(file_names)} files with atomic diffs."


def apply_atomic_diff_block(workspace_root: Path, block: AtomicDiffBlock) -> AppliedAtomicChange:
    resolved_path = resolve_workspace_path(workspace_root, block.file_path)
    try:
        original_text = resolved_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise AtomicEditError(f"Target file '{block.file_path}' does not exist.") from exc

    start_index = original_text.find(block.search_block)
    if start_index == -1:
        raise AtomicEditError(
            f"SEARCH block for '{block.file_path}' did not match the current file content exactly."
        )

    replaced_text = original_text.replace(block.search_block, block.replace_block, 1)
    resolved_path.write_text(replaced_text, encoding="utf-8")

    start_line = original_text.count("\n", 0, start_index) + 1
    end_line = start_line + max(0, block.search_block.count("\n"))
    unified_diff = "".join(
        difflib.unified_diff(
            block.search_block.splitlines(keepends=True),
            block.replace_block.splitlines(keepends=True),
            fromfile=f"{block.file_path} (before)",
            tofile=f"{block.file_path} (after)",
        )
    ).strip()
    symbol_hint = _extract_symbol_hint(block.replace_block) or _extract_symbol_hint(block.search_block)

    return AppliedAtomicChange(
        file_path=block.file_path,
        search_block=block.search_block,
        replace_block=block.replace_block,
        unified_diff=unified_diff,
        summary=_build_change_summary(block.file_path, symbol_hint),
        start_line=start_line,
        end_line=end_line,
        symbol_hint=symbol_hint,
    )


def resolve_workspace_path(workspace_root: Path, file_path: str) -> Path:
    workspace_root = workspace_root.resolve()
    candidate = Path(file_path)
    if not candidate.is_absolute():
        candidate = workspace_root / candidate
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(workspace_root):
        raise AtomicEditError(
            f"Path '{resolved}' is outside the allowed workspace '{workspace_root}'."
        )
    return resolved


def _normalize_block(block: str) -> str:
    return block.replace("\r\n", "\n").rstrip("\n")


def _extract_symbol_hint(text: str) -> str | None:
    for pattern in SYMBOL_HINT_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1)
    return None


def _build_change_summary(file_path: str, symbol_hint: str | None) -> str:
    file_name = Path(file_path).name
    if symbol_hint:
        return f"SUCCESS: Updated {symbol_hint} in {file_name}."
    return f"SUCCESS: Updated {file_name}."
