from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from app.atomic_edit import AtomicDiffBlock, apply_atomic_diff_block, resolve_workspace_path


class DirectWorkspaceTools:
    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        if not self.workspace_root.exists() or not self.workspace_root.is_dir():
            raise ValueError(
                f"Workspace root '{self.workspace_root}' does not exist or is not a directory."
            )

    def run_command(
        self,
        command: str,
        cwd: str | None = None,
        timeout_seconds: int = 60,
    ) -> dict[str, Any]:
        self._validate_command(command)
        resolved_cwd = resolve_workspace_path(self.workspace_root, cwd or ".")
        completed = subprocess.run(
            command,
            cwd=resolved_cwd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        return {
            "command": command,
            "cwd": str(resolved_cwd),
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    def apply_diff(
        self,
        file_path: str,
        search_block: str,
        replace_block: str,
    ) -> dict[str, Any]:
        applied_change = apply_atomic_diff_block(
            self.workspace_root,
            AtomicDiffBlock(
                file_path=file_path,
                search_block=search_block,
                replace_block=replace_block,
            ),
        )
        return {
            "file_path": applied_change.file_path,
            "summary": applied_change.summary,
            "unified_diff": applied_change.unified_diff,
            "start_line": applied_change.start_line,
            "end_line": applied_change.end_line,
        }

    def read_file(self, file_path: str) -> str:
        resolved_path = resolve_workspace_path(self.workspace_root, file_path)
        return resolved_path.read_text(encoding="utf-8")

    def _validate_command(self, command: str) -> None:
        normalized = command.replace("/", "\\")
        forbidden_fragments = ["..\\", "../"]
        if any(fragment in normalized for fragment in forbidden_fragments):
            raise ValueError("Commands may not reference parent directories outside the workspace.")
        if ":" in normalized and not normalized.lstrip().startswith(".\\"):
            raise ValueError("Commands may not include absolute drive paths outside the workspace.")
