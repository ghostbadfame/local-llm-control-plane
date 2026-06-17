import argparse
import asyncio
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field


mcp = FastMCP("Workspace Terminal Server", json_response=True)
WORKSPACE_DIR = Path.cwd().resolve()


class CommandResult(BaseModel):
    command: str
    cwd: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


def resolve_workspace_path(path: str | None) -> Path:
    candidate = Path(path or ".")
    if not candidate.is_absolute():
        candidate = WORKSPACE_DIR / candidate

    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(WORKSPACE_DIR):
        raise ValueError(f"Path '{resolved}' is outside the allowed workspace.")

    return resolved


@mcp.tool()
async def execute_command(
    command: str,
    cwd: str | None = None,
    timeout_seconds: int = Field(default=60, ge=1, le=600),
) -> CommandResult:
    """Execute a terminal command inside the configured workspace directory."""
    working_directory = resolve_workspace_path(cwd)
    process = await asyncio.create_subprocess_shell(
        command,
        cwd=str(working_directory),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_seconds,
        )
        return CommandResult(
            command=command,
            cwd=str(working_directory),
            exit_code=process.returncode or 0,
            stdout=stdout.decode("utf-8", errors="ignore"),
            stderr=stderr.decode("utf-8", errors="ignore"),
        )
    except asyncio.TimeoutError:
        process.kill()
        stdout, stderr = await process.communicate()
        return CommandResult(
            command=command,
            cwd=str(working_directory),
            exit_code=process.returncode or -1,
            stdout=stdout.decode("utf-8", errors="ignore"),
            stderr=stderr.decode("utf-8", errors="ignore"),
            timed_out=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Workspace-bound MCP terminal server.")
    parser.add_argument(
        "--workspace",
        required=True,
        help="Absolute or relative workspace directory allowed for command execution.",
    )
    return parser.parse_args()


def main() -> None:
    global WORKSPACE_DIR
    args = parse_args()
    WORKSPACE_DIR = Path(args.workspace).resolve()
    if not WORKSPACE_DIR.exists() or not WORKSPACE_DIR.is_dir():
        raise ValueError(f"Workspace '{WORKSPACE_DIR}' does not exist or is not a directory.")

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
