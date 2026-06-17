import asyncio
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field


class WorkspaceSecurityError(ValueError):
    """Raised when a path escapes the configured workspace directory."""


class MCPToolExecutionError(RuntimeError):
    """Raised when an MCP tool call returns an error."""


@dataclass(frozen=True)
class MCPServerConfig:
    command: str
    args: list[str]
    env: dict[str, str] | None = None


class ReadFileInput(BaseModel):
    path: str = Field(description="Relative file path inside the allowed workspace.")


class WriteFileInput(BaseModel):
    path: str = Field(description="Relative file path inside the allowed workspace.")
    content: str = Field(description="Full file content to write.")


class ExecuteCommandInput(BaseModel):
    command: str = Field(description="Terminal command to execute.")
    cwd: str | None = Field(
        default=None,
        description="Optional relative working directory inside the workspace.",
    )
    timeout_seconds: int = Field(
        default=60,
        ge=1,
        le=600,
        description="Maximum execution time before the command is terminated.",
    )


def default_filesystem_server(workspace_dir: Path) -> MCPServerConfig:
    return MCPServerConfig(
        command="npx",
        args=[
            "-y",
            "@modelcontextprotocol/server-filesystem",
            str(workspace_dir),
        ],
        env=dict(os.environ),
    )


def default_terminal_server(workspace_dir: Path) -> MCPServerConfig:
    return MCPServerConfig(
        command=sys.executable,
        args=[
            "-m",
            "app.mcp_terminal_server",
            "--workspace",
            str(workspace_dir),
        ],
        env=dict(os.environ),
    )


class MCPWorkspaceClient:
    def __init__(
        self,
        workspace_dir: str | Path,
        filesystem_server: MCPServerConfig | None = None,
        terminal_server: MCPServerConfig | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        if not self.workspace_dir.exists() or not self.workspace_dir.is_dir():
            raise ValueError(f"Workspace '{self.workspace_dir}' does not exist or is not a directory.")

        self.filesystem_server = filesystem_server or default_filesystem_server(self.workspace_dir)
        self.terminal_server = terminal_server or default_terminal_server(self.workspace_dir)
        self._exit_stack = AsyncExitStack()
        self._filesystem_session: ClientSession | None = None
        self._terminal_session: ClientSession | None = None
        self._filesystem_tools: set[str] = set()
        self._terminal_tools: set[str] = set()

    async def __aenter__(self) -> "MCPWorkspaceClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def connect(self) -> None:
        self._filesystem_session = await self._open_session(self.filesystem_server)
        self._terminal_session = await self._open_session(self.terminal_server)
        self._filesystem_tools = await self._list_tool_names(self._filesystem_session)
        self._terminal_tools = await self._list_tool_names(self._terminal_session)

    async def close(self) -> None:
        await self._exit_stack.aclose()

    async def read_file(self, path: str) -> str:
        session = self._require_session(self._filesystem_session, "filesystem")
        resolved_path = self._resolve_workspace_path(path)
        tool_name = self._resolve_tool_name(self._filesystem_tools, ["read_file"])
        result = await session.call_tool(tool_name, arguments={"path": str(resolved_path)})
        self._raise_for_tool_error(result, tool_name)
        return self._extract_text_result(result)

    async def write_file(self, path: str, content: str) -> str:
        session = self._require_session(self._filesystem_session, "filesystem")
        resolved_path = self._resolve_workspace_path(path)
        if not resolved_path.parent.is_relative_to(self.workspace_dir):
            raise WorkspaceSecurityError(
                f"Parent directory for '{resolved_path}' is outside the allowed workspace."
            )

        tool_name = self._resolve_tool_name(self._filesystem_tools, ["write_file"])
        result = await session.call_tool(
            tool_name,
            arguments={
                "path": str(resolved_path),
                "content": content,
            },
        )
        self._raise_for_tool_error(result, tool_name)
        return self._extract_text_result(result)

    async def execute_terminal_command(
        self,
        command: str,
        cwd: str | None = None,
        timeout_seconds: int = 60,
    ) -> dict[str, Any]:
        session = self._require_session(self._terminal_session, "terminal")
        resolved_cwd = self._resolve_workspace_path(cwd or ".")
        tool_name = self._resolve_tool_name(
            self._terminal_tools,
            ["execute_command", "run_command", "terminal_command"],
        )
        result = await session.call_tool(
            tool_name,
            arguments={
                "command": command,
                "cwd": str(resolved_cwd),
                "timeout_seconds": timeout_seconds,
            },
        )
        self._raise_for_tool_error(result, tool_name)
        if result.structuredContent:
            return dict(result.structuredContent)

        return {
            "command": command,
            "cwd": str(resolved_cwd),
            "stdout": self._extract_text_result(result),
        }

    def as_langgraph_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(
                coroutine=self.read_file,
                name="read_file",
                description="Read File: read a UTF-8 text file from the allowed workspace.",
                args_schema=ReadFileInput,
            ),
            StructuredTool.from_function(
                coroutine=self.write_file,
                name="write_file",
                description="Write File: write a UTF-8 text file inside the allowed workspace.",
                args_schema=WriteFileInput,
            ),
            StructuredTool.from_function(
                coroutine=self.execute_terminal_command,
                name="execute_terminal_command",
                description=(
                    "Execute Terminal Command: run a terminal command with cwd restricted "
                    "to the allowed workspace."
                ),
                args_schema=ExecuteCommandInput,
            ),
        ]

    def _resolve_workspace_path(self, path: str) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.workspace_dir / candidate

        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self.workspace_dir):
            raise WorkspaceSecurityError(
                f"Path '{resolved}' is outside the allowed workspace '{self.workspace_dir}'."
            )
        return resolved

    async def _open_session(self, server: MCPServerConfig) -> ClientSession:
        params = StdioServerParameters(
            command=server.command,
            args=server.args,
            env=server.env,
        )
        read_stream, write_stream = await self._exit_stack.enter_async_context(stdio_client(params))
        session = await self._exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        return session

    async def _list_tool_names(self, session: ClientSession) -> set[str]:
        response = await session.list_tools()
        return {tool.name for tool in response.tools}

    def _require_session(self, session: ClientSession | None, label: str) -> ClientSession:
        if session is None:
            raise RuntimeError(f"The {label} MCP session is not connected yet.")
        return session

    def _resolve_tool_name(self, available_tools: set[str], candidates: list[str]) -> str:
        for candidate in candidates:
            if candidate in available_tools:
                return candidate
        raise RuntimeError(
            f"None of the expected MCP tools are available. Expected one of {candidates}, "
            f"got {sorted(available_tools)}."
        )

    def _raise_for_tool_error(self, result: types.CallToolResult, tool_name: str) -> None:
        if result.isError:
            raise MCPToolExecutionError(
                f"MCP tool '{tool_name}' failed: {self._extract_text_result(result)}"
            )

    def _extract_text_result(self, result: types.CallToolResult) -> str:
        chunks: list[str] = []
        for content in result.content:
            if isinstance(content, types.TextContent):
                chunks.append(content.text)
        if chunks:
            return "\n".join(chunks).strip()
        if result.structuredContent:
            return str(result.structuredContent)
        return ""


def run_async(coro: Awaitable[Any]) -> Any:
    return asyncio.run(coro)
