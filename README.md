# Ollama Router FastAPI Backend

Small FastAPI backend that routes local Ollama requests between:

- `qwen2.5-coder:1.5b` for fast tasks like autocomplete and search as "The Scout"
- `deepseek-r1:7b` for heavy tasks like logic and auditing as "The Auditor"

The heavy route defaults to `keep_alive = false`, which sends `keep_alive: 0` to Ollama so the model unloads as soon as the response finishes. That helps free VRAM immediately on smaller GPUs like a 6GB card.

Requests also pass through a `TokenGovernor` that estimates prompt size with `tiktoken`. If a request exceeds 4,000 tokens, the backend automatically uses the `qwen2.5-coder:1.5b` model to summarize older context before forwarding the final request to Ollama. Every model call is logged to SQLite with timestamp, model, input tokens, output tokens, and latency for the user dashboard.

For code editing, the backend also supports an atomic diff workflow. Instead of re-sending whole files to the heavy model, it can isolate the relevant function or class, ask the Auditor for `FILE / SEARCH / REPLACE` blocks only, and apply those diffs locally inside the workspace.

Streaming endpoints use Server-Sent Events (SSE) over `StreamingResponse`, so the UI can render tokens as soon as Ollama produces them.

The repo also includes a Scout RAG module for code search. It indexes a local code folder into ChromaDB with local Ollama embeddings from `nomic-embed-text`, and it uses code-aware chunking based on function and class definitions instead of plain line windows.

It also includes an MCP workspace connector for LangGraph-style agents. The connector can talk to the official MCP Filesystem server and a local terminal MCP server, while restricting file access to a single workspace directory.

For lower-overhead local execution, the repo also includes a direct Python workspace toolset in `app/direct_workspace_tools.py` with `run_command()` and `apply_diff()` helpers restricted to `WORKSPACE_ROOT`.

## Setup

```bash
uv sync
copy .env.example .env
```

Make sure Ollama is running locally and the models are available:

```bash
ollama pull qwen2.5-coder:1.5b
ollama pull deepseek-r1:7b
ollama pull nomic-embed-text
```

## Run

```bash
uv run uvicorn app.main:app --reload
```

The API will start on `http://127.0.0.1:8000`.

## Routing Rules

- `autocomplete` -> `qwen2.5-coder:1.5b`
- `search` -> `qwen2.5-coder:1.5b`
- `logic` -> `deepseek-r1:7b`
- `audit` -> `deepseek-r1:7b`

Fast tasks keep the model warm by default. Heavy tasks default to unloading immediately unless you set `keep_alive: true`.

## Endpoints

- `GET /health`
- `GET /api/v1/models`
- `GET /api/v1/models/running`
- `GET /usage`
- `POST /api/v1/tasks`
- `POST /api/v1/tasks/autocomplete`
- `POST /api/v1/tasks/autocomplete/stream`
- `POST /api/v1/tasks/search`
- `POST /api/v1/tasks/search/stream`
- `POST /api/v1/tasks/logic`
- `POST /api/v1/tasks/logic/stream`
- `POST /api/v1/tasks/audit`
- `POST /api/v1/tasks/audit/stream`
- `POST /api/v1/tasks/stream`
- `POST /api/v1/edits/atomic`
- `POST /api/v1/edits/apply-diff`

## Environment

Main environment variables:

- `TOKEN_LIMIT=4000`
- `TOKEN_ENCODING=cl100k_base`
- `TOKEN_RECENT_MESSAGES_TO_KEEP=4`
- `SUMMARY_MODEL=qwen2.5-coder:1.5b`
- `SUMMARY_KEEP_ALIVE=3m`
- `TOKEN_USAGE_DB_PATH=token_usage.db`
- `WORKSPACE_ROOT=.`
- `ATOMIC_CONTEXT_MAX_LINES=160`

The SQLite schema lives in `db/schema.sql`.

## Example Requests

Generic routed request:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/tasks ^
  -H "Content-Type: application/json" ^
  -d "{\"task\":\"autocomplete\",\"user_id\":\"alice\",\"prompt\":\"Write a Python function to reverse a list.\"}"
```

Heavy request with immediate unload after completion:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/tasks/audit ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":\"alice\",\"prompt\":\"Audit this SQL query for injection risks.\",\"keep_alive\":false}"
```

Heavy request that stays warm temporarily:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/tasks/logic ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":\"alice\",\"prompt\":\"Reason through this dependency graph.\",\"keep_alive\":true,\"keep_alive_ttl\":\"3m\"}"
```

Streaming request with SSE:

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/tasks/logic/stream ^
  -H "Content-Type: application/json" ^
  -H "Accept: text/event-stream" ^
  -d "{\"user_id\":\"alice\",\"prompt\":\"Debug this async deadlock and explain the root cause.\"}"
```

Usage dashboard request:

```bash
curl "http://127.0.0.1:8000/usage?user_id=alice"
```

Atomic edit request:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/edits/atomic ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":\"alice\",\"file_path\":\"app/service.py\",\"symbol\":\"run_task\",\"instructions\":\"Add a guard so empty assistant content returns a clearer fallback.\",\"apply_changes\":true}"
```

Manual diff apply request:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/edits/apply-diff ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":\"alice\",\"diff_text\":\"FILE: app/example.py\n<<<< SEARCH\nold_line = 1\n====\nold_line = 2\n>>>> REPLACE\"}"
```

Scout RAG indexing:

```bash
uv run python -m app.scout_rag --code-dir . index --reset
```

Scout RAG search:

```bash
uv run python -m app.scout_rag --code-dir . search --query "Where is Ollama streaming implemented?" --k 5
```

MCP workspace connector example:

```python
import asyncio

from app.mcp_workspace_client import MCPWorkspaceClient


async def main() -> None:
    async with MCPWorkspaceClient(workspace_dir=".") as client:
        content = await client.read_file("README.md")
        await client.write_file("notes.txt", content[:200])
        result = await client.execute_terminal_command("dir", cwd=".")
        print(result["stdout"])


asyncio.run(main())
```

## Response Shape

Responses include:

- the selected task and model
- the resolved `keep_alive` behavior
- original and final prompt token counts
- whether summarization ran and which model handled it
- assistant content and optional thinking output
- Ollama timing metrics such as `load_duration` and `eval_duration`

Streaming SSE events include:

- `metadata` with model and token-governor details
- `token` with incremental output chunks
- `thinking` when Ollama returns reasoning text
- `done` with final timing metrics
- `error` if streaming fails mid-response

The `/usage` endpoint returns daily and total token consumption for the requested user.

## Atomic Editing

The atomic edit path lives in `app/edit_service.py`.

- `AtomicEditService` selects a narrow code snippet from the target file using code-aware chunking rather than forwarding the entire file.
- `app/atomic_edit.py` parses `FILE / SEARCH / REPLACE` blocks and applies them safely inside `WORKSPACE_ROOT`.
- `app/context_governor.py` compacts prior diff-heavy assistant messages into short success summaries and preserves only the recent changed lines when the user asks to edit the last change.
- The VS Code webview can now collapse large patch output into a summary while rendering a red/green diff card instead of dumping the full generated code back into chat history.

## Scout RAG

The Scout module lives in `app/scout_rag.py`.

- `ScoutCodeRAG.index_codebase()` indexes a local code folder into ChromaDB.
- `CodeAwareChunker` splits Python by AST function/class definitions and uses declaration-aware heuristics for common non-Python code files.
- `ScoutCodeRAG.search()` returns relevant code snippets with file path, symbol name, and line numbers so the Scout agent can search the repo quickly.

## MCP Connector

The MCP connector lives in `app/mcp_workspace_client.py`.

- `MCPWorkspaceClient` connects to MCP servers over stdio.
- The filesystem side defaults to `@modelcontextprotocol/server-filesystem` and is restricted to the configured workspace path.
- The terminal side defaults to the bundled `app.mcp_terminal_server` and executes commands with `cwd` restricted to the workspace.
- `MCPWorkspaceClient.as_langgraph_tools()` returns LangChain-compatible tools that a LangGraph agent can bind directly.
