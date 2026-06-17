# Local Thin Client

This is a VS Code extension boilerplate for a local thin client that talks to a FastAPI backend.

## Features

1. Inline ghost text suggestions via `InlineCompletionItemProvider`
2. React + Tailwind sidebar WebView that streams DeepSeek output over Server-Sent Events
3. Character-by-character rendering for assistant output and reasoning
4. Collapsible `Thinking Process` panes for `<thought>` tags and native Ollama reasoning events
5. Virtualized chat history with `react-window`

## Expected backend contracts

### Inline completion endpoint

`POST /api/v1/editor/inline-completion`

Example request body:

```json
{
  "uri": "file:///path/to/file.py",
  "languageId": "python",
  "prefix": "full document text before cursor",
  "selection": {
    "line": 10,
    "character": 12
  },
  "triggerKind": 1,
  "currentLinePrefix": "def exam"
}
```

Example response body:

```json
{
  "suggestion": "ple_function():",
  "range": {
    "startLine": 10,
    "startCharacter": 12,
    "endLine": 10,
    "endCharacter": 12
  }
}
```

### SSE stream

`POST /api/v1/tasks/stream`

Example request body:

```json
{
  "task": "audit",
  "user_id": "vscode-user",
  "messages": [
    { "role": "user", "content": "Explain this stack trace." }
  ],
  "think": "high"
}
```

Example SSE events:

```json
event: metadata
data: { "task": "audit", "model": "deepseek-r1:7b", "was_summarized": false }

event: thinking
data: { "thinking": "Planning next step..." }

event: token
data: { "content": "Here is the answer..." }

event: done
data: { "done": true, "model": "deepseek-r1:7b" }
```

## Development

```bash
npm install
npm run compile
```

Then press `F5` in VS Code to launch the Extension Development Host.
