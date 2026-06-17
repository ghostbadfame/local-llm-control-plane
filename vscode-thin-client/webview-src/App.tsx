import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { CSSProperties, FormEvent } from "react";
import { VariableSizeList } from "react-window";

import {
	buildLastChangeContext,
	countDiffLines,
	parseAtomicDiffBlocks,
	shouldAttachLastChangeContext,
	summarizeAtomicDiffs,
} from "./atomicDiff";
import { ThoughtTagParser, type StreamSegment } from "./streaming";
import type {
	AtomicDiffBlock,
	ChatMessage,
	ExtensionMessage,
	PersistedState,
	SidebarConfig,
	StreamStatus,
	TaskKind,
	VsCodeApi,
} from "./types";


type QueuedSegment = StreamSegment & {
	messageId: string;
};

type SsePayload = Record<string, unknown>;

const DEFAULT_CONFIG: SidebarConfig = {
	connectionStatus: "idle",
	backendBaseUrl: "http://127.0.0.1:8000",
	streamUrl: "http://127.0.0.1:8000/api/v1/tasks/stream",
	defaultTask: "audit",
	defaultUserId: "vscode-user",
	defaultReasoning: true,
};

const TASK_OPTIONS: Array<{ value: TaskKind; label: string }> = [
	{ value: "audit", label: "Auditor" },
	{ value: "logic", label: "Logic" },
	{ value: "search", label: "Scout Search" },
	{ value: "autocomplete", label: "Scout Complete" },
];

const vscodeApi =
	typeof acquireVsCodeApi === "function"
		? acquireVsCodeApi<PersistedState>()
		: undefined;


function createId(): string {
	if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
		return crypto.randomUUID();
	}
	return `msg-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}


function estimateTextLines(text: string, width: number): number {
	if (!text) {
		return 1;
	}

	const usableWidth = Math.max(width - 72, 180);
	const charactersPerLine = Math.max(20, Math.floor(usableWidth / 7));
	return text
		.split("\n")
		.reduce((count, line) => count + Math.max(1, Math.ceil(line.length / charactersPerLine)), 0);
}


function estimateMessageHeight(message: ChatMessage, width: number): number {
	const contentLines = estimateTextLines(message.content || " ", width);
	let height = 72 + contentLines * 20;

	if (message.thinking) {
		height += 48;
		if (message.reasoningOpen) {
			height += estimateTextLines(message.thinking, width) * 18 + 24;
		}
	}

	if (message.model || message.error || message.wasSummarized) {
		height += 28;
	}

	if (message.diffBlocks?.length) {
		height += 64 + countDiffLines(message.diffBlocks) * 16;
	}

	return Math.max(88, height);
}


function getInitialState(): PersistedState {
	const bootstrap = window.__LOCAL_THIN_CLIENT_BOOTSTRAP__ ?? DEFAULT_CONFIG;
	const persisted = vscodeApi?.getState();
	return {
		messages: persisted?.messages ?? [],
		draft: persisted?.draft ?? "",
		task: persisted?.task ?? bootstrap.defaultTask,
		userId: persisted?.userId ?? bootstrap.defaultUserId,
		reasoningEnabled: persisted?.reasoningEnabled ?? bootstrap.defaultReasoning,
	};
}


function getStatusCopy(status: StreamStatus): string {
	switch (status) {
		case "connecting":
			return "Connecting";
		case "streaming":
			return "Streaming";
		case "done":
			return "Ready";
		case "error":
			return "Needs attention";
		default:
			return "Idle";
	}
}


function parseSseFrame(frame: string): { event: string; payload: SsePayload } | null {
	const eventLines = frame
		.split(/\r?\n/)
		.map((line) => line.trimEnd())
		.filter(Boolean);

	let eventName = "message";
	const dataLines: string[] = [];

	for (const line of eventLines) {
		if (line.startsWith("event:")) {
			eventName = line.slice("event:".length).trim();
		}
		if (line.startsWith("data:")) {
			dataLines.push(line.slice("data:".length).trim());
		}
	}

	if (!dataLines.length) {
		return null;
	}

	return {
		event: eventName,
		payload: JSON.parse(dataLines.join("\n")) as SsePayload,
	};
}


export function App(): JSX.Element {
	const initialState = getInitialState();
	const [config, setConfig] = useState<SidebarConfig>(
		window.__LOCAL_THIN_CLIENT_BOOTSTRAP__ ?? DEFAULT_CONFIG,
	);
	const [messages, setMessages] = useState<ChatMessage[]>(initialState.messages);
	const [draft, setDraft] = useState(initialState.draft);
	const [task, setTask] = useState<TaskKind>(initialState.task);
	const [userId, setUserId] = useState(initialState.userId);
	const [reasoningEnabled, setReasoningEnabled] = useState(initialState.reasoningEnabled);
	const [status, setStatus] = useState<StreamStatus>("idle");
	const [listSize, setListSize] = useState({ width: 320, height: 320 });

	const listHostRef = useRef<HTMLDivElement | null>(null);
	const listRef = useRef<VariableSizeList | null>(null);
	const parserRef = useRef(new ThoughtTagParser());
	const queueRef = useRef<QueuedSegment[]>([]);
	const animationFrameRef = useRef<number | null>(null);
	const streamControllerRef = useRef<AbortController | null>(null);

	useEffect(() => {
		vscodeApi?.setState({
			messages,
			draft,
			task,
			userId,
			reasoningEnabled,
		});
	}, [draft, messages, reasoningEnabled, task, userId]);

	useEffect(() => {
		const handleMessage = (event: MessageEvent<ExtensionMessage>) => {
			if (event.data.type !== "config") {
				return;
			}

			setConfig(event.data.value);
		};

		window.addEventListener("message", handleMessage);
		vscodeApi?.postMessage({ type: "ready" });

		return () => {
			window.removeEventListener("message", handleMessage);
		};
	}, []);

	useLayoutEffect(() => {
		const node = listHostRef.current;
		if (!node) {
			return;
		}

		const observer = new ResizeObserver((entries) => {
			const next = entries[0]?.contentRect;
			if (!next) {
				return;
			}

			setListSize({
				width: next.width,
				height: next.height,
			});
		});

		observer.observe(node);
		return () => observer.disconnect();
	}, []);

	useEffect(() => {
		listRef.current?.resetAfterIndex(0);
		if (messages.length > 0) {
			listRef.current?.scrollToItem(messages.length - 1, "end");
		}
	}, [messages, listSize.width]);

	useEffect(() => {
		return () => {
			if (animationFrameRef.current !== null) {
				cancelAnimationFrame(animationFrameRef.current);
			}
			streamControllerRef.current?.abort();
		};
	}, []);

	function scheduleQueuePump(): void {
		if (animationFrameRef.current !== null) {
			return;
		}

		const pump = () => {
			const nextSegment = queueRef.current[0];
			if (!nextSegment) {
				animationFrameRef.current = null;
				return;
			}

			const chunk = nextSegment.text.slice(0, 3);
			nextSegment.text = nextSegment.text.slice(3);
			setMessages((currentMessages) =>
				currentMessages.map((message) => {
					if (message.id !== nextSegment.messageId) {
						return message;
					}
					return nextSegment.channel === "thinking"
						? { ...message, thinking: `${message.thinking}${chunk}` }
						: { ...message, content: `${message.content}${chunk}` };
				}),
			);

			if (!nextSegment.text) {
				queueRef.current.shift();
			}

			animationFrameRef.current = requestAnimationFrame(pump);
		};

		animationFrameRef.current = requestAnimationFrame(pump);
	}

	function enqueueSegments(messageId: string, segments: StreamSegment[]): void {
		for (const segment of segments) {
			if (!segment.text) {
				continue;
			}
			queueRef.current.push({
				messageId,
				channel: segment.channel,
				text: segment.text,
			});
		}
		scheduleQueuePump();
	}

	function updateAssistantMessage(
		messageId: string,
		update: (message: ChatMessage) => ChatMessage,
	): void {
		setMessages((currentMessages) =>
			currentMessages.map((message) =>
				message.id === messageId ? update(message) : message,
			),
		);
	}

	function compactAtomicMessage(messageId: string, rawContent?: string): void {
		queueRef.current = queueRef.current.filter(
			(segment) => !(segment.messageId === messageId && segment.channel === "content"),
		);
		setMessages((currentMessages) =>
			currentMessages.map((message) => {
				if (message.id !== messageId) {
					return message;
				}

				const diffSource = rawContent ?? message.content;
				const diffBlocks = parseAtomicDiffBlocks(diffSource);
				if (!diffBlocks.length) {
					return message;
				}

				const summary = summarizeAtomicDiffs(diffBlocks);
				return {
					...message,
					diffBlocks,
					compactSummary: summary,
					content: summary,
				};
			}),
		);
	}

	function toggleReasoning(messageId: string): void {
		updateAssistantMessage(messageId, (message) => ({
			...message,
			reasoningOpen: !message.reasoningOpen,
		}));
	}

	function clearConversation(): void {
		streamControllerRef.current?.abort();
		queueRef.current = [];
		if (animationFrameRef.current !== null) {
			cancelAnimationFrame(animationFrameRef.current);
			animationFrameRef.current = null;
		}
		setMessages([]);
		setStatus("idle");
	}

	async function startStream(userPrompt: string, assistantMessageId: string): Promise<void> {
		parserRef.current = new ThoughtTagParser();
		streamControllerRef.current?.abort();
		const controller = new AbortController();
		streamControllerRef.current = controller;
		setStatus("connecting");

		const conversation: Array<{
			role: "system" | "user" | "assistant";
			content: string;
		}> = [
			...messages.map((message) => ({
				role: message.role,
				content: message.compactSummary ?? message.content,
			})),
		];
		const lastChangeContext = shouldAttachLastChangeContext(userPrompt)
			? buildLastChangeContext(messages)
			: null;
		if (lastChangeContext) {
			conversation.push({
				role: "system",
				content: lastChangeContext,
			});
		}
		conversation.push({ role: "user", content: userPrompt });

		const response = await fetch(config.streamUrl, {
			method: "POST",
			headers: {
				"Content-Type": "application/json",
			},
			body: JSON.stringify({
				task,
				user_id: userId.trim() || config.defaultUserId,
				messages: conversation,
				think: reasoningEnabled ? "high" : false,
			}),
			signal: controller.signal,
		});

		if (!response.ok || !response.body) {
			throw new Error(`Backend returned ${response.status}.`);
		}

		setStatus("streaming");
		const reader = response.body.getReader();
		const decoder = new TextDecoder();
		let buffer = "";
		let rawAssistantContent = "";

		while (true) {
			const { done, value } = await reader.read();
			if (done) {
				break;
			}

			buffer += decoder.decode(value, { stream: true });
			buffer = buffer.replace(/\r\n/g, "\n");

			while (buffer.includes("\n\n")) {
				const boundary = buffer.indexOf("\n\n");
				const frame = buffer.slice(0, boundary);
				buffer = buffer.slice(boundary + 2);

				const parsedFrame = parseSseFrame(frame);
				if (!parsedFrame) {
					continue;
				}

				if (parsedFrame.event === "metadata") {
					updateAssistantMessage(assistantMessageId, (message) => ({
						...message,
						model: String(parsedFrame.payload.model ?? message.model ?? ""),
						promptTokensSent: Number(parsedFrame.payload.prompt_tokens_sent ?? 0),
						wasSummarized: Boolean(parsedFrame.payload.was_summarized),
						summaryModel:
							typeof parsedFrame.payload.summary_model === "string"
								? parsedFrame.payload.summary_model
								: null,
					}));
					continue;
				}

				if (parsedFrame.event === "thinking") {
					enqueueSegments(assistantMessageId, [
						{ channel: "thinking", text: String(parsedFrame.payload.thinking ?? "") },
					]);
					continue;
				}

				if (parsedFrame.event === "token") {
					rawAssistantContent += String(parsedFrame.payload.content ?? "");
					enqueueSegments(
						assistantMessageId,
						parserRef.current.consume(String(parsedFrame.payload.content ?? "")),
					);
					continue;
				}

				if (parsedFrame.event === "done") {
					enqueueSegments(assistantMessageId, parserRef.current.flushRemainder());
					updateAssistantMessage(assistantMessageId, (message) => ({
						...message,
						status: "done",
						model:
							typeof parsedFrame.payload.model === "string"
								? parsedFrame.payload.model
								: message.model,
					}));
					compactAtomicMessage(assistantMessageId, rawAssistantContent);
					setStatus("done");
					continue;
				}

				if (parsedFrame.event === "error") {
					enqueueSegments(assistantMessageId, parserRef.current.flushRemainder());
					const detail = String(parsedFrame.payload.detail ?? "Unknown stream error.");
					updateAssistantMessage(assistantMessageId, (message) => ({
						...message,
						status: "error",
						error: detail,
					}));
					setStatus("error");
				}
			}
		}

		enqueueSegments(assistantMessageId, parserRef.current.flushRemainder());
		updateAssistantMessage(assistantMessageId, (message) => ({
			...message,
			status: message.status === "error" ? "error" : "done",
		}));
		compactAtomicMessage(assistantMessageId, rawAssistantContent);
		setStatus("done");
	}

	async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
		event.preventDefault();
		const userPrompt = draft.trim();
		if (!userPrompt || status === "connecting" || status === "streaming") {
			return;
		}

		const userMessage: ChatMessage = {
			id: createId(),
			role: "user",
			content: userPrompt,
			thinking: "",
			reasoningOpen: false,
			status: "done",
			createdAt: new Date().toISOString(),
		};
		const assistantMessageId = createId();
		const assistantMessage: ChatMessage = {
			id: assistantMessageId,
			role: "assistant",
			content: "",
			thinking: "",
			reasoningOpen: true,
			status: "streaming",
			createdAt: new Date().toISOString(),
		};

		setDraft("");
		setMessages((currentMessages) => [...currentMessages, userMessage, assistantMessage]);

		try {
			await startStream(userPrompt, assistantMessageId);
		} catch (error) {
			if (error instanceof DOMException && error.name === "AbortError") {
				updateAssistantMessage(assistantMessageId, (message) => ({
					...message,
					status: "done",
				}));
				setStatus("done");
				return;
			}

			const detail =
				error instanceof Error ? error.message : "Could not reach the local backend.";
			updateAssistantMessage(assistantMessageId, (message) => ({
				...message,
				status: "error",
				error: detail,
			}));
			setStatus("error");
		}
	}

	function stopStream(): void {
		streamControllerRef.current?.abort();
		setStatus("done");
	}

	function renderMessageRow({
		index,
		style,
	}: {
		index: number;
		style: CSSProperties;
	}): JSX.Element {
		const message = messages[index];
		const isAssistant = message.role === "assistant";

		return (
			<div style={style} className="px-2 pb-3">
				<div
					className={`rounded-2xl border px-4 py-3 shadow-[0_14px_36px_rgba(0,0,0,0.08)] ${
						isAssistant
							? "mr-2 border-[color:var(--vscode-panel-border)] bg-[color:color-mix(in_srgb,var(--vscode-editor-background)_86%,var(--vscode-textLink-foreground)_14%)] text-[var(--vscode-editor-foreground)]"
							: "ml-8 border-[color:var(--vscode-inputOption-activeBorder)] bg-[color:color-mix(in_srgb,var(--vscode-button-background)_28%,var(--vscode-editor-background)_72%)] text-[var(--vscode-editor-foreground)]"
					}`}
				>
					<div className="mb-2 flex items-center justify-between text-[11px] uppercase tracking-[0.18em] text-[var(--vscode-descriptionForeground)]">
						<span>{isAssistant ? "Assistant" : "You"}</span>
						<span>{new Date(message.createdAt).toLocaleTimeString()}</span>
					</div>

					<div className="whitespace-pre-wrap break-words font-[var(--vscode-editor-font-family)] text-[13px] leading-6">
						{message.content || (message.status === "streaming" ? "..." : "")}
					</div>

					{isAssistant && message.diffBlocks?.length ? (
						<div className="mt-3 space-y-3">
							{message.diffBlocks.map((block: AtomicDiffBlock, blockIndex: number) => (
								<div
									key={`${message.id}-${block.filePath}-${blockIndex}`}
									className="rounded-2xl border border-[color:var(--vscode-panel-border)] bg-[color:color-mix(in_srgb,var(--vscode-editor-background)_95%,transparent)]"
								>
									<div className="border-b border-[color:var(--vscode-panel-border)] px-3 py-2 text-[12px] font-semibold text-[var(--vscode-editor-foreground)]">
										{block.filePath}
									</div>
									<div className="grid gap-3 px-3 py-3">
										<div className="rounded-xl border border-[color:var(--vscode-errorForeground)] bg-[color:color-mix(in_srgb,var(--vscode-editor-background)_90%,var(--vscode-errorForeground)_10%)]">
											<div className="border-b border-[color:var(--vscode-errorForeground)] px-3 py-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-[var(--vscode-errorForeground)]">
												Search
											</div>
											<pre className="m-0 overflow-x-auto whitespace-pre-wrap break-words px-3 py-3 font-[var(--vscode-editor-font-family)] text-[12px] leading-5 text-[var(--vscode-editor-foreground)]">
												{block.searchBlock}
											</pre>
										</div>
										<div className="rounded-xl border border-[color:var(--vscode-terminal-ansiGreen)] bg-[color:color-mix(in_srgb,var(--vscode-editor-background)_90%,var(--vscode-terminal-ansiGreen)_10%)]">
											<div className="border-b border-[color:var(--vscode-terminal-ansiGreen)] px-3 py-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-[var(--vscode-terminal-ansiGreen)]">
												Replace
											</div>
											<pre className="m-0 overflow-x-auto whitespace-pre-wrap break-words px-3 py-3 font-[var(--vscode-editor-font-family)] text-[12px] leading-5 text-[var(--vscode-editor-foreground)]">
												{block.replaceBlock}
											</pre>
										</div>
									</div>
								</div>
							))}
						</div>
					) : null}

					{isAssistant && message.thinking ? (
						<div className="mt-3 rounded-2xl border border-[color:var(--vscode-panel-border)] bg-[color:color-mix(in_srgb,var(--vscode-editor-background)_92%,var(--vscode-terminal-ansiYellow)_8%)]">
							<button
								type="button"
								className="flex w-full items-center justify-between px-3 py-2 text-left text-[12px] font-semibold text-[var(--vscode-editor-foreground)]"
								onClick={() => toggleReasoning(message.id)}
							>
								<span>Thinking Process</span>
								<span>{message.reasoningOpen ? "Hide" : "Show"}</span>
							</button>
							{message.reasoningOpen ? (
								<div className="border-t border-[color:var(--vscode-panel-border)] px-3 py-3 text-[12px] leading-5 text-[var(--vscode-descriptionForeground)]">
									<div className="whitespace-pre-wrap break-words font-[var(--vscode-editor-font-family)]">
										{message.thinking}
									</div>
								</div>
							) : null}
						</div>
					) : null}

					{isAssistant && (message.model || message.wasSummarized || message.error) ? (
						<div className="mt-3 flex flex-wrap gap-2 text-[11px] text-[var(--vscode-descriptionForeground)]">
							{message.model ? (
								<span className="rounded-full border border-[color:var(--vscode-panel-border)] px-2 py-1">
									{message.model}
								</span>
							) : null}
							{message.wasSummarized ? (
								<span className="rounded-full border border-[color:var(--vscode-panel-border)] px-2 py-1">
									Summarized via {message.summaryModel ?? "1.5B"}
								</span>
							) : null}
							{message.promptTokensSent ? (
								<span className="rounded-full border border-[color:var(--vscode-panel-border)] px-2 py-1">
									{message.promptTokensSent} tokens sent
								</span>
							) : null}
							{message.error ? (
								<span className="rounded-full border border-[color:var(--vscode-errorForeground)] px-2 py-1 text-[var(--vscode-errorForeground)]">
									{message.error}
								</span>
							) : null}
						</div>
					) : null}
				</div>
			</div>
		);
	}

	return (
		<div className="flex h-full flex-col gap-3 px-3 py-3 text-[var(--vscode-foreground)]">
			<section className="rounded-3xl border border-[color:var(--vscode-panel-border)] bg-[color:color-mix(in_srgb,var(--vscode-sideBar-background)_82%,var(--vscode-editor-background)_18%)] p-4 shadow-[0_22px_50px_rgba(0,0,0,0.12)]">
				<div className="flex items-start justify-between gap-3">
					<div>
						<p className="m-0 text-[11px] uppercase tracking-[0.22em] text-[var(--vscode-descriptionForeground)]">
							Fast UI
						</p>
						<h1 className="m-0 mt-1 text-lg font-semibold text-[var(--vscode-editor-foreground)]">
							Zero-Lag DeepSeek Stream
						</h1>
					</div>
					<div
						className={`rounded-full border px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.18em] ${
							status === "error"
								? "border-[color:var(--vscode-errorForeground)] text-[var(--vscode-errorForeground)]"
								: status === "streaming"
									? "border-[color:var(--vscode-terminal-ansiGreen)] text-[var(--vscode-terminal-ansiGreen)]"
									: "border-[color:var(--vscode-panel-border)] text-[var(--vscode-descriptionForeground)]"
						}`}
					>
						{getStatusCopy(status)}
					</div>
				</div>

				<div className="mt-4 grid grid-cols-2 gap-2 text-[12px]">
					<label className="flex flex-col gap-1">
						<span className="text-[var(--vscode-descriptionForeground)]">Task</span>
						<select
							value={task}
							onChange={(event) => setTask(event.target.value as TaskKind)}
							className="rounded-xl border border-[color:var(--vscode-input-border)] bg-[var(--vscode-input-background)] px-3 py-2 text-[var(--vscode-input-foreground)] outline-none"
						>
							{TASK_OPTIONS.map((option) => (
								<option key={option.value} value={option.value}>
									{option.label}
								</option>
							))}
						</select>
					</label>

					<label className="flex flex-col gap-1">
						<span className="text-[var(--vscode-descriptionForeground)]">User</span>
						<input
							value={userId}
							onChange={(event) => setUserId(event.target.value)}
							className="rounded-xl border border-[color:var(--vscode-input-border)] bg-[var(--vscode-input-background)] px-3 py-2 text-[var(--vscode-input-foreground)] outline-none"
							placeholder={config.defaultUserId}
						/>
					</label>
				</div>

				<div className="mt-3 flex items-center justify-between gap-3 text-[12px] text-[var(--vscode-descriptionForeground)]">
					<label className="flex items-center gap-2">
						<input
							type="checkbox"
							checked={reasoningEnabled}
							onChange={(event) => setReasoningEnabled(event.target.checked)}
						/>
						<span>Capture reasoning</span>
					</label>
					<button
						type="button"
						onClick={clearConversation}
						className="rounded-full border border-[color:var(--vscode-panel-border)] px-3 py-1.5 text-[var(--vscode-editor-foreground)]"
					>
						Clear
					</button>
				</div>

				<div className="mt-3 rounded-2xl border border-[color:var(--vscode-panel-border)] bg-[color:color-mix(in_srgb,var(--vscode-editor-background)_90%,transparent)] px-3 py-2 text-[11px] text-[var(--vscode-descriptionForeground)]">
					<div className="truncate">Backend: {config.backendBaseUrl}</div>
					<div className="truncate">SSE: {config.streamUrl}</div>
				</div>
			</section>

			<section className="min-h-0 flex-1 overflow-hidden rounded-3xl border border-[color:var(--vscode-panel-border)] bg-[color:color-mix(in_srgb,var(--vscode-editor-background)_94%,transparent)]">
				<div ref={listHostRef} className="h-full min-h-0">
					{messages.length ? (
						<VariableSizeList
							ref={listRef}
							height={listSize.height}
							width={listSize.width}
							itemCount={messages.length}
							itemSize={(index: number) =>
								estimateMessageHeight(messages[index], listSize.width)
							}
						>
							{renderMessageRow}
						</VariableSizeList>
					) : (
						<div className="flex h-full items-center justify-center px-6 text-center text-[13px] leading-6 text-[var(--vscode-descriptionForeground)]">
							Start a prompt to see character streaming, collapsible reasoning, and a virtualized chat timeline.
						</div>
					)}
				</div>
			</section>

			<form onSubmit={handleSubmit} className="rounded-3xl border border-[color:var(--vscode-panel-border)] bg-[color:color-mix(in_srgb,var(--vscode-sideBar-background)_84%,var(--vscode-editor-background)_16%)] p-3">
				<textarea
					value={draft}
					onChange={(event) => setDraft(event.target.value)}
					rows={4}
					placeholder="Ask the Auditor to debug, refactor, or explain..."
					className="min-h-28 w-full resize-y rounded-2xl border border-[color:var(--vscode-input-border)] bg-[var(--vscode-input-background)] px-3 py-3 text-[13px] leading-6 text-[var(--vscode-input-foreground)] outline-none"
				/>
				<div className="mt-3 flex items-center justify-between gap-3">
					<div className="text-[11px] text-[var(--vscode-descriptionForeground)]">
						Streams from FastAPI over SSE and peels {"<thought>"} tags into the reasoning box.
					</div>
					<div className="flex items-center gap-2">
						{status === "streaming" || status === "connecting" ? (
							<button
								type="button"
								onClick={stopStream}
								className="rounded-full border border-[color:var(--vscode-errorForeground)] px-4 py-2 text-[var(--vscode-errorForeground)]"
							>
								Stop
							</button>
						) : null}
						<button
							type="submit"
							className="rounded-full bg-[var(--vscode-button-background)] px-4 py-2 font-semibold text-[var(--vscode-button-foreground)] transition hover:bg-[var(--vscode-button-hoverBackground)] disabled:cursor-not-allowed disabled:opacity-60"
							disabled={!draft.trim()}
						>
							Send
						</button>
					</div>
				</div>
			</form>
		</div>
	);
}
