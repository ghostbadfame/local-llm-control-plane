export type TaskKind = "autocomplete" | "search" | "logic" | "audit";

export type SidebarConfig = {
	connectionStatus: "idle" | "connecting" | "connected" | "disconnected";
	backendBaseUrl: string;
	streamUrl: string;
	defaultTask: TaskKind;
	defaultUserId: string;
	defaultReasoning: boolean;
};

export type StreamStatus = "idle" | "connecting" | "streaming" | "done" | "error";

export type MessageRole = "user" | "assistant";

export type AtomicDiffBlock = {
	filePath: string;
	searchBlock: string;
	replaceBlock: string;
};

export type ChatMessage = {
	id: string;
	role: MessageRole;
	content: string;
	thinking: string;
	reasoningOpen: boolean;
	status: "done" | "streaming" | "error";
	model?: string;
	error?: string;
	wasSummarized?: boolean;
	summaryModel?: string | null;
	promptTokensSent?: number;
	diffBlocks?: AtomicDiffBlock[];
	compactSummary?: string;
	createdAt: string;
};

export type PersistedState = {
	messages: ChatMessage[];
	draft: string;
	task: TaskKind;
	userId: string;
	reasoningEnabled: boolean;
};

export type ExtensionMessage = {
	type: "config";
	value: SidebarConfig;
};

export type VsCodeApi<State> = {
	postMessage(message: unknown): void;
	getState(): State | undefined;
	setState(state: State): void;
};

declare global {
	interface Window {
		__LOCAL_THIN_CLIENT_BOOTSTRAP__?: SidebarConfig;
	}

	function acquireVsCodeApi<State>(): VsCodeApi<State>;
}
