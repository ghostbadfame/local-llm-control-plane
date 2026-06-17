import * as vscode from "vscode";


type InlineCompletionApiResponse = {
	suggestion?: string;
	insertText?: string;
	range?: {
		startLine: number;
		startCharacter: number;
		endLine: number;
		endCharacter: number;
	};
};

type SidebarState = {
	connectionStatus: "idle" | "connecting" | "connected" | "disconnected";
	backendBaseUrl: string;
	streamUrl: string;
	defaultTask: "autocomplete" | "search" | "logic" | "audit";
	defaultUserId: string;
	defaultReasoning: boolean;
};


export function activate(context: vscode.ExtensionContext): void {
	const sidebarProvider = new ThinClientSidebarProvider(context.extensionUri);
	const inlineProvider = new BackendInlineCompletionProvider();

	context.subscriptions.push(
		vscode.window.registerWebviewViewProvider(
			ThinClientSidebarProvider.viewType,
			sidebarProvider,
		),
		vscode.languages.registerInlineCompletionItemProvider(
			{ pattern: "**" },
			inlineProvider,
		),
		vscode.commands.registerCommand("localThinClient.openSidebar", async () => {
			await vscode.commands.executeCommand(
				"workbench.view.extension.localThinClient",
			);
		}),
		vscode.workspace.onDidChangeConfiguration((event) => {
			if (event.affectsConfiguration("localThinClient")) {
				sidebarProvider.refresh();
			}
		}),
	);
}


export function deactivate(): void {
}


class BackendInlineCompletionProvider implements vscode.InlineCompletionItemProvider {
	public async provideInlineCompletionItems(
		document: vscode.TextDocument,
		position: vscode.Position,
		context: vscode.InlineCompletionContext,
		token: vscode.CancellationToken,
	): Promise<vscode.InlineCompletionItem[] | vscode.InlineCompletionList> {
		if (!isLanguageEnabled(document.languageId)) {
			return [];
		}

		const requestBody = {
			uri: document.uri.toString(),
			languageId: document.languageId,
			prefix: document.getText(new vscode.Range(new vscode.Position(0, 0), position)),
			selection: {
				line: position.line,
				character: position.character,
			},
			triggerKind: context.triggerKind,
			currentLinePrefix: document.lineAt(position.line).text.slice(0, position.character),
		};

		const controller = new AbortController();
		const timeout = setTimeout(
			() => controller.abort(),
			getRequestTimeoutMs(),
		);
		token.onCancellationRequested(() => controller.abort());

		try {
			const response = await fetch(getInlineCompletionUrl(), {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
				},
				body: JSON.stringify(requestBody),
				signal: controller.signal,
			});

			if (!response.ok) {
				return [];
			}

			const payload = (await response.json()) as InlineCompletionApiResponse;
			const insertText = payload.suggestion ?? payload.insertText ?? "";
			if (!insertText.trim()) {
				return [];
			}

			const replacementRange = payload.range
				? new vscode.Range(
					new vscode.Position(payload.range.startLine, payload.range.startCharacter),
					new vscode.Position(payload.range.endLine, payload.range.endCharacter),
				)
				: new vscode.Range(position, position);

			return [
				new vscode.InlineCompletionItem(insertText, replacementRange),
			];
		} catch {
			return [];
		} finally {
			clearTimeout(timeout);
		}
	}
}


class ThinClientSidebarProvider implements vscode.WebviewViewProvider {
	public static readonly viewType = "localThinClient.sidebar";

	private view?: vscode.WebviewView;

	public constructor(private readonly extensionUri: vscode.Uri) {
	}

	public resolveWebviewView(
		webviewView: vscode.WebviewView,
		_context: vscode.WebviewViewResolveContext,
		_token: vscode.CancellationToken,
	): void {
		this.view = webviewView;
		webviewView.webview.options = {
			enableScripts: true,
			localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, "media")],
		};
		webviewView.webview.html = this.getHtml(webviewView.webview);

		webviewView.webview.onDidReceiveMessage((message: { type: string }) => {
			if (message.type === "ready" || message.type === "reconnect") {
				this.postState();
			}
		});

		this.postState();
	}

	public refresh(): void {
		this.postState();
	}

	private postState(): void {
		if (!this.view) {
			return;
		}

		const state: SidebarState = {
			connectionStatus: "idle",
			backendBaseUrl: getBackendBaseUrl(),
			streamUrl: getStreamUrl(),
			defaultTask: getDefaultTask(),
			defaultUserId: getDefaultUserId(),
			defaultReasoning: getDefaultReasoning(),
		};

		this.view.webview.postMessage({
			type: "config",
			value: state,
		});
	}

	private getHtml(webview: vscode.Webview): string {
		const nonce = getNonce();
		const styleUri = webview.asWebviewUri(
			vscode.Uri.joinPath(this.extensionUri, "media", "webview.css"),
		);
		const scriptUri = webview.asWebviewUri(
			vscode.Uri.joinPath(this.extensionUri, "media", "webview.js"),
		);
		const bootstrapState = JSON.stringify(this.getSidebarState()).replace(/</g, "\\u003c");

		return `<!DOCTYPE html>
<html lang="en">
<head>
	<meta charset="UTF-8" />
	<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource}; script-src 'nonce-${nonce}'; connect-src http: https:; img-src ${webview.cspSource} data:;" />
	<meta name="viewport" content="width=device-width, initial-scale=1.0" />
	<link rel="stylesheet" href="${styleUri}" />
	<title>Fast UI</title>
</head>
<body>
	<div id="root"></div>
	<script nonce="${nonce}">globalThis.__LOCAL_THIN_CLIENT_BOOTSTRAP__ = ${bootstrapState};</script>
	<script nonce="${nonce}" src="${scriptUri}"></script>
</body>
</html>`;
	}

	private getSidebarState(): SidebarState {
		return {
			connectionStatus: "idle",
			backendBaseUrl: getBackendBaseUrl(),
			streamUrl: getStreamUrl(),
			defaultTask: getDefaultTask(),
			defaultUserId: getDefaultUserId(),
			defaultReasoning: getDefaultReasoning(),
		};
	}
}


function getConfig(): vscode.WorkspaceConfiguration {
	return vscode.workspace.getConfiguration("localThinClient");
}


function getBackendBaseUrl(): string {
	return String(getConfig().get("backendBaseUrl", "http://127.0.0.1:8000")).replace(/\/$/, "");
}


function getInlineCompletionUrl(): string {
	return `${getBackendBaseUrl()}${getConfig().get("inlineCompletionPath", "/api/v1/editor/inline-completion")}`;
}


function getStreamUrl(): string {
	const baseUrl = getBackendBaseUrl();
	const streamPath = String(getConfig().get("streamPath", "/api/v1/tasks/stream"));
	const url = new URL(baseUrl);
	url.pathname = streamPath;
	url.search = "";
	url.hash = "";
	return url.toString();
}


function getDefaultTask(): SidebarState["defaultTask"] {
	return getConfig().get<SidebarState["defaultTask"]>("defaultTask", "audit");
}


function getDefaultUserId(): string {
	return String(getConfig().get("defaultUserId", "vscode-user"));
}


function getDefaultReasoning(): boolean {
	return Boolean(getConfig().get("defaultReasoning", true));
}


function getRequestTimeoutMs(): number {
	return Number(getConfig().get("requestTimeoutMs", 2500));
}


function isLanguageEnabled(languageId: string): boolean {
	const enabled = getConfig().get<string[]>("enabledLanguages", []);
	return enabled.includes(languageId);
}


function getNonce(): string {
	const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
	let nonce = "";
	for (let index = 0; index < 16; index += 1) {
		nonce += chars.charAt(Math.floor(Math.random() * chars.length));
	}
	return nonce;
}
