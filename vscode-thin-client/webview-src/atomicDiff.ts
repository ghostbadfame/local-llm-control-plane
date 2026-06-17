import type { AtomicDiffBlock, ChatMessage } from "./types";


const ATOMIC_DIFF_PATTERN =
	/FILE:\s*([^\n]+?)\s*\n<<<< SEARCH\n([\s\S]*?)\n====\n([\s\S]*?)\n>>>> REPLACE/g;

const LAST_CHANGE_PATTERN =
	/\b(edit|update|modify|change|fix)\b.*\blast change\b|\blast change\b.*\b(edit|update|modify|change|fix)\b/i;


export function parseAtomicDiffBlocks(text: string): AtomicDiffBlock[] {
	return Array.from(text.matchAll(ATOMIC_DIFF_PATTERN)).map((match) => ({
		filePath: match[1].trim(),
		searchBlock: match[2].replace(/\r\n/g, "\n").replace(/\n$/, ""),
		replaceBlock: match[3].replace(/\r\n/g, "\n").replace(/\n$/, ""),
	}));
}


export function summarizeAtomicDiffs(diffBlocks: AtomicDiffBlock[]): string {
	if (!diffBlocks.length) {
		return "";
	}

	const fileNames = Array.from(
		new Set(diffBlocks.map((block) => block.filePath.split(/[\\/]/).pop() || block.filePath)),
	);
	if (fileNames.length === 1) {
		return `SUCCESS: Updated ${fileNames[0]} with atomic diffs.`;
	}
	return `SUCCESS: Updated ${fileNames.length} files with atomic diffs.`;
}


export function countDiffLines(diffBlocks: AtomicDiffBlock[]): number {
	return diffBlocks.reduce(
		(total, block) =>
			total
			+ block.searchBlock.split("\n").length
			+ block.replaceBlock.split("\n").length,
		0,
	);
}


export function shouldAttachLastChangeContext(prompt: string): boolean {
	return LAST_CHANGE_PATTERN.test(prompt);
}


export function buildLastChangeContext(messages: ChatMessage[]): string | null {
	const lastAtomicMessage = [...messages]
		.reverse()
		.find((message) => message.role === "assistant" && message.diffBlocks?.length);

	if (!lastAtomicMessage?.diffBlocks?.length) {
		return null;
	}

	const blocks = lastAtomicMessage.diffBlocks
		.map((block) =>
			[
				`FILE: ${block.filePath}`,
				"RECENT OLD LINES:",
				block.searchBlock,
				"RECENT NEW LINES:",
				block.replaceBlock,
			].join("\n"),
		)
		.join("\n\n");

	return [
		"Only use the recent modified lines below when the user refers to the last change.",
		blocks,
	].join("\n\n");
}
