export type StreamSegment = {
	channel: "content" | "thinking";
	text: string;
};

const OPEN_TAG = "<thought>";
const CLOSE_TAG = "</thought>";

function longestPrefixSuffix(text: string, target: string): number {
	const maxLength = Math.min(text.length, target.length - 1);
	for (let length = maxLength; length > 0; length -= 1) {
		if (text.endsWith(target.slice(0, length))) {
			return length;
		}
	}
	return 0;
}

export class ThoughtTagParser {
	private mode: "content" | "thinking" = "content";

	private carry = "";

	public consume(chunk: string): StreamSegment[] {
		if (!chunk) {
			return [];
		}

		let remaining = `${this.carry}${chunk}`;
		this.carry = "";
		const segments: StreamSegment[] = [];

		while (remaining) {
			if (this.mode === "content") {
				const openIndex = remaining.indexOf(OPEN_TAG);
				if (openIndex === -1) {
					const suffixLength = longestPrefixSuffix(remaining, OPEN_TAG);
					const visibleText = remaining.slice(0, remaining.length - suffixLength);
					if (visibleText) {
						segments.push({ channel: "content", text: visibleText });
					}
					this.carry = remaining.slice(remaining.length - suffixLength);
					remaining = "";
				} else {
					const visibleText = remaining.slice(0, openIndex);
					if (visibleText) {
						segments.push({ channel: "content", text: visibleText });
					}
					remaining = remaining.slice(openIndex + OPEN_TAG.length);
					this.mode = "thinking";
				}
			} else {
				const closeIndex = remaining.indexOf(CLOSE_TAG);
				if (closeIndex === -1) {
					const suffixLength = longestPrefixSuffix(remaining, CLOSE_TAG);
					const thinkingText = remaining.slice(0, remaining.length - suffixLength);
					if (thinkingText) {
						segments.push({ channel: "thinking", text: thinkingText });
					}
					this.carry = remaining.slice(remaining.length - suffixLength);
					remaining = "";
				} else {
					const thinkingText = remaining.slice(0, closeIndex);
					if (thinkingText) {
						segments.push({ channel: "thinking", text: thinkingText });
					}
					remaining = remaining.slice(closeIndex + CLOSE_TAG.length);
					this.mode = "content";
				}
			}
		}

		return segments;
	}

	public flushRemainder(): StreamSegment[] {
		if (!this.carry) {
			return [];
		}

		const channel = this.mode === "thinking" ? "thinking" : "content";
		const text = this.carry;
		this.carry = "";
		return [{ channel, text }];
	}
}
