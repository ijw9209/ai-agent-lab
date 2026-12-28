export type MessageRole = "user" | "assistant";

export interface ConversationMessage {
  role: MessageRole;
  content: string;
}

export interface ConversationTurn {
  user: ConversationMessage & { role: "user" };
  assistant: ConversationMessage & { role: "assistant" };
}

function assertValidContent(content: unknown): asserts content is string {
  if (typeof content !== "string" || content.trim().length === 0) {
    throw new TypeError("content must be a non-empty string");
  }
}

function assertValidLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 0) {
    throw new RangeError("limit must be a non-negative safe integer");
  }
}

function copyMessage(message: ConversationMessage): ConversationMessage {
  return { role: message.role, content: message.content };
}

export class ConversationMemory {
  private messages: ConversationMessage[] = [];

  addMessage(message: ConversationMessage): void {
    if (typeof message !== "object" || message === null) {
      throw new TypeError("message must be an object");
    }
    if (message.role !== "user" && message.role !== "assistant") {
      throw new TypeError('role must be "user" or "assistant"');
    }
    assertValidContent(message.content);

    const expectedRole =
      this.messages.length === 0 ||
      this.messages[this.messages.length - 1]?.role === "assistant"
        ? "user"
        : "assistant";
    if (message.role !== expectedRole) {
      throw new Error(
        `expected a ${expectedRole} message to preserve conversation order`,
      );
    }

    this.messages.push(copyMessage(message));
  }

  addUserMessage(content: string): void {
    this.addMessage({ role: "user", content });
  }

  addAssistantMessage(content: string): void {
    this.addMessage({ role: "assistant", content });
  }

  addTurn(userContent: string, assistantContent: string): void {
    assertValidContent(userContent);
    assertValidContent(assistantContent);
    if (
      this.messages.length > 0 &&
      this.messages[this.messages.length - 1]?.role !== "assistant"
    ) {
      throw new Error("addTurn requires the previous turn to be complete");
    }

    this.messages.push(
      { role: "user", content: userContent },
      { role: "assistant", content: assistantContent },
    );
  }

  getMessages(): ConversationMessage[] {
    return this.messages.map(copyMessage);
  }

  getRecentMessages(limit: number): ConversationMessage[] {
    assertValidLimit(limit);
    if (limit === 0) {
      return [];
    }
    return this.messages.slice(-limit).map(copyMessage);
  }

  getRecentTurns(limit: number): ConversationMessage[] {
    assertValidLimit(limit);
    if (limit === 0) {
      return [];
    }

    const completedMessageCount = this.getTurnCount() * 2;
    const selectedMessageCount = Math.min(limit, this.getTurnCount()) * 2;
    return this.messages
      .slice(completedMessageCount - selectedMessageCount, completedMessageCount)
      .map(copyMessage);
  }

  getOlderMessages(recentTurnLimit: number): ConversationMessage[] {
    assertValidLimit(recentTurnLimit);
    const olderTurnCount = Math.max(0, this.getTurnCount() - recentTurnLimit);
    return this.messages.slice(0, olderTurnCount * 2).map(copyMessage);
  }

  getMessageCount(): number {
    return this.messages.length;
  }

  getTurnCount(): number {
    const completeMessageCount =
      this.messages.length > 0 &&
      this.messages[this.messages.length - 1]?.role === "user"
        ? this.messages.length - 1
        : this.messages.length;
    return completeMessageCount / 2;
  }

  clear(): void {
    this.messages = [];
  }
}
