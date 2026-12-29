// 애플리케이션 내부 상태이며 OpenAI API의 response.status와 같은 개념이 아니다.
// idle → connecting → streaming 순으로 진행하고,
// 나머지 여섯 상태는 connecting 또는 streaming에서 도달하는 종료 상태다.
export type StreamingStatus =
  | "idle"
  | "connecting"
  | "streaming"
  | "completed"
  | "incomplete"
  | "failed"
  | "error"
  | "interrupted"
  | "cancelled";

type TerminalStatus = Exclude<
  StreamingStatus,
  "idle" | "connecting" | "streaming"
>;

export interface StreamingResult {
  status: StreamingStatus;
  accumulatedText: string;
  finalText: string | null;
  textDeltaCount: number;
  eventCount: number;
  eventTypeCounts: Record<string, number>;
  // 모델 내부의 정확한 TTFT가 아니라 클라이언트에서 관찰한 TTFT 근사값이다.
  firstTextLatencyMs: number | null;
  totalLatencyMs: number | null;
  generationDurationMs: number | null;
  completed: boolean;
  errorMessage: string | null;
  incompleteReason: string | null;
}

export function isTerminalStatus(status: StreamingStatus): boolean {
  return status !== "idle" && status !== "connecting" && status !== "streaming";
}

function elapsedBetween(start: number | null, end: number | null): number | null {
  // 0ms도 유효한 시각이므로 null 여부로만 판단한다.
  if (start === null || end === null) {
    return null;
  }
  return Math.max(0, end - start);
}

/**
 * 상태 변경 규칙
 * - start()는 idle에서만 호출할 수 있다.
 * - idle에서 다른 변경 메서드를 호출하거나 진행 중에 start()를 다시 호출하면 오류다.
 * - 종료 상태에 도달한 뒤의 모든 변경 호출은 무시한다.
 */
export class StreamingResponseAccumulator {
  private readonly now: () => number;
  private status: StreamingStatus = "idle";
  private accumulatedText = "";
  private finalText: string | null = null;
  private textDeltaCount = 0;
  private eventCount = 0;
  private readonly eventTypeCounts = new Map<string, number>();
  private startedAt: number | null = null;
  private firstTextAt: number | null = null;
  private finishedAt: number | null = null;
  private lastReadAt: number | null = null;
  private errorMessage: string | null = null;
  private incompleteReason: string | null = null;

  constructor(now: () => number = () => performance.now()) {
    this.now = now;
  }

  start(): void {
    if (isTerminalStatus(this.status)) {
      return;
    }
    if (this.status !== "idle") {
      throw new Error("Streaming has already started");
    }
    this.startedAt = this.readClock();
    this.status = "connecting";
  }

  recordEvent(eventType?: string): void {
    if (!this.isActive()) {
      return;
    }
    this.eventCount += 1;
    if (eventType !== undefined) {
      this.eventTypeCounts.set(
        eventType,
        (this.eventTypeCounts.get(eventType) ?? 0) + 1,
      );
    }
  }

  appendDelta(delta: string): void {
    if (!this.isActive() || delta.length === 0) {
      return;
    }
    if (this.firstTextAt === null) {
      this.firstTextAt = this.readClock();
      this.status = "streaming";
    }
    this.accumulatedText += delta;
    this.textDeltaCount += 1;
  }

  complete(finalText: string): void {
    if (this.finish("completed")) {
      this.finalText = finalText;
    }
  }

  markIncomplete(reason: string | null): void {
    if (this.finish("incomplete")) {
      this.incompleteReason = reason;
    }
  }

  markFailed(message: string): void {
    if (this.finish("failed")) {
      this.errorMessage = message;
    }
  }

  markError(message: string): void {
    if (this.finish("error")) {
      this.errorMessage = message;
    }
  }

  markInterrupted(): void {
    if (this.finish("interrupted")) {
      this.errorMessage = "Stream ended without a terminal event";
    }
  }

  cancel(): void {
    this.finish("cancelled");
  }

  getResult(): StreamingResult {
    return {
      status: this.status,
      accumulatedText: this.accumulatedText,
      finalText: this.finalText,
      textDeltaCount: this.textDeltaCount,
      eventCount: this.eventCount,
      eventTypeCounts: Object.fromEntries(this.eventTypeCounts),
      firstTextLatencyMs: elapsedBetween(this.startedAt, this.firstTextAt),
      totalLatencyMs: elapsedBetween(this.startedAt, this.finishedAt),
      generationDurationMs: elapsedBetween(this.firstTextAt, this.finishedAt),
      completed: this.status === "completed",
      errorMessage: this.errorMessage,
      incompleteReason: this.incompleteReason,
    };
  }

  private isActive(): boolean {
    if (this.status === "idle") {
      throw new Error("Call start() before updating streaming state");
    }
    return !isTerminalStatus(this.status);
  }

  private finish(status: TerminalStatus): boolean {
    if (!this.isActive()) {
      return false;
    }
    this.finishedAt = this.readClock();
    this.status = status;
    return true;
  }

  // 주입된 시계가 거꾸로 가더라도 측정값이 음수가 되지 않게 한다.
  private readClock(): number {
    const current = this.now();
    this.lastReadAt =
      this.lastReadAt === null ? current : Math.max(this.lastReadAt, current);
    return this.lastReadAt;
  }
}

// 최종 응답이 없으면 비교할 수 없으므로 null을 반환한다.
export function isExactMatch(result: StreamingResult): boolean | null {
  return result.finalText === null
    ? null
    : result.accumulatedText === result.finalText;
}

export function canSaveAssistantMessage(result: StreamingResult): boolean {
  return (
    result.status === "completed" &&
    result.completed &&
    result.finalText !== null &&
    // ConversationMemory가 공백뿐인 content를 거부하므로 빈 응답으로 본다.
    result.finalText.trim().length > 0 &&
    result.accumulatedText === result.finalText
  );
}
