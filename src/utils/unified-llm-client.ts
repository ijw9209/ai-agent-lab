import { ConversationMemory, type ConversationMessage } from "./conversation-memory.js";
import {
  createLLMClient,
  type LLMClientOptions,
  type LLMErrorCategory,
  type LLMErrorDiagnostics,
  type LLMFailureStage,
  type LLMInputMessage,
  type LLMRequestOptions,
  type LLMRequestResult,
  type LLMRequestStatus,
  type LLMStreamMetrics,
  type LLMStreamingTransport,
  type LLMTransport,
} from "./llm-client.js";
import { canSaveAssistantMessage, type StreamingResult } from "./streaming-response.js";
import { type ModelPricing, type NormalizedTokenUsage } from "./token-cost.js";

export type UnifiedResponseMode = "non-streaming" | "streaming";

export interface UnifiedLLMClientOptions {
  model?: string;
  instructions?: string;
  budgetUsd: number;
  timeoutMs?: number;
  overallTimeoutMs?: number;
  maxRetries?: number;
  maxOutputTokens?: number;
  estimatedInputTokens?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  jitter?: boolean;
  recentTurnLimit?: number;
  transport?: LLMTransport;
  streamingTransport?: LLMStreamingTransport;
  pricingTable?: Record<string, ModelPricing>;
  random?: () => number;
}

export interface UnifiedRequestOptions {
  input: string;
  instructions?: string;
  model?: string;
  timeoutMs?: number;
  overallTimeoutMs?: number;
  maxRetries?: number;
  maxOutputTokens?: number;
  estimatedInputTokens?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  jitter?: boolean;
  recentTurnLimit?: number;
  signal?: AbortSignal;
  onDelta?: (delta: string) => void;
  budgetUsd?: number;
}

export interface UnifiedAppliedConfig {
  model: string;
  instructions: string;
  timeoutMs: number;
  overallTimeoutMs: number;
  maxRetries: number;
  maxOutputTokens: number;
  estimatedInputTokens: number;
  baseDelayMs: number;
  maxDelayMs: number;
  jitter: boolean;
  recentTurnLimit: number | null;
  budgetUsd: number;
}

export interface UnifiedSessionUsage {
  totalRequests: number;
  totalTransportAttempts: number;
  retryCount: number;
  completedRequests: number;
  incompleteRequests: number;
  failedRequests: number;
  cancelledRequests: number;
  knownInputTokens: number;
  knownCachedInputTokens: number;
  knownOutputTokens: number;
  knownReasoningTokens: number;
  knownTotalTokens: number;
  knownEstimatedCostUsd: number;
  unconfirmedCostEstimateUsd: number;
  unknownUsageAttempts: number;
  budgetUsd: number;
  estimatedRemainingBudgetUsd: number;
}

export interface UnifiedLLMResult {
  status: LLMRequestStatus;
  completed: boolean;
  responseMode: UnifiedResponseMode;
  requestId: string;
  requestModel: string;
  responseModel: string | null;
  responseText: string | null;
  validationPassed: boolean;
  validationResult: "passed" | "failed" | "skipped";
  totalLatencyMs: number;
  ttftMs: number | null;
  attemptCount: number;
  retryCount: number;
  totalBackoffMs: number;
  usage: NormalizedTokenUsage | null;
  estimatedCostUsd: number | null;
  unconfirmedCostEstimateUsd: number;
  appliedConfig: UnifiedAppliedConfig;
  memoryMessagesBefore: number;
  memoryMessagesAfter: number;
  memoryTurnsBefore: number;
  memoryTurnsAfter: number;
  memoryCommitted: boolean;
  errorCategory: LLMErrorCategory | null;
  errorDiagnostics: LLMErrorDiagnostics | null;
  incompleteReason: string | null;
  stream: LLMStreamMetrics | null;
  composedInput: readonly LLMInputMessage[] | string;
}

const DEFAULT_INSTRUCTIONS = "You are a helpful assistant.";
const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_OVERALL_TIMEOUT_MS = 60_000;
const DEFAULT_MAX_OUTPUT_TOKENS = 500;
const DEFAULT_ESTIMATED_INPUT_TOKENS = 2_000;
const DEFAULT_BASE_DELAY_MS = 100;
const DEFAULT_MAX_DELAY_MS = 2_000;

function blockedTransport(): LLMTransport {
  return {
    async execute() {
      throw new Error("No transport is configured for this client");
    },
  };
}

function mergeConfig(
  defaults: UnifiedAppliedConfig,
  request: UnifiedRequestOptions,
): UnifiedAppliedConfig {
  return {
    model: request.model ?? defaults.model,
    instructions: request.instructions ?? defaults.instructions,
    timeoutMs: request.timeoutMs ?? defaults.timeoutMs,
    overallTimeoutMs: request.overallTimeoutMs ?? defaults.overallTimeoutMs,
    maxRetries: request.maxRetries ?? defaults.maxRetries,
    maxOutputTokens: request.maxOutputTokens ?? defaults.maxOutputTokens,
    estimatedInputTokens:
      request.estimatedInputTokens ?? defaults.estimatedInputTokens,
    baseDelayMs: request.baseDelayMs ?? defaults.baseDelayMs,
    maxDelayMs: request.maxDelayMs ?? defaults.maxDelayMs,
    jitter: request.jitter ?? defaults.jitter,
    recentTurnLimit:
      request.recentTurnLimit === undefined
        ? defaults.recentTurnLimit
        : request.recentTurnLimit,
    budgetUsd: defaults.budgetUsd,
  };
}

function composeInput(
  memory: ConversationMemory,
  currentInput: string,
  recentTurnLimit: number | null,
): LLMInputMessage[] {
  const history =
    recentTurnLimit === null
      ? memory.getMessages()
      : memory.getRecentTurns(recentTurnLimit);
  return [...history, { role: "user", content: currentInput }];
}

function validateCompletedText(
  status: LLMRequestStatus,
  text: string | null,
  stream: LLMStreamMetrics | null,
): { passed: boolean; result: "passed" | "failed" | "skipped" } {
  if (status !== "completed") {
    return { passed: false, result: "skipped" };
  }
  if (text === null || text.trim().length === 0) {
    return { passed: false, result: "failed" };
  }
  if (stream) {
    const streamingResult: StreamingResult = {
      status: stream.streamingStatus,
      accumulatedText: stream.accumulatedText,
      finalText: stream.finalText,
      textDeltaCount: stream.deltaCount,
      eventCount: stream.eventCount,
      eventTypeCounts: {},
      firstTextLatencyMs: stream.firstTextLatencyMs,
      totalLatencyMs: null,
      generationDurationMs: null,
      completed: stream.streamingStatus === "completed",
      errorMessage: null,
      incompleteReason: null,
    };
    if (!canSaveAssistantMessage(streamingResult) || stream.exactMatch !== true) {
      return { passed: false, result: "failed" };
    }
  }
  return { passed: true, result: "passed" };
}

export function createUnifiedLLMClient(options: UnifiedLLMClientOptions) {
  if (!Number.isFinite(options.budgetUsd) || options.budgetUsd < 0) {
    throw new RangeError("budgetUsd must be a finite non-negative number");
  }
  const defaults: UnifiedAppliedConfig = {
    model: options.model ?? "",
    instructions: options.instructions ?? DEFAULT_INSTRUCTIONS,
    timeoutMs: options.timeoutMs ?? DEFAULT_TIMEOUT_MS,
    overallTimeoutMs: options.overallTimeoutMs ?? DEFAULT_OVERALL_TIMEOUT_MS,
    maxRetries: options.maxRetries ?? 0,
    maxOutputTokens: options.maxOutputTokens ?? DEFAULT_MAX_OUTPUT_TOKENS,
    estimatedInputTokens:
      options.estimatedInputTokens ?? DEFAULT_ESTIMATED_INPUT_TOKENS,
    baseDelayMs: options.baseDelayMs ?? DEFAULT_BASE_DELAY_MS,
    maxDelayMs: options.maxDelayMs ?? DEFAULT_MAX_DELAY_MS,
    jitter: options.jitter ?? false,
    recentTurnLimit: options.recentTurnLimit ?? null,
    budgetUsd: options.budgetUsd,
  };
  const memory = new ConversationMemory();
  const clientOptions: LLMClientOptions = {
    transport: options.transport ?? blockedTransport(),
    budgetUsd: options.budgetUsd,
    ...(options.streamingTransport
      ? { streamingTransport: options.streamingTransport }
      : {}),
    ...(options.pricingTable ? { pricingTable: options.pricingTable } : {}),
    ...(options.random ? { random: options.random } : {}),
  };
  const llmClient = createLLMClient(clientOptions);
  let requestSeq = 0;
  const usage: UnifiedSessionUsage = {
    totalRequests: 0,
    totalTransportAttempts: 0,
    retryCount: 0,
    completedRequests: 0,
    incompleteRequests: 0,
    failedRequests: 0,
    cancelledRequests: 0,
    knownInputTokens: 0,
    knownCachedInputTokens: 0,
    knownOutputTokens: 0,
    knownReasoningTokens: 0,
    knownTotalTokens: 0,
    knownEstimatedCostUsd: 0,
    unconfirmedCostEstimateUsd: 0,
    unknownUsageAttempts: 0,
    budgetUsd: options.budgetUsd,
    estimatedRemainingBudgetUsd: options.budgetUsd,
  };

  function refreshBudget(): void {
    const summary = llmClient.getBudgetSummary();
    usage.knownEstimatedCostUsd = summary.knownSessionCostUsd;
    usage.unconfirmedCostEstimateUsd = summary.unconfirmedCostEstimateUsd;
    usage.unknownUsageAttempts = summary.unconfirmedCostRequestCount;
    usage.estimatedRemainingBudgetUsd = Math.max(
      0,
      options.budgetUsd -
        summary.knownSessionCostUsd -
        summary.unconfirmedCostEstimateUsd,
    );
  }

  function recordRequest(
    result: LLMRequestResult,
    accountedAttempts: Set<number>,
  ): void {
    usage.totalRequests += 1;
    usage.totalTransportAttempts += result.attemptCount;
    usage.retryCount += result.retryCount;
    if (result.status === "completed") usage.completedRequests += 1;
    else if (result.status === "incomplete") usage.incompleteRequests += 1;
    else if (result.status === "cancelled") usage.cancelledRequests += 1;
    else usage.failedRequests += 1;

    for (const attempt of result.attemptHistory) {
      if (accountedAttempts.has(attempt.attempt)) {
        continue;
      }
      accountedAttempts.add(attempt.attempt);
      if (!attempt.usage) {
        continue;
      }
      usage.knownInputTokens += attempt.usage.inputTokens;
      usage.knownCachedInputTokens += attempt.usage.cachedInputTokens;
      usage.knownOutputTokens += attempt.usage.outputTokens;
      usage.knownReasoningTokens += attempt.usage.reasoningTokens;
      usage.knownTotalTokens += attempt.usage.totalTokens;
    }
    refreshBudget();
  }

  function buildResult(
    mode: UnifiedResponseMode,
    requestId: string,
    applied: UnifiedAppliedConfig,
    composedInput: readonly LLMInputMessage[],
    llmResult: LLMRequestResult,
    stream: LLMStreamMetrics | null,
    memoryBefore: { messages: number; turns: number },
    memoryCommitted: boolean,
    validation: { passed: boolean; result: "passed" | "failed" | "skipped" },
    statusOverride?: LLMRequestStatus,
  ): UnifiedLLMResult {
    return {
      status: statusOverride ?? llmResult.status,
      completed: (statusOverride ?? llmResult.status) === "completed" && validation.passed,
      responseMode: mode,
      requestId,
      requestModel: applied.model,
      responseModel: llmResult.responseModel,
      responseText: llmResult.responseText,
      validationPassed: validation.passed,
      validationResult: validation.result,
      totalLatencyMs: llmResult.totalLatencyMs,
      ttftMs: stream?.firstTextLatencyMs ?? null,
      attemptCount: llmResult.attemptCount,
      retryCount: llmResult.retryCount,
      totalBackoffMs: llmResult.totalBackoffMs,
      usage: llmResult.usage,
      estimatedCostUsd: llmResult.estimatedCostUsd,
      unconfirmedCostEstimateUsd: llmResult.unconfirmedCostEstimateUsd,
      appliedConfig: applied,
      memoryMessagesBefore: memoryBefore.messages,
      memoryMessagesAfter: memory.getMessageCount(),
      memoryTurnsBefore: memoryBefore.turns,
      memoryTurnsAfter: memory.getTurnCount(),
      memoryCommitted,
      errorCategory: llmResult.errorCategory,
      errorDiagnostics: llmResult.errorDiagnostics,
      incompleteReason: llmResult.incompleteReason,
      stream,
      composedInput,
    };
  }

  async function run(
    mode: UnifiedResponseMode,
    request: UnifiedRequestOptions,
  ): Promise<UnifiedLLMResult> {
    requestSeq += 1;
    const requestId = `req-${requestSeq}`;
    const memoryBefore = {
      messages: memory.getMessageCount(),
      turns: memory.getTurnCount(),
    };
    const applied = mergeConfig(defaults, request);
    const composedInput =
      typeof request.input === "string"
        ? composeInput(memory, request.input, applied.recentTurnLimit)
        : [];

    if (request.budgetUsd !== undefined && request.budgetUsd !== options.budgetUsd) {
      usage.totalRequests += 1;
      usage.failedRequests += 1;
      return {
        status: "failed",
        completed: false,
        responseMode: mode,
        requestId,
        requestModel: applied.model,
        responseModel: null,
        responseText: null,
        validationPassed: false,
        validationResult: "skipped",
        totalLatencyMs: 0,
        ttftMs: null,
        attemptCount: 0,
        retryCount: 0,
        totalBackoffMs: 0,
        usage: null,
        estimatedCostUsd: null,
        unconfirmedCostEstimateUsd: usage.unconfirmedCostEstimateUsd,
        appliedConfig: applied,
        memoryMessagesBefore: memoryBefore.messages,
        memoryMessagesAfter: memory.getMessageCount(),
        memoryTurnsBefore: memoryBefore.turns,
        memoryTurnsAfter: memory.getTurnCount(),
        memoryCommitted: false,
        errorCategory: "invalid-request",
        errorDiagnostics: {
          errorName: "Error",
          errorMessage: "Request cannot override the client budget",
          causeName: null,
          causeMessage: null,
          httpStatus: null,
          errorCode: null,
          errorStage: "request-validation" satisfies LLMFailureStage,
          sanitizedStackTrace: null,
        },
        incompleteReason: null,
        stream: null,
        composedInput,
      };
    }

    const llmRequest: LLMRequestOptions = {
      model: applied.model,
      instructions: applied.instructions,
      input: composedInput,
      maxOutputTokens: applied.maxOutputTokens,
      estimatedInputTokens: applied.estimatedInputTokens,
      timeoutMs: applied.timeoutMs,
      overallTimeoutMs: applied.overallTimeoutMs,
      maxRetries: applied.maxRetries,
      baseDelayMs: applied.baseDelayMs,
      maxDelayMs: applied.maxDelayMs,
      jitter: applied.jitter,
      ...(request.signal ? { signal: request.signal } : {}),
    };

    let llmResult: LLMRequestResult;
    let stream: LLMStreamMetrics | null = null;
    if (mode === "streaming") {
      const streamed = await llmClient.executeStream(llmRequest, {
        ...(request.onDelta ? { onDelta: request.onDelta } : {}),
      });
      llmResult = streamed;
      stream = streamed.stream;
    } else {
      llmResult = await llmClient.execute(llmRequest);
    }
    recordRequest(llmResult, new Set());

    const validation = validateCompletedText(
      llmResult.status,
      llmResult.responseText,
      stream,
    );
    let memoryCommitted = false;
    let status = llmResult.status;
    if (llmResult.status === "completed" && !validation.passed) {
      status = "failed";
    }
    if (
      status === "completed" &&
      validation.passed &&
      llmResult.responseText !== null
    ) {
      memory.addTurn(request.input, llmResult.responseText);
      memoryCommitted = true;
    }

    return buildResult(
      mode,
      requestId,
      applied,
      composedInput,
      llmResult,
      stream,
      memoryBefore,
      memoryCommitted,
      validation,
      status,
    );
  }

  return {
    chat(request: UnifiedRequestOptions): Promise<UnifiedLLMResult> {
      return run("non-streaming", request);
    },
    stream(request: UnifiedRequestOptions): Promise<UnifiedLLMResult> {
      return run("streaming", request);
    },
    getHistory(): ConversationMessage[] {
      return memory.getMessages();
    },
    getTurnCount(): number {
      return memory.getTurnCount();
    },
    getMessageCount(): number {
      return memory.getMessageCount();
    },
    resetConversation(): void {
      memory.clear();
    },
    getSessionUsage(): UnifiedSessionUsage {
      refreshBudget();
      return { ...usage };
    },
    getSessionCost(): {
      knownEstimatedCostUsd: number;
      unconfirmedCostEstimateUsd: number;
    } {
      refreshBudget();
      return {
        knownEstimatedCostUsd: usage.knownEstimatedCostUsd,
        unconfirmedCostEstimateUsd: usage.unconfirmedCostEstimateUsd,
      };
    },
    getBudgetStatus(): {
      budgetUsd: number;
      knownEstimatedCostUsd: number;
      unconfirmedCostEstimateUsd: number;
      estimatedRemainingBudgetUsd: number;
    } {
      refreshBudget();
      return {
        budgetUsd: options.budgetUsd,
        knownEstimatedCostUsd: usage.knownEstimatedCostUsd,
        unconfirmedCostEstimateUsd: usage.unconfirmedCostEstimateUsd,
        estimatedRemainingBudgetUsd: usage.estimatedRemainingBudgetUsd,
      };
    },
  };
}
