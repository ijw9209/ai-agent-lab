import "dotenv/config";
import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  classifyLLMError,
  createLLMClient,
  createOpenAIStreamingTransport,
  createOpenAITransport,
  estimateRequestCost,
  type LLMRequestOptions,
  type LLMStreamEvent,
  type LLMStreamingTransport,
  type LLMTransport,
  type LLMTransportResponse,
} from "../utils/llm-client.js";
import {
  createUnifiedLLMClient,
  type UnifiedLLMResult,
  type UnifiedRequestOptions,
} from "../utils/unified-llm-client.js";
import { ConversationMemory } from "../utils/conversation-memory.js";
import {
  canSaveAssistantMessage,
  StreamingResponseAccumulator,
} from "../utils/streaming-response.js";
import {
  calculateEstimatedCost,
  MODEL_PRICING,
  normalizeUsage,
  type ModelPricing,
  type UsageLike,
} from "../utils/token-cost.js";

const testPricing: Record<string, ModelPricing> = {
  "mock-low": { input: 10, cachedInput: 5, output: 40 },
  "mock-high": { input: 20, cachedInput: 10, output: 80 },
};

const apiDefaults = {
  budgetUsd: 0.1,
  timeoutMs: 30_000,
  overallTimeoutMs: 60_000,
  maxRetries: 0,
  maxOutputTokens: 500,
  estimatedInputTokens: 2_000,
} as const;

type ExecutionMode = "api" | "local" | "none";

function getExecutionMode(args: readonly string[]): ExecutionMode {
  if (args.length === 0) return "none";
  if (args.length !== 1 || (args[0] !== "--api" && args[0] !== "--local")) {
    throw new Error("Use exactly one supported argument: --api or --local.");
  }
  return args[0] === "--api" ? "api" : "local";
}

function assertApiExecutionAllowed(
  args: readonly string[] = process.argv.slice(2),
): void {
  if (args.length !== 1 || args[0] !== "--api") {
    throw new Error("API request blocked: explicitly pass only --api.");
  }
}

function safeErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return `${error.name}: ${error.message}`;
  }
  return "Unknown error";
}

function mockUsage(
  inputTokens = 100,
  outputTokens = 50,
  cachedTokens = 0,
  reasoningTokens = 10,
): UsageLike {
  return {
    input_tokens: inputTokens,
    input_tokens_details: { cached_tokens: cachedTokens },
    output_tokens: outputTokens,
    output_tokens_details: { reasoning_tokens: reasoningTokens },
    total_tokens: inputTokens + outputTokens,
  };
}

function completedResponse(
  outputText = "mock response",
  usage: UsageLike | null = mockUsage(),
  model = "mock-low",
): LLMTransportResponse {
  return { model, status: "completed", outputText, usage };
}

function sequenceTransport(
  steps: ((
    request: LLMRequestOptions,
    signal: AbortSignal,
  ) => Promise<LLMTransportResponse>)[],
): LLMTransport & {
  calls: number;
  requests: LLMRequestOptions[];
  signals: AbortSignal[];
} {
  const state = {
    calls: 0,
    requests: [] as LLMRequestOptions[],
    signals: [] as AbortSignal[],
  };
  return {
    get calls() {
      return state.calls;
    },
    get requests() {
      return state.requests;
    },
    get signals() {
      return state.signals;
    },
    async execute(request, signal) {
      const step = steps[state.calls];
      state.calls += 1;
      state.requests.push(request);
      state.signals.push(signal);
      if (!step) throw new Error("Unexpected mock transport call");
      return step(request, signal);
    },
  };
}

function delayResponse(
  milliseconds: number,
  signal: AbortSignal,
  response = completedResponse(),
): Promise<LLMTransportResponse> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(response);
    }, milliseconds);
    const onAbort = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
      reject(new Error("Mock transport received abort signal"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function throwError(
  status: number,
  code: string,
  message = code,
): Promise<LLMTransportResponse> {
  return Promise.reject(Object.assign(new Error(message), { status, code }));
}

function mockDelta(delta: string): LLMStreamEvent {
  return { type: "response.output_text.delta", delta };
}

function mockCompleted(
  finalText: string,
  usage: UsageLike | null = mockUsage(),
  model = "mock-low",
): LLMStreamEvent {
  return {
    type: "response.completed",
    response: {
      model,
      status: "completed",
      output: [
        {
          type: "message",
          content: [{ type: "output_text", text: finalText }],
        },
      ],
      usage,
    },
  };
}

async function* mockStream(
  deltas: readonly string[],
  ending:
    | { kind: "completed"; finalText: string; usage?: UsageLike | null }
    | { kind: "incomplete"; reason: string; usage?: UsageLike | null }
    | { kind: "failed"; message: string }
    | { kind: "throw"; error: unknown }
    | { kind: "hang"; delayMs: number }
    | { kind: "duplicate-complete"; finalText: string; usage?: UsageLike | null },
  delayMs = 0,
  signal?: AbortSignal,
): AsyncGenerator<LLMStreamEvent> {
  yield {
    type: "response.created",
    response: { model: "mock-low", status: "in_progress" },
  };
  for (const delta of deltas) {
    if (signal?.aborted) {
      throw new Error("Mock stream received abort signal");
    }
    if (delayMs > 0) {
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, delayMs);
        const onAbort = () => {
          clearTimeout(timer);
          reject(new Error("Mock stream received abort signal"));
        };
        signal?.addEventListener("abort", onAbort, { once: true });
      });
    }
    yield mockDelta(delta);
  }
  switch (ending.kind) {
    case "completed":
      yield mockCompleted(
        ending.finalText,
        ending.usage === undefined ? mockUsage() : ending.usage,
      );
      break;
    case "duplicate-complete":
      yield mockCompleted(
        ending.finalText,
        ending.usage === undefined ? mockUsage() : ending.usage,
      );
      yield mockCompleted(
        ending.finalText,
        ending.usage === undefined ? mockUsage() : ending.usage,
      );
      break;
    case "incomplete":
      yield {
        type: "response.incomplete",
        response: {
          model: "mock-low",
          status: "incomplete",
          incomplete_details: { reason: ending.reason },
          usage: ending.usage === undefined ? mockUsage() : ending.usage,
        },
      };
      break;
    case "failed":
      yield {
        type: "response.failed",
        response: {
          model: "mock-low",
          status: "failed",
          error: { code: "server_error", message: ending.message },
        },
      };
      break;
    case "throw":
      throw ending.error;
    case "hang":
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, ending.delayMs);
        const onAbort = () => {
          clearTimeout(timer);
          reject(new Error("Mock stream received abort signal"));
        };
        signal?.addEventListener("abort", onAbort, { once: true });
      });
      break;
  }
}

function sequenceStreamingTransport(
  steps: ((
    request: LLMRequestOptions,
    signal: AbortSignal,
  ) => Promise<AsyncIterable<LLMStreamEvent>>)[],
): LLMStreamingTransport & { calls: number; requests: LLMRequestOptions[] } {
  const state = { calls: 0, requests: [] as LLMRequestOptions[] };
  return {
    get calls() {
      return state.calls;
    },
    get requests() {
      return state.requests;
    },
    async execute(request, signal) {
      const step = steps[state.calls];
      state.calls += 1;
      state.requests.push(request);
      if (!step) throw new Error("Unexpected mock streaming transport call");
      return step(request, signal);
    },
  };
}

function createMockUnifiedClient(
  options: {
    transport?: LLMTransport;
    streamingTransport?: LLMStreamingTransport;
    budgetUsd?: number;
    model?: string;
    timeoutMs?: number;
    overallTimeoutMs?: number;
    maxRetries?: number;
    pricingTable?: Record<string, ModelPricing>;
  } = {},
) {
  return createUnifiedLLMClient({
    model: options.model ?? "mock-low",
    instructions: "You are a helpful assistant.",
    budgetUsd: options.budgetUsd ?? 10,
    timeoutMs: options.timeoutMs ?? 500,
    overallTimeoutMs: options.overallTimeoutMs ?? 2_000,
    maxRetries: options.maxRetries ?? 0,
    maxOutputTokens: 100,
    estimatedInputTokens: 100,
    baseDelayMs: 0,
    maxDelayMs: 0,
    jitter: false,
    pricingTable: options.pricingTable ?? testPricing,
    ...(options.transport ? { transport: options.transport } : {}),
    ...(options.streamingTransport
      ? { streamingTransport: options.streamingTransport }
      : {}),
  });
}

function defaultChat(
  overrides: Partial<UnifiedRequestOptions> = {},
): UnifiedRequestOptions {
  return { input: "Test input", ...overrides };
}

async function runCheck(
  name: string,
  check: () => void | Promise<void>,
): Promise<void> {
  try {
    await check();
    console.log(`${name}: passed`);
  } catch (error) {
    console.error(`${name}: failed — ${safeErrorMessage(error)}`);
    process.exitCode = 1;
    throw error;
  }
}

export async function experimentUnifiedClient(): Promise<void> {
  console.log("\n=== Experiment A: Unified LLM Client ===");
  const transport = sequenceTransport([
    async (request) => {
      assert.equal(request.model, "mock-low");
      assert.equal(request.timeoutMs, 500);
      return completedResponse("hello from mock");
    },
  ]);
  const client = createMockUnifiedClient({ transport });
  const result = await client.chat(defaultChat());
  assert.equal(result.status, "completed");
  assert.equal(result.responseText, "hello from mock");
  assert.equal(result.appliedConfig.timeoutMs, 500);
  assert.equal(transport.calls, 1);
  console.log("A-1 default configuration applied");

  const overrideTransport = sequenceTransport([
    async (request) => {
      assert.equal(request.model, "mock-high");
      assert.equal(request.timeoutMs, 250);
      return completedResponse("override", mockUsage(), "mock-high");
    },
  ]);
  const overrideClient = createMockUnifiedClient({
    transport: overrideTransport,
    timeoutMs: 500,
  });
  const overridden = await overrideClient.chat(
    defaultChat({ input: "override", model: "mock-high", timeoutMs: 250 }),
  );
  assert.equal(overridden.status, "completed");
  assert.equal(overridden.appliedConfig.model, "mock-high");
  assert.equal(overridden.appliedConfig.timeoutMs, 250);
  assert.equal(overridden.appliedConfig.budgetUsd, 10);
  const budgetOverride = await overrideClient.chat(
    defaultChat({ input: "budget", budgetUsd: 999 }),
  );
  assert.equal(budgetOverride.status, "failed");
  assert.equal(overrideTransport.calls, 1);
  console.log("A-2 request overrides applied; client budget cannot be bypassed");

  const invalidCases: UnifiedRequestOptions[] = [
    { input: "x", model: " " },
    { input: "x", model: "unregistered" },
    { input: "x", timeoutMs: 0 },
    { input: "x", maxRetries: -1 },
    { input: "   " },
  ];
  for (const invalid of invalidCases) {
    const invalidTransport = sequenceTransport([
      async () => completedResponse(),
    ]);
    const invalidClient = createMockUnifiedClient({
      transport: invalidTransport,
    });
    const invalidResult = await invalidClient.chat(invalid);
    assert.equal(invalidResult.status, "failed");
    assert.equal(invalidTransport.calls, 0);
  }
  console.log("A-3 invalid requests blocked before transport");

  const injected = sequenceTransport([async () => completedResponse("injected")]);
  const injectedClient = createMockUnifiedClient({ transport: injected });
  const injectedResult = await injectedClient.chat(defaultChat());
  assert.equal(injectedResult.status, "completed");
  assert.equal(injected.calls, 1);
  console.log("A-4 mock transport injection without OpenAI client");
}

export async function experimentConversation(): Promise<void> {
  console.log("\n=== Experiment B: Conversation & Prompt Integration ===");
  const replies = [
    "프로젝트 이름은 ai-agent-lab이고 TypeScript로 개발 중이군요.",
    "프로젝트 이름은 ai-agent-lab이고 개발 언어는 TypeScript입니다.",
  ];
  const transport = sequenceTransport([
    async (request) => {
      assert.equal(Array.isArray(request.input) ? request.input.length : 0, 1);
      return completedResponse(replies[0]);
    },
    async (request) => {
      assert.ok(Array.isArray(request.input));
      if (Array.isArray(request.input)) {
        assert.equal(request.input.length, 3);
        assert.equal(request.input[0]?.content.includes("ai-agent-lab"), true);
        assert.equal(
          request.input.filter((message) => message.content.includes("뭐였지")).length,
          1,
        );
      }
      return completedResponse(replies[1]);
    },
  ]);
  const client = createMockUnifiedClient({ transport });
  const first = await client.chat({
    input: "내 프로젝트 이름은 ai-agent-lab이고 TypeScript로 개발하고 있어.",
  });
  assert.equal(first.status, "completed");
  assert.equal(client.getTurnCount(), 1);
  const second = await client.chat({
    input: "내 프로젝트 이름과 개발 언어가 뭐였지?",
  });
  assert.equal(second.status, "completed");
  assert.equal(client.getTurnCount(), 2);
  assert.equal(client.getMessageCount(), 4);
  console.log("B-1 mock conversation stored 2 turns / 4 messages");

  const failureCases: {
    name: string;
    response: LLMTransportResponse;
  }[] = [
    {
      name: "incomplete",
      response: {
        ...completedResponse("partial"),
        status: "incomplete",
        incompleteReason: "max_output_tokens",
      },
    },
    {
      name: "failed",
      response: {
        model: "mock-low",
        status: "failed",
        outputText: "",
        usage: mockUsage(),
        error: { code: "server_error", message: "failed" },
      },
    },
    {
      name: "empty",
      response: completedResponse("   "),
    },
  ];
  for (const failure of failureCases) {
    const failTransport = sequenceTransport([async () => failure.response]);
    const failClient = createMockUnifiedClient({ transport: failTransport });
    const failResult = await failClient.chat({ input: "실패 케이스" });
    assert.equal(failClient.getTurnCount(), 0);
    if (failure.response.usage) {
      assert.ok(failClient.getSessionUsage().knownEstimatedCostUsd > 0);
    }
    assert.equal(failResult.memoryCommitted, false);
  }

  const cancelController = new AbortController();
  const cancelTransport = sequenceTransport([
    async (_request, signal) => delayResponse(200, signal),
  ]);
  const cancelClient = createMockUnifiedClient({ transport: cancelTransport });
  const cancelTask = cancelClient.chat({
    input: "취소",
    signal: cancelController.signal,
    timeoutMs: 1_000,
  });
  setTimeout(() => cancelController.abort(), 20);
  const cancelled = await cancelTask;
  assert.equal(cancelled.status, "cancelled");
  assert.equal(cancelClient.getTurnCount(), 0);

  const mismatchStream = sequenceStreamingTransport([
    async () => mockStream(["Hello"], { kind: "completed", finalText: "World" }),
  ]);
  const mismatchClient = createMockUnifiedClient({
    streamingTransport: mismatchStream,
    transport: sequenceTransport([async () => completedResponse()]),
  });
  const mismatch = await mismatchClient.stream({ input: "검증 실패" });
  assert.equal(mismatch.memoryCommitted, false);
  assert.equal(mismatchClient.getTurnCount(), 0);
  console.log("B-2 failed/incomplete/cancelled/empty/validation responses were not stored");

  const usageBeforeReset = client.getSessionUsage();
  client.resetConversation();
  assert.equal(client.getMessageCount(), 0);
  assert.equal(client.getTurnCount(), 0);
  const usageAfterReset = client.getSessionUsage();
  assert.equal(
    usageAfterReset.knownEstimatedCostUsd,
    usageBeforeReset.knownEstimatedCostUsd,
  );
  assert.equal(usageAfterReset.knownTotalTokens, usageBeforeReset.knownTotalTokens);
  console.log("B-3 conversation reset kept session usage and cost");
}

export async function experimentStreaming(): Promise<void> {
  console.log("\n=== Experiment C: Streaming Integration ===");
  const deltas = ["Hello", ", ", "stream", "!"];
  const finalText = "Hello, stream!";
  const received: string[] = [];
  const completeTransport = sequenceStreamingTransport([
    async () => mockStream(deltas, { kind: "completed", finalText }),
  ]);
  const completeClient = createMockUnifiedClient({
    streamingTransport: completeTransport,
    transport: sequenceTransport([async () => completedResponse()]),
  });
  const completed = await completeClient.stream({
    input: "stream please",
    onDelta: (delta) => {
      received.push(delta);
    },
  });
  assert.equal(completed.status, "completed");
  assert.deepEqual(received, deltas);
  assert.equal(completed.stream?.accumulatedText, finalText);
  assert.equal(completed.stream?.exactMatch, true);
  assert.equal(completeClient.getTurnCount(), 1);
  const costAfterFirst = completeClient.getSessionUsage().knownEstimatedCostUsd;
  assert.ok(costAfterFirst > 0);
  console.log("C-1 mock streaming completion matched and stored once");

  const cancelController = new AbortController();
  const cancelTransport = sequenceStreamingTransport([
    async (_request, signal) =>
      mockStream(["received-before-cancel", "must-not-arrive"], {
        kind: "hang",
        delayMs: 500,
      }, 0, signal),
  ]);
  const cancelClient = createMockUnifiedClient({
    streamingTransport: cancelTransport,
    transport: sequenceTransport([async () => completedResponse()]),
    timeoutMs: 1_000,
    maxRetries: 2,
  });
  const cancelTask = cancelClient.stream({
    input: "cancel stream",
    signal: cancelController.signal,
    onDelta: () => {
      cancelController.abort();
    },
  });
  const cancelled = await cancelTask;
  assert.equal(cancelled.status, "cancelled");
  assert.equal(cancelled.completed, false);
  assert.equal(cancelled.stream?.streamingStatus, "cancelled");
  assert.equal(
    cancelled.stream?.accumulatedText,
    "received-before-cancel",
  );
  assert.equal(cancelled.attemptCount, 1);
  assert.equal(cancelled.retryCount, 0);
  assert.equal(cancelTransport.calls, 1);
  assert.equal(cancelClient.getTurnCount(), 0);
  assert.equal(cancelled.memoryCommitted, false);
  const afterCancellation = await cancelClient.chat({ input: "after cancellation" });
  assert.equal(afterCancellation.status, "completed");
  assert.equal(cancelClient.getTurnCount(), 1);
  console.log("C-2 cancelled after one Delta; exact partial output remained and no retry/commit occurred");

  let iteratorReturnCalled = false;
  const neverClosingTransport: LLMStreamingTransport = {
    async execute() {
      let firstEvent = true;
      return {
        [Symbol.asyncIterator]() {
          return {
            async next(): Promise<IteratorResult<LLMStreamEvent>> {
              if (firstEvent) {
                firstEvent = false;
                return { done: false, value: mockDelta("partial-before-close") };
              }
              return new Promise<IteratorResult<LLMStreamEvent>>(() => undefined);
            },
            return(): Promise<IteratorResult<LLMStreamEvent>> {
              iteratorReturnCalled = true;
              return new Promise<IteratorResult<LLMStreamEvent>>(() => undefined);
            },
          };
        },
      };
    },
  };
  const stuckIteratorClient = createMockUnifiedClient({
    streamingTransport: neverClosingTransport,
    transport: sequenceTransport([async () => completedResponse()]),
    maxRetries: 1,
  });
  const closeController = new AbortController();
  let closeTimer: ReturnType<typeof setTimeout> | undefined;
  const stuckIteratorTask = stuckIteratorClient.stream({
    input: "iterator cleanup should not block",
    signal: closeController.signal,
    onDelta: () => closeController.abort(),
  });
  const stuckIteratorResult = await Promise.race([
    stuckIteratorTask,
    new Promise<never>((_resolve, reject) => {
      closeTimer = setTimeout(
        () => reject(new Error("stream result waited on a pending iterator.return()")),
        500,
      );
    }),
  ]).finally(() => {
    if (closeTimer !== undefined) clearTimeout(closeTimer);
  });
  assert.equal(stuckIteratorResult.status, "cancelled");
  assert.equal(stuckIteratorResult.stream?.accumulatedText, "partial-before-close");
  assert.equal(stuckIteratorResult.attemptCount, 1);
  assert.equal(iteratorReturnCalled, true);
  console.log("C-2 iterator.return() cleanup did not block cancellation result");

  const timeoutTransport = sequenceStreamingTransport([
    async (_request, signal) =>
      mockStream(["slow"], { kind: "hang", delayMs: 400 }, 0, signal),
  ]);
  const timeoutClient = createMockUnifiedClient({
    streamingTransport: timeoutTransport,
    transport: sequenceTransport([async () => completedResponse()]),
    timeoutMs: 50,
    overallTimeoutMs: 1_000,
  });
  const timed = await timeoutClient.stream({ input: "timeout stream" });
  assert.equal(timed.status, "timeout");
  assert.equal(timeoutTransport.calls, 1);
  assert.equal(timeoutClient.getTurnCount(), 0);
  console.log("C-3 streaming timeout covered event consumption after connect");

  const retryTransport = sequenceStreamingTransport([
    async () =>
      mockStream([], {
        kind: "throw",
        error: Object.assign(new Error("temporary"), {
          status: 503,
          code: "server_error",
        }),
      }),
    async () => mockStream(["ok"], { kind: "completed", finalText: "ok" }),
  ]);
  const retryClient = createMockUnifiedClient({
    streamingTransport: retryTransport,
    transport: sequenceTransport([async () => completedResponse()]),
    maxRetries: 1,
  });
  const retried = await retryClient.stream({ input: "retry before output" });
  assert.equal(retried.status, "completed");
  assert.equal(retried.attemptCount, 2);
  assert.equal(retryTransport.calls, 2);
  assert.equal(retryClient.getTurnCount(), 1);
  console.log("C-4 retry before first output used a new streaming attempt");

  const afterOutputTransport = sequenceStreamingTransport([
    async () =>
      mockStream(["partial"], {
        kind: "throw",
        error: Object.assign(new Error("network down"), {
          status: 503,
          code: "server_error",
        }),
      }),
    async () => mockStream(["should-not-run"], { kind: "completed", finalText: "no" }),
  ]);
  const afterOutputClient = createMockUnifiedClient({
    streamingTransport: afterOutputTransport,
    transport: sequenceTransport([async () => completedResponse()]),
    maxRetries: 2,
  });
  const afterOutput = await afterOutputClient.stream({
    input: "fail after output",
    onDelta: () => undefined,
  });
  assert.notEqual(afterOutput.status, "completed");
  assert.equal(afterOutputTransport.calls, 1);
  assert.equal(afterOutput.stream?.accumulatedText, "partial");
  assert.equal(afterOutputClient.getTurnCount(), 0);
  console.log("C-5 failure after output did not retry");
}

export async function experimentSessionBudget(): Promise<void> {
  console.log("\n=== Experiment D: Session Usage & Budget ===");
  const requestCost = estimateRequestCost("mock-low", 100, 100, testPricing);
  const chatTransport = sequenceTransport([
    async () => completedResponse("chat", mockUsage(100, 50, 20, 10)),
  ]);
  const streamTransport = sequenceStreamingTransport([
    async () =>
      mockStream(["stream"], {
        kind: "completed",
        finalText: "stream",
        usage: mockUsage(80, 40, 10, 5),
      }),
  ]);
  const mixed = createMockUnifiedClient({
    transport: chatTransport,
    streamingTransport: streamTransport,
  });
  await mixed.chat({ input: "chat" });
  await mixed.stream({ input: "stream" });
  const mixedUsage = mixed.getSessionUsage();
  assert.equal(mixedUsage.totalRequests, 2);
  assert.equal(mixedUsage.totalTransportAttempts, 2);
  assert.equal(mixedUsage.knownInputTokens, 180);
  assert.equal(mixedUsage.knownCachedInputTokens, 30);
  assert.equal(mixedUsage.knownOutputTokens, 90);
  assert.equal(mixedUsage.knownReasoningTokens, 15);
  assert.equal(mixedUsage.knownTotalTokens, 270);
  const expectedChat = calculateEstimatedCost(
    "mock-low",
    mockUsage(100, 50, 20, 10),
    testPricing,
  );
  const expectedStream = calculateEstimatedCost(
    "mock-low",
    mockUsage(80, 40, 10, 5),
    testPricing,
  );
  assert.equal(expectedChat.status, "calculated");
  assert.equal(expectedStream.status, "calculated");
  if (expectedChat.status === "calculated" && expectedStream.status === "calculated") {
    assert.ok(
      Math.abs(
        mixedUsage.knownEstimatedCostUsd -
          (expectedChat.cost.totalCost + expectedStream.cost.totalCost),
      ) < 1e-12,
    );
  }
  console.log("D-1 mixed non-streaming and streaming usage accumulated");

  const unknownTransport = sequenceTransport([
    async (_request, signal) => delayResponse(200, signal, completedResponse("late", null)),
  ]);
  const unknownClient = createMockUnifiedClient({
    transport: unknownTransport,
    timeoutMs: 30,
  });
  const unknown = await unknownClient.chat({ input: "timeout" });
  assert.equal(unknown.status, "timeout");
  const unknownUsage = unknownClient.getSessionUsage();
  assert.equal(unknownUsage.unknownUsageAttempts, 1);
  assert.ok(unknownUsage.unconfirmedCostEstimateUsd > 0);
  assert.equal(unknownUsage.knownEstimatedCostUsd, 0);
  console.log("D-2 unknown usage kept a conservative unconfirmed estimate");

  const streamingUnknownTransport = sequenceStreamingTransport([
    async () =>
      mockStream(["completed without usage"], {
        kind: "completed",
        finalText: "completed without usage",
        usage: null,
      }),
    async () =>
      mockStream(["must-not-run"], {
        kind: "completed",
        finalText: "must-not-run",
      }),
  ]);
  const streamingUnknownClient = createMockUnifiedClient({
    streamingTransport: streamingUnknownTransport,
    transport: sequenceTransport([async () => completedResponse()]),
    budgetUsd: requestCost,
  });
  const noUsage = await streamingUnknownClient.stream({
    input: "unknown stream usage",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  assert.equal(noUsage.status, "completed");
  assert.equal(noUsage.usage, null);
  assert.equal(noUsage.estimatedCostUsd, null);
  assert.equal(noUsage.memoryCommitted, true);
  const unknownStreamUsage = streamingUnknownClient.getSessionUsage();
  assert.equal(unknownStreamUsage.knownEstimatedCostUsd, 0);
  assert.ok(unknownStreamUsage.unconfirmedCostEstimateUsd > 0);
  assert.equal(unknownStreamUsage.unknownUsageAttempts, 1);
  assert.equal(
    unknownStreamUsage.unconfirmedCostEstimateUsd,
    requestCost,
  );
  const blockedAfterUnknown = await streamingUnknownClient.stream({
    input: "must be blocked by unknown usage",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  assert.equal(blockedAfterUnknown.status, "budget-blocked");
  assert.equal(streamingUnknownTransport.calls, 1);
  assert.equal(
    streamingUnknownClient.getSessionUsage().unconfirmedCostEstimateUsd,
    requestCost,
  );
  console.log("D-2 streaming Usage=null stayed unavailable; one unconfirmed estimate blocked later work");

  const duplicateTransport = sequenceStreamingTransport([
    async () =>
      mockStream(["dup"], {
        kind: "duplicate-complete",
        finalText: "dup",
        usage: mockUsage(10, 10, 0, 0),
      }),
  ]);
  const duplicateClient = createMockUnifiedClient({
    streamingTransport: duplicateTransport,
    transport: sequenceTransport([async () => completedResponse()]),
  });
  await duplicateClient.stream({ input: "dup" });
  const once = calculateEstimatedCost(
    "mock-low",
    mockUsage(10, 10, 0, 0),
    testPricing,
  );
  assert.equal(once.status, "calculated");
  if (once.status === "calculated") {
    assert.ok(
      Math.abs(
        duplicateClient.getSessionUsage().knownEstimatedCostUsd - once.cost.totalCost,
      ) < 1e-12,
    );
  }
  console.log("D-3 duplicate usage for the same attempt was applied once");

  const chatThenStreamChat = sequenceTransport([
    async () => completedResponse("spent", mockUsage()),
  ]);
  const chatThenStream = sequenceStreamingTransport([
    async () => mockStream(["nope"], { kind: "completed", finalText: "nope" }),
  ]);
  const chatFirst = createMockUnifiedClient({
    transport: chatThenStreamChat,
    streamingTransport: chatThenStream,
    budgetUsd: requestCost,
  });
  await chatFirst.chat({
    input: "spend",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  const blockedStream = await chatFirst.stream({
    input: "blocked",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  assert.equal(blockedStream.status, "budget-blocked");
  assert.equal(chatThenStream.calls, 0);

  const streamThenChatStream = sequenceStreamingTransport([
    async () =>
      mockStream(["spent"], {
        kind: "completed",
        finalText: "spent",
        usage: mockUsage(),
      }),
  ]);
  const streamThenChat = sequenceTransport([
    async () => completedResponse("nope"),
  ]);
  const streamFirst = createMockUnifiedClient({
    transport: streamThenChat,
    streamingTransport: streamThenChatStream,
    budgetUsd: requestCost,
  });
  await streamFirst.stream({
    input: "spend",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  const blockedChat = await streamFirst.chat({
    input: "blocked",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  assert.equal(blockedChat.status, "budget-blocked");
  assert.equal(streamThenChat.calls, 0);
  console.log("D-4 budget guard applied across response modes");

  const boundaryTransport = sequenceTransport([
    async () => completedResponse("boundary", mockUsage()),
  ]);
  const boundaryClient = createMockUnifiedClient({
    transport: boundaryTransport,
    budgetUsd: requestCost,
  });
  const boundary = await boundaryClient.chat({
    input: "boundary",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  assert.equal(boundary.status, "completed");
  const overTransport = sequenceTransport([async () => completedResponse()]);
  const overClient = createMockUnifiedClient({
    transport: overTransport,
    budgetUsd: requestCost - 1e-9,
  });
  const over = await overClient.chat({
    input: "over",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  assert.equal(over.status, "budget-blocked");
  assert.equal(overTransport.calls, 0);

  const unconfirmedTransport = sequenceTransport([
    async (_request, signal) => delayResponse(80, signal, completedResponse("x", null)),
    async () => completedResponse("later"),
  ]);
  const unconfirmedClient = createMockUnifiedClient({
    transport: unconfirmedTransport,
    budgetUsd: requestCost * 1.5,
    timeoutMs: 20,
  });
  await unconfirmedClient.chat({
    input: "unknown",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
    timeoutMs: 20,
  });
  const blockedByUnconfirmed = await unconfirmedClient.chat({
    input: "next",
    estimatedInputTokens: 100,
    maxOutputTokens: 100,
  });
  assert.equal(blockedByUnconfirmed.status, "budget-blocked");
  console.log("D-5 budget boundary and unconfirmed cost were enforced");

  const concurrentTransport = sequenceTransport([
    async (_request, signal) => delayResponse(80, signal),
    async () => completedResponse("second"),
  ]);
  const concurrentClient = createMockUnifiedClient({
    transport: concurrentTransport,
  });
  const firstConcurrent = concurrentClient.chat({ input: "first", timeoutMs: 500 });
  const secondConcurrent = await concurrentClient.chat({ input: "second" });
  const firstResult = await firstConcurrent;
  assert.equal(firstResult.status, "completed");
  assert.equal(secondConcurrent.status, "failed");
  assert.equal(concurrentTransport.calls, 1);
  const afterConcurrent = await concurrentClient.chat({ input: "after concurrent" });
  assert.equal(afterConcurrent.status, "completed");
  assert.equal(concurrentTransport.calls, 2);
  assert.equal(concurrentClient.getTurnCount(), 2);
  console.log("D-6 concurrent request was rejected; lock and state remained usable afterward");
}

export async function experimentReliability(): Promise<void> {
  console.log("\n=== Experiment E: Reliability Integration ===");
  const retryTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => completedResponse("recovered", mockUsage()),
  ]);
  const retryClient = createMockUnifiedClient({
    transport: retryTransport,
    maxRetries: 1,
  });
  const recovered = await retryClient.chat({ input: "retry" });
  assert.equal(recovered.status, "completed");
  assert.equal(recovered.attemptCount, 2);
  assert.equal(recovered.retryCount, 1);
  assert.equal(retryClient.getTurnCount(), 1);
  assert.equal(recovered.usage?.totalTokens !== undefined, true);
  console.log("E-1 retry success stored one turn and kept prior attempt accounting");

  const exhaustedTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => throwError(503, "server_error"),
    async () => completedResponse("after exhaustion"),
  ]);
  const exhaustedClient = createMockUnifiedClient({
    transport: exhaustedTransport,
    maxRetries: 1,
  });
  const exhausted = await exhaustedClient.chat({ input: "exhaust" });
  assert.equal(exhausted.status, "failed");
  assert.equal(exhausted.attemptCount, 2);
  assert.equal(exhaustedTransport.calls, 2);
  assert.equal(exhaustedClient.getTurnCount(), 0);
  const afterExhausted = await exhaustedClient.chat({ input: "after exhaustion" });
  assert.equal(afterExhausted.status, "completed");
  assert.equal(exhaustedTransport.calls, 3);
  assert.equal(exhaustedClient.getTurnCount(), 1);
  console.log("E-2 retry exhaustion stopped without commit; the next request recovered");

  const deadlineTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => completedResponse(),
  ]);
  const deadlineClient = createUnifiedLLMClient({
    model: "mock-low",
    budgetUsd: 10,
    timeoutMs: 500,
    overallTimeoutMs: 40,
    maxRetries: 2,
    maxOutputTokens: 100,
    estimatedInputTokens: 100,
    baseDelayMs: 80,
    maxDelayMs: 80,
    jitter: false,
    pricingTable: testPricing,
    transport: deadlineTransport,
  });
  const deadline = await deadlineClient.chat({ input: "deadline" });
  assert.equal(deadline.status, "deadline-exceeded");
  assert.equal(deadlineTransport.calls, 1);
  console.log("E-3 overall deadline blocked additional retries");

  const retryBudgetTransport = sequenceTransport([
    async () => ({
      ...completedResponse("temporary failure", mockUsage(0, 20_000, 0, 0)),
      status: "failed",
      error: { code: "server_error", message: "temporary" },
    }),
    async () => completedResponse(),
  ]);
  const retryBudgetClient = createMockUnifiedClient({
    transport: retryBudgetTransport,
    budgetUsd: 0.15,
    maxRetries: 2,
  });
  const retryBudget = await retryBudgetClient.chat({
    input: "budget recheck",
    estimatedInputTokens: 1_000,
    maxOutputTokens: 1_000,
  });
  assert.equal(retryBudget.status, "budget-blocked");
  assert.equal(retryBudgetTransport.calls, 1);
  console.log("E-4 retry budget recheck blocked the next transport");

  for (const [status, code, category] of [
    [401, "invalid_api_key", "authentication"],
    [403, "forbidden", "permission-denied"],
    [400, "invalid_request", "invalid-request"],
    [429, "insufficient_quota", "quota-exceeded"],
    [418, "unknown", "unknown"],
  ] as const) {
    const transport = sequenceTransport([async () => throwError(status, code)]);
    const client = createMockUnifiedClient({ transport, maxRetries: 2 });
    const result = await client.chat({ input: "no retry" });
    assert.equal(result.errorCategory, category);
    assert.equal(result.attemptCount, 1);
  }
  const cancelController = new AbortController();
  cancelController.abort();
  const cancelTransport = sequenceTransport([async () => completedResponse()]);
  const cancelClient = createMockUnifiedClient({ transport: cancelTransport });
  const cancelled = await cancelClient.chat({
    input: "already cancelled",
    signal: cancelController.signal,
  });
  assert.equal(cancelled.status, "cancelled");
  assert.equal(cancelTransport.calls, 0);
  const incompleteTransport = sequenceTransport([
    async () => ({
      ...completedResponse("partial"),
      status: "incomplete",
      incompleteReason: "max_output_tokens",
    }),
    async () => completedResponse(),
  ]);
  const incompleteClient = createMockUnifiedClient({
    transport: incompleteTransport,
    maxRetries: 2,
  });
  const incomplete = await incompleteClient.chat({ input: "incomplete" });
  assert.equal(incomplete.status, "incomplete");
  assert.equal(incompleteTransport.calls, 1);
  console.log("E-5 non-retryable errors did not retry");

  const diagnosticTransport = sequenceTransport([
    async () =>
      throwError(
        401,
        "invalid_api_key",
        "Authorization: Bearer fake-day07-bearer-token sk-fake-day07-api-key",
      ),
  ]);
  const diagnosticClient = createMockUnifiedClient({
    transport: diagnosticTransport,
  });
  const diagnostic = await diagnosticClient.chat({ input: "diag" });
  assert.equal(diagnostic.errorCategory, "authentication");
  assert.equal(diagnostic.errorDiagnostics?.errorStage, "transport");
  assert.equal(diagnostic.errorDiagnostics?.httpStatus, 401);
  assert.equal(diagnostic.errorDiagnostics?.errorCode, "invalid_api_key");
  assert.equal(diagnostic.attemptCount, 1);
  const diagnosticMessage = diagnostic.errorDiagnostics?.errorMessage ?? "";
  assert.equal(diagnosticMessage.includes("fake-day07-bearer-token"), false);
  assert.equal(diagnosticMessage.includes("fake-day07-api-key"), false);
  assert.match(diagnosticMessage, /Authorization: \[REDACTED\]/);
  assert.match(diagnosticMessage, /\[REDACTED\]/);
  assert.equal(diagnostic.errorCategory, "authentication");
  assert.equal(diagnostic.errorDiagnostics?.httpStatus, 401);
  assert.equal(diagnostic.errorDiagnostics?.errorCode, "invalid_api_key");
  console.log("E-6 sanitized diagnostics retained category, stage, and status");
}

export async function experimentRegression(): Promise<void> {
  console.log("\n=== Experiment F: End-to-End & Regression Validation ===");
  await runCheck("F-1 Configuration & Request Validation", async () => {
    await experimentUnifiedClient();
  });
  await runCheck("F-2 Transport Injection & API Guard", async () => {
    assert.equal(getExecutionMode([]), "none");
    assert.equal(getExecutionMode(["--local"]), "local");
    assert.equal(getExecutionMode(["--api"]), "api");
    for (const args of [["--api", "--local"], ["--anything"], ["--local", "extra"]]) {
      assert.throws(() => getExecutionMode(args));
      assert.throws(() => assertApiExecutionAllowed(args));
    }
    assert.throws(() => assertApiExecutionAllowed(["--local"]));
    assert.doesNotThrow(() => assertApiExecutionAllowed(["--api"]));
    let guardCalls = 0;
    const guarded = createOpenAITransport(() => {
      guardCalls += 1;
      throw new Error("blocked before client construction");
    });
    await assert.rejects(
      guarded.execute(
        {
          model: "mock-low",
          instructions: "x",
          input: "y",
          maxOutputTokens: 10,
          estimatedInputTokens: 10,
          timeoutMs: 10,
          overallTimeoutMs: 20,
          maxRetries: 0,
          baseDelayMs: 0,
          maxDelayMs: 0,
          jitter: false,
        },
        new AbortController().signal,
      ),
      /blocked before client construction/,
    );
    assert.equal(guardCalls, 1);
    const streamingGuarded = createOpenAIStreamingTransport(() => {
      throw new Error("streaming API guard blocked");
    });
    await assert.rejects(
      streamingGuarded.execute(
        {
          model: "mock-low",
          instructions: "x",
          input: "y",
          maxOutputTokens: 10,
          estimatedInputTokens: 10,
          timeoutMs: 10,
          overallTimeoutMs: 20,
          maxRetries: 0,
          baseDelayMs: 0,
          maxDelayMs: 0,
          jitter: false,
        },
        new AbortController().signal,
      ),
      /streaming API guard blocked/,
    );
    assert.equal(isDirectExecution(path.resolve("another-entry.js")), false);
    assert.equal(isDirectExecution(fileURLToPath(import.meta.url)), true);
  });
  await runCheck("F-3 Prompt & Conversation Integration", experimentConversation);
  await runCheck("F-4 Non-streaming Response Lifecycle", async () => {
    const transport = sequenceTransport([async () => completedResponse("ok")]);
    const client = createMockUnifiedClient({ transport });
    const result = await client.chat({ input: "lifecycle" });
    assert.equal(result.status, "completed");
    assert.equal(result.memoryCommitted, true);
    assert.equal(transport.calls, 1);
  });
  await runCheck("F-5 Streaming Response Lifecycle", experimentStreaming);
  await runCheck("F-6 Timeout, Deadline & Cancellation", async () => {
    const timeoutTransport = sequenceTransport([
      async (_request, signal) => delayResponse(80, signal),
    ]);
    const timeoutClient = createMockUnifiedClient({
      transport: timeoutTransport,
      timeoutMs: 15,
    });
    const timed = await timeoutClient.chat({ input: "timeout" });
    assert.equal(timed.status, "timeout");
    assert.equal(timeoutTransport.signals[0]?.aborted, true);
  });
  await runCheck("F-7 Retry, Backoff & Error Policy", experimentReliability);
  await runCheck("F-8 Usage & Cost Accounting", async () => {
    const usage = mockUsage(100, 50, 20, 15);
    assert.equal(normalizeUsage(usage).nonReasoningTokens, 35);
    const cost = calculateEstimatedCost("mock-low", usage, testPricing);
    assert.equal(cost.status, "calculated");
    if (cost.status === "calculated") {
      assert.equal(cost.usage.reasoningTokens, 15);
    }
  });
  await runCheck("F-9 Budget Guard Across Response Modes", experimentSessionBudget);
  await runCheck("F-10 Memory Commit & Reset", async () => {
    const transport = sequenceTransport([
      async () => completedResponse("saved"),
      async () => completedResponse("   "),
    ]);
    const client = createMockUnifiedClient({ transport });
    await client.chat({ input: "keep" });
    assert.equal(client.getTurnCount(), 1);
    await client.chat({ input: "empty" });
    assert.equal(client.getTurnCount(), 1);
    const cost = client.getSessionUsage().knownEstimatedCostUsd;
    client.resetConversation();
    assert.equal(client.getTurnCount(), 0);
    assert.equal(client.getSessionUsage().knownEstimatedCostUsd, cost);
  });
  await runCheck("F-11 Integrated Failure Scenarios", async () => {
    const transport = sequenceTransport([
      async () => throwError(503, "server_error"),
      async () => completedResponse("after-retry"),
    ]);
    const client = createMockUnifiedClient({ transport, maxRetries: 1 });
    const result = await client.chat({ input: "recover" });
    assert.equal(result.status, "completed");
    assert.equal(result.attemptCount, 2);
    assert.equal(client.getTurnCount(), 1);
  });
  await runCheck("F-12 Existing Module Regression", async () => {
    const memory = new ConversationMemory();
    memory.addTurn("u", "a");
    assert.equal(memory.getRecentTurns(1).length, 2);
    const accumulator = new StreamingResponseAccumulator();
    accumulator.start();
    accumulator.appendDelta("x");
    accumulator.complete("x");
    assert.equal(canSaveAssistantMessage(accumulator.getResult()), true);
    assert.equal(classifyLLMError({ status: 401 }).retryable, false);
    const llm = createLLMClient({
      transport: sequenceTransport([async () => completedResponse("legacy")]),
      budgetUsd: 1,
      pricingTable: testPricing,
    });
    const legacy = await llm.execute({
      model: "mock-low",
      instructions: "legacy",
      input: "still works",
      maxOutputTokens: 10,
      estimatedInputTokens: 10,
      timeoutMs: 100,
      overallTimeoutMs: 200,
      maxRetries: 0,
      baseDelayMs: 0,
      maxDelayMs: 0,
      jitter: false,
    });
    assert.equal(legacy.status, "completed");
    assert.ok(MODEL_PRICING["gpt-6-luna"]);
  });
  console.log("Mock API calls are excluded from actual API usage and cost.");
}

function formatCost(value: number | null): string {
  return value === null ? "unavailable" : `$${value.toFixed(12)}`;
}

function formatMaybe(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return "unavailable";
  return String(value);
}

function printRequestSummary(result: UnifiedLLMResult): void {
  console.log("\n=== Request Summary ===\n");
  console.log("Request ID:", result.requestId);
  console.log("Response Mode:", result.responseMode);
  console.log("Requested Model:", result.requestModel);
  console.log("Response Model:", formatMaybe(result.responseModel));
  console.log("Status:", result.status);
  console.log("Completed:", result.completed);
  console.log("Validation Result:", result.validationResult);
  console.log("Total Latency:", `${result.totalLatencyMs.toFixed(0)} ms`);
  console.log(
    "TTFT:",
    result.ttftMs === null ? "N/A" : `${result.ttftMs.toFixed(0)} ms`,
  );
  console.log("Attempt Count:", result.attemptCount);
  console.log("Retry Count:", result.retryCount);
  console.log("Total Backoff:", `${result.totalBackoffMs.toFixed(0)} ms`);
  const usage = result.usage;
  console.log("Input Tokens:", formatMaybe(usage?.inputTokens));
  console.log("Cached Input Tokens:", formatMaybe(usage?.cachedInputTokens));
  console.log("Output Tokens:", formatMaybe(usage?.outputTokens));
  console.log("Reasoning Tokens:", formatMaybe(usage?.reasoningTokens));
  console.log("Non-reasoning Output Tokens:", formatMaybe(usage?.nonReasoningTokens));
  console.log("Total Tokens:", formatMaybe(usage?.totalTokens));
  console.log("Estimated Request Cost:", formatCost(result.estimatedCostUsd));
  console.log(
    "Unconfirmed Cost Estimate:",
    formatCost(result.unconfirmedCostEstimateUsd),
  );
  console.log("Memory Messages Before:", result.memoryMessagesBefore);
  console.log("Memory Messages After:", result.memoryMessagesAfter);
  console.log("Memory Turns Before:", result.memoryTurnsBefore);
  console.log("Memory Turns After:", result.memoryTurnsAfter);
  console.log("Memory Committed:", result.memoryCommitted);
  if (result.responseMode === "streaming") {
    console.log("Event Count:", formatMaybe(result.stream?.eventCount));
    console.log("Delta Count:", formatMaybe(result.stream?.deltaCount));
    console.log(
      "Accumulated Text Length:",
      formatMaybe(result.stream?.accumulatedText.length),
    );
    console.log(
      "Final Text Length:",
      result.stream?.finalText === null || result.stream?.finalText === undefined
        ? "unavailable"
        : result.stream.finalText.length,
    );
    console.log("Exact Match:", formatMaybe(result.stream?.exactMatch));
  }
  if (result.responseText) {
    console.log("\n[Response]");
    console.log(result.responseText);
  }
}

function printSessionSummary(
  client: ReturnType<typeof createUnifiedLLMClient>,
): void {
  const usage = client.getSessionUsage();
  console.log("\n=== Session Usage Summary ===\n");
  console.log("Total Requests:", usage.totalRequests);
  console.log("Total Transport Attempts:", usage.totalTransportAttempts);
  console.log("Completed Requests:", usage.completedRequests);
  console.log("Incomplete Requests:", usage.incompleteRequests);
  console.log("Failed Requests:", usage.failedRequests);
  console.log("Cancelled Requests:", usage.cancelledRequests);
  console.log("Known Input Tokens:", usage.knownInputTokens);
  console.log("Known Cached Input Tokens:", usage.knownCachedInputTokens);
  console.log("Known Output Tokens:", usage.knownOutputTokens);
  console.log("Known Reasoning Tokens:", usage.knownReasoningTokens);
  console.log("Known Total Tokens:", usage.knownTotalTokens);
  console.log("Known Estimated Cost:", formatCost(usage.knownEstimatedCostUsd));
  console.log(
    "Unconfirmed Cost Estimate:",
    formatCost(usage.unconfirmedCostEstimateUsd),
  );
  console.log("Unknown Usage Attempts:", usage.unknownUsageAttempts);
  console.log("Budget:", formatCost(usage.budgetUsd));
  console.log(
    "Estimated Remaining Budget:",
    formatCost(usage.estimatedRemainingBudgetUsd),
  );
  console.log("Final Memory Messages:", client.getMessageCount());
  console.log("Final Memory Turns:", client.getTurnCount());
  console.log(
    "Estimated prices are project training values, not the actual bill.",
  );
}

function resolveLowCostModel(): string {
  const model =
    process.env.OPENAI_LOW_COST_MODEL?.trim() ||
    process.env.OPENAI_MODEL?.trim();
  if (!model) {
    throw new Error(
      "Set OPENAI_LOW_COST_MODEL or the existing OPENAI_MODEL first.",
    );
  }
  return model;
}

function assertModelAndPricingConfirmed(model: string): void {
  const modelConfirmed =
    process.env.DAY07_MODEL_IDS_CONFIRMED === "true" ||
    process.env.DAY06_MODEL_IDS_CONFIRMED === "true";
  const pricingConfirmed =
    process.env.DAY07_PRICING_CONFIRMED === "true" ||
    process.env.DAY06_PRICING_CONFIRMED === "true";
  if (!modelConfirmed) {
    throw new Error(
      "Confirm the configured model ID from a trusted source, then set DAY07_MODEL_IDS_CONFIRMED=true. No model-list API call is made by this project.",
    );
  }
  if (!pricingConfirmed) {
    throw new Error(
      "The checked-in model prices are training placeholders. Verify and update the model price entry, then set DAY07_PRICING_CONFIRMED=true.",
    );
  }
  if (!MODEL_PRICING[model]) {
    throw new Error(
      `Model "${model}" has no pricing entry. Verify its current prices and register them in src/utils/token-cost.ts before making a request.`,
    );
  }
}

async function runApiIntegration(): Promise<void> {
  assertApiExecutionAllowed();
  const model = resolveLowCostModel();
  assertModelAndPricingConfirmed(model);
  const client = createUnifiedLLMClient({
    model,
    instructions: "너는 시니어 개발자야. 이전 대화를 기억하고 한국어로 답해.",
    ...apiDefaults,
    transport: createOpenAITransport(assertApiExecutionAllowed),
    streamingTransport: createOpenAIStreamingTransport(assertApiExecutionAllowed),
  });

  const first = await client.chat({
    input: "내 프로젝트 이름은 ai-agent-lab이고 TypeScript로 개발하고 있어.",
  });
  printRequestSummary(first);
  if (first.status !== "completed" || !first.validationPassed) {
    printSessionSummary(client);
    process.exitCode = 1;
    return;
  }

  const second = await client.chat({
    input: "내 프로젝트 이름과 개발 언어가 뭐였지?",
  });
  printRequestSummary(second);
  const secondText = second.responseText ?? "";
  const remembered =
    second.status === "completed" &&
    second.validationPassed &&
    secondText.includes("ai-agent-lab") &&
    secondText.includes("TypeScript");
  if (!remembered) {
    console.log(
      "Conversation check: the second response did not clearly include both the project name and language.",
    );
    printSessionSummary(client);
    process.exitCode = 1;
    return;
  }

  const third = await client.stream({
    input: "지금까지 이야기한 프로젝트를 3문장으로 소개해줘.",
    onDelta: (delta) => {
      process.stdout.write(delta);
    },
  });
  process.stdout.write("\n");
  printRequestSummary(third);
  if (
    third.status !== "completed" ||
    !third.validationPassed ||
    client.getTurnCount() !== 3 ||
    client.getMessageCount() !== 6
  ) {
    process.exitCode = 1;
  }
  printSessionSummary(client);
}

function isDirectExecution(entryPoint = process.argv[1]): boolean {
  if (!entryPoint) return false;
  const currentFile = path.resolve(fileURLToPath(import.meta.url));
  const executedFile = path.resolve(entryPoint);
  if (process.platform === "win32") {
    return currentFile.toLowerCase() === executedFile.toLowerCase();
  }
  return (
    currentFile === executedFile ||
    import.meta.url === pathToFileURL(executedFile).href
  );
}

async function main(): Promise<void> {
  let mode: ExecutionMode;
  try {
    mode = getExecutionMode(process.argv.slice(2));
  } catch (error) {
    console.error(safeErrorMessage(error));
    process.exitCode = 1;
    return;
  }
  if (mode === "none") {
    console.log(
      "Choose npm run day07:local for mock validation or npm run day07 for the API integration experiment.",
    );
    return;
  }
  if (mode === "local") {
    await experimentRegression();
    console.log("\nActual API Calls: 0");
    console.log("Actual API Cost: $0");
    return;
  }
  assertApiExecutionAllowed();
  await runApiIntegration();
}

if (isDirectExecution()) {
  main().catch((error: unknown) => {
    console.error(safeErrorMessage(error));
    process.exitCode = 1;
  });
}
