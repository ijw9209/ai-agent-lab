import "dotenv/config";
import assert from "node:assert/strict";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import OpenAI from "openai";
import type { ResponseStreamEvent } from "openai/resources/responses/responses.js";
import {
  calculateEstimatedCost,
  createSessionCostAccumulator,
  MODEL_PRICING,
  normalizeUsage,
  type CostCalculationResult,
  type NormalizedTokenUsage,
  type UsageLike,
} from "../utils/token-cost.js";
import { ConversationMemory } from "../utils/conversation-memory.js";
import {
  canSaveAssistantMessage,
  isExactMatch,
  isTerminalStatus,
  StreamingResponseAccumulator,
  type StreamingResult,
  type StreamingStatus,
} from "../utils/streaming-response.js";

const maxOutputTokens = 1000;
const cancellationMaxOutputTokens = 2000;
const cancellationDeltaThreshold = 5;
const mockDelayMs = 80;

const comparisonInstructions = `
너는 시니어 소프트웨어 엔지니어다.

질문에 대해 정확하고 이해하기 쉽게 설명한다.
불확실한 정보는 임의로 생성하지 않는다.
답변은 한국어로 작성한다.
`.trim();
const comparisonInput = `
React의 Virtual DOM과 Reconciliation의 개념 및 관계를 설명해줘.

다음 내용을 포함해줘.
1. Virtual DOM의 개념
2. Reconciliation의 개념
3. 상태 변경 이후 UI 갱신 과정
4. 실제 DOM과의 관계

전체 답변은 약 8문장으로 작성해줘.
`.trim();
const accumulationInstructions = `
너는 소프트웨어 엔지니어링을 설명하는 기술 교육자다.

한국어로 정확하고 간결하게 답변한다.
답변은 5문장 이내로 작성한다.
`.trim();
const accumulationInput = "데이터베이스 트랜잭션과 ACID의 관계를 설명해줘.";
const cancellationInstructions = `
너는 시니어 소프트웨어 엔지니어이자 기술 교육자다.

한국어로 정확하고 상세하게 설명한다.
각 개념의 정의와 실무 활용 사례를 포함한다.
`.trim();
const cancellationInput = `
웹 애플리케이션의 성능 최적화 방법을 20가지 설명해줘.

프론트엔드, 백엔드, 데이터베이스, 네트워크 관점에서 구분하고,
각 항목마다 개념과 적용 사례를 설명해줘.
`.trim();

// ---------------------------------------------------------------------------
// 이벤트 처리에 필요한 필드만 정의한 구조적 타입.
// 실제 SDK 이벤트와 Mock 이벤트가 타입 단언 없이 같은 처리 로직을 사용한다.
// ---------------------------------------------------------------------------

interface OutputItemLike {
  type: string;
  content?: readonly { type: string; text?: string }[] | null;
}

interface StreamResponseLike {
  model?: string | null;
  status?: string | null;
  output?: readonly OutputItemLike[] | null;
  usage?: UsageLike | null;
  error?: { code?: string | null; message?: string | null } | null;
  incomplete_details?: { reason?: string | null } | null;
}

type HandledStreamEvent =
  | {
      type:
        | "response.created"
        | "response.in_progress"
        | "response.completed"
        | "response.incomplete"
        | "response.failed";
      response: StreamResponseLike;
    }
  | {
      type: "response.output_text.delta";
      delta: string;
      output_index: number;
      content_index: number;
    }
  | {
      type: "response.output_text.done";
      output_index: number;
      content_index: number;
    }
  | { type: "error"; code?: string | null; message?: string | null };

// 그 외 이벤트는 개수만 집계한다.
type OtherStreamEvent =
  | Exclude<ResponseStreamEvent, { type: HandledStreamEvent["type"] }>
  | { type: "response.reasoning_summary_text.delta"; delta: string };

type StreamEvent = HandledStreamEvent | OtherStreamEvent;

interface CancellationOptions {
  controller: AbortController;
  afterDeltaCount: number;
}

interface ConsumeOptions {
  onText?: (delta: string) => void;
  cancellation?: CancellationOptions;
  now?: () => number;
}

interface StreamOutcome {
  result: StreamingResult;
  responseStatus: string | null;
  createdStatus: string | null;
  inProgressStatus: string | null;
  finishedTextPartCount: number;
  model: string | null;
  usage: UsageLike | null;
  cancellationRequested: boolean;
  cancellationRequestedAtMs: number | null;
  // 취소 요청 이후 클라이언트 반복문이 실제로 끝난 방식
  cancellationEnd: "loop-ended" | "exception" | null;
}

interface ExperimentRequest {
  instructions: string;
  input: string;
  maxOutputTokens: number;
}

// ---------------------------------------------------------------------------
// API 실행 가드 및 Client
// ---------------------------------------------------------------------------

type ExecutionMode = "local" | "api" | "none" | "conflict";

let client: OpenAI | undefined;

function getExecutionMode(args: readonly string[]): ExecutionMode {
  const localRequested = args.includes("--local");
  const apiRequested = args.includes("--api");
  if (localRequested && apiRequested) {
    return "conflict";
  }
  if (localRequested) {
    return "local";
  }
  if (apiRequested) {
    return "api";
  }
  return "none";
}

function assertApiExecutionAllowed(
  args: readonly string[] = process.argv,
): void {
  if (getExecutionMode(args) !== "api") {
    throw new Error(
      "API request blocked: explicitly pass only --api to enable API experiments.",
    );
  }
}

function getClient(): OpenAI {
  assertApiExecutionAllowed();
  client ??= new OpenAI({
    maxRetries: 0,
    timeout: 30_000,
  });
  return client;
}

function getModel(): string {
  const model = process.env.OPENAI_MODEL?.trim();
  if (!model) {
    throw new Error("OPENAI_MODEL is required");
  }
  return model;
}

function redactSecrets(message: string): string {
  const apiKey = process.env.OPENAI_API_KEY?.trim();
  const withoutKey = apiKey
    ? message.split(apiKey).join("[REDACTED]")
    : message;
  return withoutKey.replace(/\bsk-[A-Za-z0-9_*.-]+/g, "[REDACTED]");
}

function getSafeErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return redactSecrets(`${error.constructor.name}: ${error.message}`);
  }
  return "Unknown error";
}

function describeApiError(
  error: { code?: string | null; message?: string | null } | null | undefined,
  fallback: string,
): string {
  const code = typeof error?.code === "string" ? error.code : "";
  const message = typeof error?.message === "string" ? error.message : "";
  const description = [code, message].filter(Boolean).join(": ");
  return description ? redactSecrets(description) : fallback;
}

// ---------------------------------------------------------------------------
// 토큰 사용량 및 비용
// ---------------------------------------------------------------------------

interface UsageReport {
  usage: NormalizedTokenUsage | null;
  cost: CostCalculationResult;
}

function buildUsageReport(
  model: string,
  usage: UsageLike | null | undefined,
): UsageReport {
  try {
    return {
      // 토큰 출력은 모델 가격 등록 여부와 독립적이다.
      usage: usage ? normalizeUsage(usage) : null,
      cost: calculateEstimatedCost(model, usage),
    };
  } catch (error) {
    return {
      usage: null,
      cost: {
        status: "unavailable",
        model,
        reason: `usage 데이터가 올바르지 않습니다. (${getSafeErrorMessage(error)})`,
      },
    };
  }
}

function createCostTracker() {
  const sessionCosts = createSessionCostAccumulator();
  let attemptedRequests = 0;
  let requestsWithUsage = 0;
  let requestsWithoutCost = 0;

  return {
    // 요청마다 기록 함수를 하나 만들고, 두 번째 호출부터는 누적하지 않는다.
    beginRequest(requestedModel: string) {
      attemptedRequests += 1;
      let recorded: UsageReport | null = null;
      return (
        usage: UsageLike | null | undefined,
        responseModel?: string | null,
      ): UsageReport => {
        if (recorded) {
          return recorded;
        }
        recorded = buildUsageReport(responseModel || requestedModel, usage);
        if (recorded.usage) {
          requestsWithUsage += 1;
        }
        if (recorded.cost.status === "unavailable") {
          requestsWithoutCost += 1;
        }
        sessionCosts.add(recorded.cost);
        return recorded;
      };
    },
    getSummary() {
      return {
        attemptedRequests,
        requestsWithUsage,
        requestsWithoutCost,
        totalCost: sessionCosts.getTotal(),
      };
    },
  };
}

// 실제 API 요청 전용. Mock 검증은 별도의 tracker를 만든다.
const apiCostTracker = createCostTracker();

function formatCost(cost: number | undefined): string {
  return cost === undefined ? "unavailable" : `$${cost.toFixed(12)}`;
}

function printUsageReport(report: UsageReport): void {
  const { usage, cost } = report;
  console.log("\n[Token Usage]");
  console.log("Input Tokens:", usage?.inputTokens ?? "unavailable");
  console.log(
    "Cached Input Tokens:",
    usage?.cachedInputTokens ?? "unavailable",
  );
  console.log(
    "Uncached Input Tokens:",
    usage?.uncachedInputTokens ?? "unavailable",
  );
  console.log("Output Tokens:", usage?.outputTokens ?? "unavailable");
  console.log("Reasoning Tokens:", usage?.reasoningTokens ?? "unavailable");
  console.log(
    "Non-Reasoning Output Tokens:",
    usage?.nonReasoningTokens ?? "unavailable",
  );
  console.log("Total Tokens:", usage?.totalTokens ?? "unavailable");

  const estimated = cost.status === "calculated" ? cost.cost : undefined;
  const summary = apiCostTracker.getSummary();
  console.log("\n[Estimated Cost]");
  console.log("학습용 가격 설정에 따른 예상 비용이며 실제 청구액이 아닙니다.");
  console.log("Estimated Input Cost:", formatCost(estimated?.inputCost));
  console.log(
    "Estimated Cached Input Cost:",
    formatCost(estimated?.cachedInputCost),
  );
  console.log("Estimated Output Cost:", formatCost(estimated?.outputCost));
  console.log("Estimated Total Cost:", formatCost(estimated?.totalCost));
  if (cost.status === "unavailable") {
    console.log("Cost Unavailable Reason:", cost.reason);
    console.log("비용을 확인할 수 없다는 뜻이며 무료라는 의미가 아닙니다.");
  }
  console.log(
    "Session Estimated Cost:",
    summary.requestsWithoutCost > 0
      ? `${formatCost(summary.totalCost)} (확인 가능한 비용의 합계, 확인 불가 요청 ${summary.requestsWithoutCost}건 제외)`
      : formatCost(summary.totalCost),
  );
  console.log("API Requests Attempted:", summary.attemptedRequests);
  console.log("API Requests With Usage:", summary.requestsWithUsage);
}

// ---------------------------------------------------------------------------
// Streaming 이벤트 처리 (실제 API와 Mock 공용)
// ---------------------------------------------------------------------------

type FinalTextExtraction =
  | { ok: true; text: string }
  | { ok: false; reason: string };

// SDK는 Streaming 이벤트의 response에 output_text 편의 속성을 추가하지 않는다.
function extractFinalText(
  output: readonly OutputItemLike[] | null | undefined,
): FinalTextExtraction {
  if (!Array.isArray(output)) {
    return { ok: false, reason: "최종 응답에 output 배열이 없습니다." };
  }
  let text = "";
  for (const item of output) {
    if (item.type === "reasoning") {
      continue;
    }
    if (item.type !== "message" || !item.content) {
      return {
        ok: false,
        reason: `구현 한계: 지원하지 않는 output item (${item.type})`,
      };
    }
    for (const part of item.content) {
      if (part.type !== "output_text" || typeof part.text !== "string") {
        return {
          ok: false,
          reason: `구현 한계: 지원하지 않는 content part (${part.type})`,
        };
      }
      text += part.text;
    }
  }
  return { ok: true, text };
}

async function consumeStream(
  openStream: () =>
    | AsyncIterable<StreamEvent>
    | Promise<AsyncIterable<StreamEvent>>,
  options: ConsumeOptions = {},
): Promise<StreamOutcome> {
  const now = options.now ?? (() => performance.now());
  const accumulator = new StreamingResponseAccumulator(now);
  const cancellation = options.cancellation;
  const isAborted = () => cancellation?.controller.signal.aborted ?? false;
  const isFinished = () => isTerminalStatus(accumulator.getResult().status);

  const outcome: Omit<StreamOutcome, "result"> = {
    responseStatus: null,
    createdStatus: null,
    inProgressStatus: null,
    finishedTextPartCount: 0,
    model: null,
    usage: null,
    cancellationRequested: false,
    cancellationRequestedAtMs: null,
    cancellationEnd: null,
  };
  let lastPart: { outputIndex: number; contentIndex: number } | null = null;
  let outOfOrderParts = false;

  const recordFinalResponse = (response: StreamResponseLike) => {
    outcome.responseStatus = response.status ?? null;
    outcome.model = response.model ?? outcome.model;
    // 종료 이벤트는 한 번만 처리되므로 usage도 한 번만 기록된다.
    outcome.usage = response.usage ?? null;
  };

  const startedAt = now();
  accumulator.start();
  try {
    const stream = await openStream();
    for await (const event of stream) {
      // 취소가 먼저 확정되었거나 이미 종료된 뒤 도착한 이벤트는 처리하지 않는다.
      if (isAborted() || isFinished()) {
        continue;
      }
      accumulator.recordEvent(event.type);

      switch (event.type) {
        case "response.created":
          outcome.createdStatus = event.response.status ?? null;
          outcome.responseStatus = outcome.createdStatus;
          outcome.model = event.response.model ?? null;
          break;
        case "response.in_progress":
          outcome.inProgressStatus = event.response.status ?? null;
          outcome.responseStatus = outcome.inProgressStatus;
          break;
        case "response.output_text.delta": {
          if (event.delta.length === 0) {
            break;
          }
          if (
            lastPart &&
            (event.output_index < lastPart.outputIndex ||
              (event.output_index === lastPart.outputIndex &&
                event.content_index < lastPart.contentIndex))
          ) {
            outOfOrderParts = true;
          }
          lastPart = {
            outputIndex: event.output_index,
            contentIndex: event.content_index,
          };
          accumulator.appendDelta(event.delta);
          options.onText?.(event.delta);

          if (
            cancellation &&
            accumulator.getResult().textDeltaCount >=
              cancellation.afterDeltaCount
          ) {
            outcome.cancellationRequested = true;
            outcome.cancellationRequestedAtMs = Math.max(0, now() - startedAt);
            // 직접 break하지 않고 Stream이 실제로 종료되기를 기다린다.
            cancellation.controller.abort();
          }
          break;
        }
        case "response.output_text.done":
          // 개별 텍스트 부분의 완료일 뿐 전체 응답 완료가 아니다.
          outcome.finishedTextPartCount += 1;
          break;
        case "response.completed": {
          recordFinalResponse(event.response);
          if (event.response.status !== "completed") {
            accumulator.markError(
              `response.completed의 status가 예상과 다릅니다: ${event.response.status ?? "unknown"}`,
            );
            break;
          }
          if (outOfOrderParts) {
            accumulator.markError(
              "구현 한계: 여러 텍스트 부분의 Delta가 순서와 다르게 도착했습니다.",
            );
            break;
          }
          const extraction = extractFinalText(event.response.output);
          if (extraction.ok) {
            accumulator.complete(extraction.text);
          } else {
            accumulator.markError(extraction.reason);
          }
          break;
        }
        case "response.incomplete":
          recordFinalResponse(event.response);
          accumulator.markIncomplete(
            event.response.incomplete_details?.reason ?? null,
          );
          break;
        case "response.failed":
          recordFinalResponse(event.response);
          accumulator.markFailed(
            describeApiError(event.response.error, "Response failed"),
          );
          break;
        case "error":
          accumulator.markError(describeApiError(event, "Stream error event"));
          break;
        default:
          // reasoning 등 그 외 이벤트는 일반 텍스트로 처리하지 않는다.
          break;
      }
    }

    if (!isFinished()) {
      if (isAborted()) {
        outcome.cancellationEnd = "loop-ended";
        accumulator.cancel();
      } else {
        accumulator.markInterrupted();
      }
    }
  } catch (error) {
    if (!isFinished()) {
      // 이 요청의 AbortSignal이 취소된 경우에만 사용자 취소로 본다.
      if (isAborted()) {
        outcome.cancellationEnd = "exception";
        accumulator.cancel();
      } else {
        accumulator.markError(getSafeErrorMessage(error));
      }
    }
  }

  return { ...outcome, result: accumulator.getResult() };
}

function saveTurnIfAllowed(
  memory: ConversationMemory,
  userContent: string,
  result: StreamingResult,
): boolean {
  if (!canSaveAssistantMessage(result) || result.finalText === null) {
    return false;
  }
  memory.addTurn(userContent, result.finalText);
  return true;
}

// ---------------------------------------------------------------------------
// API 요청
// ---------------------------------------------------------------------------

async function requestNonStreaming(request: ExperimentRequest) {
  assertApiExecutionAllowed();
  const model = getModel();
  const apiClient = getClient();
  const recordUsage = apiCostTracker.beginRequest(model);

  const startTime = performance.now();
  try {
    const response = await apiClient.responses.create({
      model,
      instructions: request.instructions,
      input: request.input,
      max_output_tokens: request.maxOutputTokens,
      store: false,
      stream: false,
    });
    const totalLatencyMs = performance.now() - startTime;
    return {
      response,
      errorMessage: null,
      totalLatencyMs,
      report: recordUsage(response.usage, response.model),
    };
  } catch (error) {
    const totalLatencyMs = performance.now() - startTime;
    return {
      response: null,
      errorMessage: getSafeErrorMessage(error),
      totalLatencyMs,
      report: recordUsage(null),
    };
  }
}

async function requestStreaming(
  request: ExperimentRequest,
  cancellation?: CancellationOptions,
): Promise<{ outcome: StreamOutcome; report: UsageReport }> {
  assertApiExecutionAllowed();
  const model = getModel();
  const apiClient = getClient();
  const recordUsage = apiCostTracker.beginRequest(model);

  const outcome = await consumeStream(
    async () => {
      const stream = await apiClient.responses.create(
        {
          model,
          instructions: request.instructions,
          input: request.input,
          max_output_tokens: request.maxOutputTokens,
          store: false,
          stream: true,
        },
        { signal: cancellation?.controller.signal },
      );
      return stream;
    },
    {
      onText: writeText,
      ...(cancellation ? { cancellation } : {}),
    },
  );
  process.stdout.write("\n");
  markUnexpectedOutcome(outcome.result);

  return { outcome, report: recordUsage(outcome.usage, outcome.model) };
}

// ---------------------------------------------------------------------------
// 출력 도우미
// ---------------------------------------------------------------------------

function writeText(delta: string): void {
  process.stdout.write(delta);
}

function formatMs(value: number | null): string {
  return value === null ? "N/A" : `${value.toFixed(0)} ms`;
}

function formatMatch(result: StreamingResult): string {
  const match = isExactMatch(result);
  return match === null ? "unavailable" : String(match);
}

function markUnexpectedOutcome(result: StreamingResult): void {
  if (
    result.status === "failed" ||
    result.status === "error" ||
    result.status === "interrupted"
  ) {
    process.exitCode = 1;
  }
}

function printOutcomeDetails(result: StreamingResult): void {
  if (result.status === "incomplete") {
    console.log("Incomplete Reason:", result.incompleteReason ?? "unavailable");
  }
  if (result.errorMessage !== null) {
    console.log("Error Message:", result.errorMessage);
  }
}

function printEventTypeCounts(result: StreamingResult): void {
  console.log("\n[Event Type Counts]");
  const entries = Object.entries(result.eventTypeCounts);
  if (entries.length === 0) {
    console.log("(none)");
  }
  for (const [eventType, count] of entries) {
    console.log(`${eventType}: ${count}`);
  }
  console.log("Event 수와 Delta 수는 Token 수와 동일하지 않습니다.");
}

// ---------------------------------------------------------------------------
// API 실습
// ---------------------------------------------------------------------------

// Experiment A-1: 전체 응답을 한 번에 받는다.
async function experimentNonStreaming() {
  assertApiExecutionAllowed();
  console.log("=== Experiment A-1: Non-Streaming ===");
  const { response, errorMessage, totalLatencyMs, report } =
    await requestNonStreaming({
      instructions: comparisonInstructions,
      input: comparisonInput,
      maxOutputTokens,
    });

  if (!response) {
    console.log("\nStatus: error");
    console.log("Completed: false");
    console.log("Error Message:", errorMessage);
    console.log("First Text Latency: N/A");
    console.log("Total Latency:", formatMs(totalLatencyMs));
    printUsageReport(report);
    process.exitCode = 1;
    return;
  }

  const outputText = response.output_text ?? "";
  console.log("\nAI Response:");
  console.log(outputText);
  console.log("\nModel:", response.model);
  console.log("Status:", response.status ?? "unavailable");
  console.log("Completed:", response.status === "completed");
  console.log(
    "Incomplete Reason:",
    response.incomplete_details?.reason ?? "N/A",
  );
  if (response.error) {
    console.log(
      "Error Message:",
      describeApiError(response.error, "Response failed"),
    );
  }
  if (response.status === "failed") {
    process.exitCode = 1;
  }
  console.log("First Text Latency: N/A");
  console.log("Total Latency:", formatMs(totalLatencyMs));
  console.log("Output String Length:", outputText.length);
  printUsageReport(report);
}

// Experiment A-2: 같은 요청을 Streaming으로 받는다.
async function experimentStreaming() {
  assertApiExecutionAllowed();
  console.log("=== Experiment A-2: Streaming ===");
  console.log("\nAI Response:");
  const { outcome, report } = await requestStreaming({
    instructions: comparisonInstructions,
    input: comparisonInput,
    maxOutputTokens,
  });
  const { result } = outcome;

  console.log("\nModel:", outcome.model ?? "unavailable");
  console.log("Streaming Status:", result.status);
  console.log("Response Status:", outcome.responseStatus ?? "unavailable");
  console.log("Completed:", result.completed);
  printOutcomeDetails(result);
  console.log(
    "First Text Latency (TTFT Approx.):",
    formatMs(result.firstTextLatencyMs),
  );
  console.log("Total Latency:", formatMs(result.totalLatencyMs));
  console.log("Generation Duration:", formatMs(result.generationDurationMs));
  console.log("Text Delta Count:", result.textDeltaCount);
  console.log("Event Count:", result.eventCount);
  console.log("Output String Length:", result.accumulatedText.length);
  console.log("Created Event Status:", outcome.createdStatus ?? "unavailable");
  console.log(
    "In Progress Event Status:",
    outcome.inProgressStatus ?? "unavailable",
  );
  console.log("Finished Text Part Count:", outcome.finishedTextPartCount);
  console.log("Exact Match:", formatMatch(result));
  console.log(
    "First Text Latency는 클라이언트에서 관찰한 TTFT 근사값입니다. A-1과 별개의 요청이므로 단일 결과로 생성 속도 향상을 판단하지 않습니다.",
  );
  printEventTypeCounts(result);
  printUsageReport(report);
}

// Experiment B: 누적 텍스트와 최종 응답을 비교하고 Memory 저장 여부를 판단한다.
async function experimentDeltaAccumulation() {
  assertApiExecutionAllowed();
  console.log("=== Experiment B: Delta Accumulation ===");
  console.log("\nLive Response:");
  const { outcome, report } = await requestStreaming({
    instructions: accumulationInstructions,
    input: accumulationInput,
    maxOutputTokens,
  });
  const { result } = outcome;

  const memory = new ConversationMemory();
  const messageCountBefore = memory.getMessageCount();
  const turnCountBefore = memory.getTurnCount();
  saveTurnIfAllowed(memory, accumulationInput, result);

  console.log("\nAccumulated Text:");
  console.log(result.accumulatedText);
  console.log("Final Response Text:");
  console.log(result.finalText ?? "unavailable");
  console.log("\nStreaming Status:", result.status);
  printOutcomeDetails(result);
  console.log("Accumulated String Length:", result.accumulatedText.length);
  console.log(
    "Final String Length:",
    result.finalText?.length ?? "unavailable",
  );
  console.log("Exact Match:", formatMatch(result));
  console.log("Completed:", result.completed);
  console.log("\nText Delta Count:", result.textDeltaCount);
  console.log("Output Tokens:", report.usage?.outputTokens ?? "unavailable");
  console.log(
    "Non-Reasoning Output Tokens:",
    report.usage?.nonReasoningTokens ?? "unavailable",
  );
  console.log("\nCan Save Assistant Message:", canSaveAssistantMessage(result));
  console.log("Memory Message Count Before:", messageCountBefore);
  console.log("Memory Message Count After:", memory.getMessageCount());
  console.log("Memory Turn Count Before:", turnCountBefore);
  console.log("Memory Turn Count After:", memory.getTurnCount());
  console.log(
    "Exact Match는 누적 로직 검증이며 답변 내용의 사실적 정확성을 검증하지 않습니다.",
  );
  printEventTypeCounts(result);
  printUsageReport(report);
}

// Experiment C: 정해진 수의 Delta를 받은 뒤 요청을 취소한다.
async function experimentStreamingCancellation() {
  assertApiExecutionAllowed();
  console.log("=== Experiment C: Streaming Cancellation ===");
  console.log("\nPartial Response:");
  const controller = new AbortController();
  const { outcome, report } = await requestStreaming(
    {
      instructions: cancellationInstructions,
      input: cancellationInput,
      maxOutputTokens: cancellationMaxOutputTokens,
    },
    { controller, afterDeltaCount: cancellationDeltaThreshold },
  );
  const { result } = outcome;
  const cancellationObserved = result.status === "cancelled";

  console.log(
    `\nCancellation Trigger: ${cancellationDeltaThreshold} Non-Empty Text Deltas`,
  );
  console.log("Cancellation Requested:", outcome.cancellationRequested);
  console.log("Cancellation Observed:", cancellationObserved);
  console.log(
    "Cancellation Requested At:",
    outcome.cancellationRequestedAtMs === null
      ? "N/A"
      : `${formatMs(outcome.cancellationRequestedAtMs)} after request start`,
  );
  console.log("Cancellation End:", outcome.cancellationEnd ?? "N/A");
  if (!cancellationObserved) {
    console.log("취소가 실제로 발생하지 않았습니다.");
  }
  console.log("Streaming Status:", result.status);
  console.log("Completed:", result.completed);
  printOutcomeDetails(result);
  console.log("\nReceived Text Delta Count:", result.textDeltaCount);
  console.log("Partial Response String Length:", result.accumulatedText.length);
  console.log("First Text Latency:", formatMs(result.firstTextLatencyMs));
  console.log("Total Latency:", formatMs(result.totalLatencyMs));
  console.log("\nCan Save Assistant Message:", canSaveAssistantMessage(result));
  console.log("\nUsage Available:", report.usage !== null);
  console.log(
    "Estimated Cost:",
    formatCost(
      report.cost.status === "calculated"
        ? report.cost.cost.totalCost
        : undefined,
    ),
  );
  console.log(
    "클라이언트 취소가 서버 측 생성을 즉시 중단하거나 비용을 없앤다고 보장하지 않습니다. 실제 청구액은 별도로 확인해야 합니다.",
  );
  printEventTypeCounts(result);
  printUsageReport(report);
}

// ---------------------------------------------------------------------------
// Mock Streaming
// ---------------------------------------------------------------------------

type MockEnding =
  | { kind: "completed"; finalText: string; usage?: UsageLike }
  | { kind: "incomplete"; reason: string }
  | { kind: "failed"; message: string }
  | { kind: "throw"; message: string }
  | { kind: "none" };

function mockDelta(delta: string): StreamEvent {
  return {
    type: "response.output_text.delta",
    delta,
    output_index: 0,
    content_index: 0,
  };
}

function mockCompleted(
  finalText: string,
  usage: UsageLike | null = null,
): StreamEvent {
  return {
    type: "response.completed",
    response: {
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
  ending: MockEnding,
  delayMs = 0,
): AsyncGenerator<StreamEvent> {
  yield { type: "response.created", response: { status: "in_progress" } };
  yield { type: "response.in_progress", response: { status: "in_progress" } };
  for (const delta of deltas) {
    if (delayMs > 0) {
      await delay(delayMs);
    }
    yield mockDelta(delta);
  }

  switch (ending.kind) {
    case "completed":
      yield {
        type: "response.output_text.done",
        output_index: 0,
        content_index: 0,
      };
      yield mockCompleted(ending.finalText, ending.usage ?? null);
      break;
    case "incomplete":
      yield {
        type: "response.incomplete",
        response: {
          status: "incomplete",
          incomplete_details: { reason: ending.reason },
        },
      };
      break;
    case "failed":
      yield {
        type: "response.failed",
        response: {
          status: "failed",
          error: { code: "server_error", message: ending.message },
        },
      };
      break;
    case "throw":
      throw new Error(ending.message);
    case "none":
      break;
  }
}

async function* streamOf(
  events: readonly StreamEvent[],
): AsyncGenerator<StreamEvent> {
  yield* events;
}

function printValidationFailure(error: unknown): void {
  if (error instanceof assert.AssertionError) {
    console.error("  Reason:", error.message);
    console.error("  Expected:", error.expected);
    console.error("  Actual:", error.actual);
    return;
  }
  console.error("  Reason:", getSafeErrorMessage(error));
}

async function runCheck(
  name: string,
  check: () => void | Promise<void>,
): Promise<boolean> {
  try {
    await check();
    console.log(`${name}: passed`);
    return true;
  } catch (error) {
    console.log(`${name}: failed`);
    printValidationFailure(error);
    process.exitCode = 1;
    return false;
  }
}

function assertPartialResult(
  result: StreamingResult,
  status: StreamingStatus,
  partialText: string,
): void {
  assert.equal(result.status, status);
  assert.equal(result.completed, false);
  assert.equal(result.accumulatedText, partialText);
  assert.equal(result.finalText, null);
  assert.equal(canSaveAssistantMessage(result), false);
}

async function runMockScenario(
  title: string,
  deltas: readonly string[],
  ending: MockEnding,
  verify: (result: StreamingResult) => void,
  cancellation?: CancellationOptions,
): Promise<void> {
  console.log(`\n--- ${title} ---`);
  process.stdout.write("Live Response: ");
  const { result } = await consumeStream(
    () => mockStream(deltas, ending, mockDelayMs),
    { onText: writeText, ...(cancellation ? { cancellation } : {}) },
  );
  console.log();
  console.log("Status:", result.status);
  console.log("Completed:", result.completed);
  console.log("Accumulated Text:", result.accumulatedText);
  console.log("Text Delta Count:", result.textDeltaCount);
  console.log("Event Count:", result.eventCount);
  console.log("Exact Match:", formatMatch(result));
  printOutcomeDetails(result);
  console.log("Can Save Assistant Message:", canSaveAssistantMessage(result));
  console.log(
    "Mock First Text Latency / Total Latency:",
    `${formatMs(result.firstTextLatencyMs)} / ${formatMs(result.totalLatencyMs)}`,
  );
  await runCheck(`${title} Validation`, () => verify(result));
}

// Experiment D: async generator로 Streaming 상황을 재현한다.
async function experimentMockStreaming() {
  console.log("=== Experiment D: Mock Streaming ===");
  console.log(
    `Mock 지연 시간(${mockDelayMs} ms/Delta)은 시연용이며 실제 모델 성능 측정값이 아닙니다.`,
  );

  {
    const deltas = ["React", "는", " JavaScript", " 라이브러리", "입니다."];
    const expected = "React는 JavaScript 라이브러리입니다.";
    await runMockScenario(
      "D-1 Normal Streaming",
      deltas,
      { kind: "completed", finalText: expected },
      (result) => {
        assert.equal(result.accumulatedText, expected);
        assert.equal(result.textDeltaCount, 5);
        assert.equal(isExactMatch(result), true);
        assert.equal(result.status, "completed");
        assert.equal(canSaveAssistantMessage(result), true);
      },
    );
  }
  {
    const deltas = ["데이터베이스", " 트랜잭션은"];
    const message = "Mock network error";
    await runMockScenario(
      "D-2 Streaming Error",
      deltas,
      { kind: "throw", message },
      (result) => {
        assertPartialResult(result, "error", "데이터베이스 트랜잭션은");
        assert.equal(result.errorMessage, `Error: ${message}`);
      },
    );
  }
  await runMockScenario(
    "D-3 Incomplete Response",
    ["ACID는", " 네 가지"],
    { kind: "incomplete", reason: "max_output_tokens" },
    (result) => {
      assertPartialResult(result, "incomplete", "ACID는 네 가지");
      assert.equal(result.incompleteReason, "max_output_tokens");
    },
  );
  await runMockScenario(
    "D-4 Interrupted Stream",
    ["연결이", " 끊기기 전"],
    { kind: "none" },
    (result) => assertPartialResult(result, "interrupted", "연결이 끊기기 전"),
  );
  {
    // generator는 취소 후에도 Delta를 계속 보내며, 처리 로직이 이를 무시한다.
    const deltas = ["취소", " 전", " 이 텍스트는", " 처리되지 않음"];
    await runMockScenario(
      "D-5 User Cancellation",
      deltas,
      { kind: "completed", finalText: deltas.join("") },
      (result) => {
        assertPartialResult(result, "cancelled", "취소 전");
        assert.equal(result.textDeltaCount, 2);
      },
      { controller: new AbortController(), afterDeltaCount: 2 },
    );
  }

  console.log("\nAPI Calls: 0");
  console.log("API Cost: $0");
}

// ---------------------------------------------------------------------------
// Local Validation
// ---------------------------------------------------------------------------

function startedAccumulator(now?: () => number): StreamingResponseAccumulator {
  const accumulator = new StreamingResponseAccumulator(now);
  accumulator.start();
  return accumulator;
}

function completedResult(accumulated: string, finalText = accumulated) {
  const accumulator = startedAccumulator();
  accumulator.appendDelta(accumulated);
  accumulator.complete(finalText);
  return accumulator.getResult();
}

const terminalCases: {
  status: StreamingStatus;
  finish: (accumulator: StreamingResponseAccumulator) => void;
}[] = [
  { status: "completed", finish: (a) => a.complete("text") },
  {
    status: "incomplete",
    finish: (a) => a.markIncomplete("max_output_tokens"),
  },
  { status: "failed", finish: (a) => a.markFailed("failed") },
  { status: "error", finish: (a) => a.markError("error") },
  { status: "interrupted", finish: (a) => a.markInterrupted() },
  { status: "cancelled", finish: (a) => a.cancel() },
];

async function validateDeltaAccumulation(): Promise<void> {
  const accumulator = startedAccumulator();
  for (const delta of ["c", "a", "b"]) {
    accumulator.appendDelta(delta);
  }
  assert.equal(accumulator.getResult().accumulatedText, "cab");
  assert.equal(isExactMatch(accumulator.getResult()), null);

  const whitespace = startedAccumulator();
  for (const delta of [" 앞", "", " ", "\n", "\t뒤 "]) {
    whitespace.appendDelta(delta);
  }
  whitespace.complete(" 앞 \n\t뒤 ");
  const whitespaceResult = whitespace.getResult();
  assert.equal(whitespaceResult.accumulatedText, " 앞 \n\t뒤 ");
  assert.equal(whitespaceResult.textDeltaCount, 4);
  assert.equal(isExactMatch(whitespaceResult), true);

  const unicode = startedAccumulator();
  for (const delta of ["안녕", " Hello", " こんにちは", " 🚀"]) {
    unicode.appendDelta(delta);
  }
  assert.equal(unicode.getResult().accumulatedText, "안녕 Hello こんにちは 🚀");

  const mismatch = completedResult("text\n", "text");
  assert.equal(isExactMatch(mismatch), false);
  assert.equal(mismatch.accumulatedText, "text\n");

  const { result } = await consumeStream(() =>
    streamOf([
      { type: "response.reasoning_summary_text.delta", delta: "hidden" },
      mockDelta("Hello"),
      {
        type: "response.output_text.delta",
        delta: " world",
        output_index: 2,
        content_index: 0,
      },
      {
        type: "response.completed",
        response: {
          status: "completed",
          output: [
            {
              type: "message",
              content: [{ type: "output_text", text: "Hello" }],
            },
            { type: "reasoning" },
            {
              type: "message",
              content: [{ type: "output_text", text: " world" }],
            },
          ],
        },
      },
    ]),
  );
  assert.equal(result.accumulatedText, "Hello world");
  assert.equal(result.finalText, "Hello world");
  assert.equal(result.textDeltaCount, 2);

  assert.equal(
    extractFinalText([{ type: "message", content: [{ type: "refusal" }] }]).ok,
    false,
  );
  assert.equal(extractFinalText([{ type: "function_call" }]).ok, false);
}

async function validateStateTransition(): Promise<void> {
  const accumulator = new StreamingResponseAccumulator();
  assert.equal(accumulator.getResult().status, "idle");
  assert.throws(() => accumulator.appendDelta("too early"));
  accumulator.start();
  assert.equal(accumulator.getResult().status, "connecting");
  assert.throws(() => accumulator.start());
  accumulator.appendDelta("");
  assert.equal(accumulator.getResult().status, "connecting");
  accumulator.appendDelta("text");
  assert.equal(accumulator.getResult().status, "streaming");

  for (const first of terminalCases) {
    for (const initialDelta of ["", "text"]) {
      const target = startedAccumulator();
      target.appendDelta(initialDelta);
      first.finish(target);
      const finished = target.getResult();
      assert.equal(finished.status, first.status);
      assert.equal(finished.completed, first.status === "completed");

      target.appendDelta("late");
      target.recordEvent();
      target.start();
      for (const second of terminalCases) {
        second.finish(target);
      }
      assert.deepEqual(target.getResult(), finished);
    }
  }

  const doneOnly = await consumeStream(() =>
    streamOf([
      mockDelta("a"),
      { type: "response.output_text.done", output_index: 0, content_index: 0 },
    ]),
  );
  assertPartialResult(doneOnly.result, "interrupted", "a");

  const wrongStatus = await consumeStream(() =>
    streamOf([
      {
        type: "response.completed",
        response: { status: "in_progress", output: [] },
      },
    ]),
  );
  assert.equal(wrongStatus.result.status, "error");

  const failed = await consumeStream(() =>
    mockStream(["a"], { kind: "failed", message: "boom" }),
  );
  assertPartialResult(failed.result, "failed", "a");
  assert.equal(failed.result.errorMessage, "server_error: boom");

  const errorEvent = await consumeStream(() =>
    streamOf([mockDelta("a"), { type: "error", code: null, message: "bad" }]),
  );
  assertPartialResult(errorEvent.result, "error", "a");

  // 취소 요청이 없으면 AbortError 형태의 예외도 error다.
  const unexpected = await consumeStream(
    () => {
      throw new DOMException("transport aborted", "AbortError");
    },
    { cancellation: { controller: new AbortController(), afterDeltaCount: 5 } },
  );
  assert.equal(unexpected.result.status, "error");
  assert.equal(unexpected.cancellationRequested, false);

  const early = await consumeStream(
    () => mockStream(["a", "b"], { kind: "completed", finalText: "ab" }),
    { cancellation: { controller: new AbortController(), afterDeltaCount: 5 } },
  );
  assert.equal(early.result.status, "completed");
  assert.equal(early.cancellationRequested, false);

  const aborting = await consumeStream(
    () => mockStream(["a", "b"], { kind: "throw", message: "aborted" }),
    { cancellation: { controller: new AbortController(), afterDeltaCount: 2 } },
  );
  assertPartialResult(aborting.result, "cancelled", "ab");
  assert.equal(aborting.cancellationEnd, "exception");
}

function createFakeClock(initial: number) {
  let current = initial;
  return {
    now: () => current,
    set: (value: number) => {
      current = value;
    },
  };
}

function validateTiming(): void {
  const clock = createFakeClock(0);
  const accumulator = startedAccumulator(clock.now);
  clock.set(500);
  accumulator.appendDelta("");
  assert.equal(accumulator.getResult().firstTextLatencyMs, null);
  clock.set(1000);
  accumulator.appendDelta("a");
  clock.set(3000);
  accumulator.appendDelta("b");
  assert.equal(accumulator.getResult().firstTextLatencyMs, 1000);
  assert.equal(accumulator.getResult().totalLatencyMs, null);
  clock.set(5000);
  accumulator.complete("ab");
  const result = accumulator.getResult();
  assert.equal(result.firstTextLatencyMs, 1000);
  assert.equal(result.totalLatencyMs, 5000);
  assert.equal(result.generationDurationMs, 4000);

  const noText = startedAccumulator(clock.now);
  clock.set(6000);
  noText.cancel();
  assert.equal(noText.getResult().firstTextLatencyMs, null);
  assert.equal(noText.getResult().generationDurationMs, null);
  assert.equal(noText.getResult().totalLatencyMs, 1000);

  const zero = startedAccumulator(() => 0);
  zero.appendDelta("a");
  zero.complete("a");
  assert.equal(zero.getResult().firstTextLatencyMs, 0);
  assert.equal(zero.getResult().totalLatencyMs, 0);
  assert.equal(zero.getResult().generationDurationMs, 0);

  const backwards = createFakeClock(1000);
  const reversed = startedAccumulator(backwards.now);
  backwards.set(900);
  reversed.appendDelta("a");
  backwards.set(800);
  reversed.complete("a");
  assert.equal(reversed.getResult().firstTextLatencyMs, 0);
  assert.equal(reversed.getResult().totalLatencyMs, 0);
  assert.equal(reversed.getResult().generationDurationMs, 0);
}

async function validateEventCounting(): Promise<void> {
  const { result } = await consumeStream(() =>
    streamOf([
      { type: "response.created", response: { status: "in_progress" } },
      mockDelta("a"),
      mockDelta("b"),
      mockDelta(""),
      mockDelta("c"),
      mockDelta("d"),
      mockDelta("e"),
      mockCompleted("abcde"),
    ]),
  );
  assert.equal(result.eventCount, 8);
  assert.equal(result.textDeltaCount, 5);
  assert.deepEqual(result.eventTypeCounts, {
    "response.created": 1,
    "response.output_text.delta": 6,
    "response.completed": 1,
  });
}

function validateConversationMemory(): void {
  const memory = new ConversationMemory();
  assert.equal(
    saveTurnIfAllowed(memory, "question", completedResult("answer")),
    true,
  );
  assert.equal(memory.getMessageCount(), 2);
  assert.equal(memory.getTurnCount(), 1);
  const saved = memory.getMessages();
  assert.deepEqual(saved, [
    { role: "user", content: "question" },
    { role: "assistant", content: "answer" },
  ]);

  const blocked: StreamingResult[] = [
    completedResult(""),
    completedResult("   "),
    completedResult("partial", "different"),
    { ...completedResult("answer"), completed: false },
  ];
  for (const terminal of terminalCases) {
    if (terminal.status === "completed") {
      continue;
    }
    const accumulator = startedAccumulator();
    accumulator.appendDelta("text");
    terminal.finish(accumulator);
    blocked.push(accumulator.getResult());
  }
  for (const result of blocked) {
    assert.equal(canSaveAssistantMessage(result), false);
    assert.equal(saveTurnIfAllowed(memory, "question", result), false);
    assert.deepEqual(memory.getMessages(), saved);
  }
}

function assertClose(actual: number, expected: number): void {
  assert.equal(
    Math.abs(actual - expected) <= 1e-12 ? expected : actual,
    expected,
  );
}

async function validateUsageAndCost(): Promise<void> {
  const mockUsage = {
    input_tokens: 1000,
    input_tokens_details: { cached_tokens: 400 },
    output_tokens: 300,
    output_tokens_details: { reasoning_tokens: 100 },
    total_tokens: 1300,
  };
  assert.deepEqual(normalizeUsage(mockUsage), {
    inputTokens: 1000,
    cachedInputTokens: 400,
    uncachedInputTokens: 600,
    outputTokens: 300,
    reasoningTokens: 100,
    nonReasoningTokens: 200,
    totalTokens: 1300,
  });

  const apiSummaryBefore = apiCostTracker.getSummary();
  const model = "gpt-6-luna";
  const pricing = MODEL_PRICING[model];
  const tracker = createCostTracker();

  const nonStreaming = tracker.beginRequest(model)(mockUsage);
  const streamed = await consumeStream(() =>
    streamOf([
      mockDelta("a"),
      mockCompleted("a", mockUsage),
      mockCompleted("a", { input_tokens: 1, output_tokens: 1 }),
    ]),
  );
  assert.deepEqual(streamed.usage, mockUsage);
  const recordStreamed = tracker.beginRequest(model);
  const streaming = recordStreamed(streamed.usage);
  assert.deepEqual(streaming, nonStreaming);

  const totalAfterTwo = tracker.getSummary().totalCost;
  recordStreamed(streamed.usage);
  assert.equal(tracker.getSummary().totalCost, totalAfterTwo);
  assert.equal(tracker.getSummary().requestsWithUsage, 2);

  if (
    pricing?.input === 0.1 &&
    pricing.cachedInput === 0.01 &&
    pricing.output === 0.5
  ) {
    assert.equal(streaming.cost.status, "calculated");
    if (streaming.cost.status === "calculated") {
      assertClose(streaming.cost.cost.totalCost, 0.000214);
    }
    assertClose(totalAfterTwo, 0.000428);
  } else {
    console.log(
      "(gpt-6-luna 가격 설정이 변경되어 고정 비용 검증을 건너뜁니다.)",
    );
  }

  const unpriced = buildUsageReport("unregistered-model", mockUsage);
  assert.equal(unpriced.cost.status, "unavailable");
  assert.equal(unpriced.usage?.totalTokens, 1300);

  const missing = tracker.beginRequest(model)(undefined);
  assert.equal(missing.usage, null);
  assert.equal(missing.cost.status, "unavailable");

  const cancelled = await consumeStream(
    () =>
      mockStream(["a", "b"], {
        kind: "completed",
        finalText: "ab",
        usage: mockUsage,
      }),
    { cancellation: { controller: new AbortController(), afterDeltaCount: 1 } },
  );
  const cancelledReport = tracker.beginRequest(model)(cancelled.usage);
  assert.equal(cancelled.result.status, "cancelled");
  assert.equal(cancelledReport.usage, null);
  assert.equal(cancelledReport.cost.status, "unavailable");
  assert.equal("cost" in cancelledReport.cost, false);

  assert.equal(tracker.getSummary().attemptedRequests, 4);
  assert.equal(tracker.getSummary().requestsWithUsage, 2);
  assert.deepEqual(apiCostTracker.getSummary(), apiSummaryBefore);
}

async function validateInternalStateProtection(): Promise<void> {
  const first = startedAccumulator();
  const second = new StreamingResponseAccumulator();
  first.recordEvent("response.output_text.delta");
  first.appendDelta("original");
  const snapshot = first.getResult();

  const mutated = first.getResult();
  mutated.status = "completed";
  mutated.accumulatedText = "changed";
  mutated.eventCount = 99;
  mutated.eventTypeCounts["response.output_text.delta"] = 99;
  assert.deepEqual(first.getResult(), snapshot);

  assert.equal(second.getResult().status, "idle");
  assert.equal(second.getResult().accumulatedText, "");
  assert.equal(second.getResult().eventCount, 0);
  assert.deepEqual(second.getResult().eventTypeCounts, {});

  await consumeStream(() =>
    mockStream(["previous"], { kind: "completed", finalText: "previous" }),
  );
  const next = await consumeStream(() => streamOf([mockDelta("next")]));
  assert.equal(next.result.accumulatedText, "next");
  assert.equal(next.result.eventCount, 1);
  assert.equal(next.result.textDeltaCount, 1);
}

async function validateApiExecutionGuard(): Promise<void> {
  assert.equal(getExecutionMode([]), "none");
  assert.equal(getExecutionMode(["--local"]), "local");
  assert.equal(getExecutionMode(["--api"]), "api");
  assert.equal(getExecutionMode(["--api", "--local"]), "conflict");
  for (const args of [[], ["--local"], ["--api", "--local"]]) {
    assert.throws(() => assertApiExecutionAllowed(args), /API request blocked/);
  }
  assert.doesNotThrow(() => assertApiExecutionAllowed(["--api"]));

  // 실제 요청 함수는 현재 프로세스가 API 모드가 아닐 때만 호출해 본다.
  if (getExecutionMode(process.argv) !== "api") {
    const request = { instructions: "", input: "", maxOutputTokens: 1 };
    assert.throws(() => getClient(), /API request blocked/);
    await assert.rejects(requestNonStreaming(request), /API request blocked/);
    await assert.rejects(requestStreaming(request), /API request blocked/);
  }

  const savedKey = process.env.OPENAI_API_KEY;
  delete process.env.OPENAI_API_KEY;
  try {
    const { result } = await consumeStream(() =>
      mockStream(["local"], { kind: "completed", finalText: "local" }),
    );
    assert.equal(result.status, "completed");
  } finally {
    if (savedKey !== undefined) {
      process.env.OPENAI_API_KEY = savedKey;
    }
  }

  assert.equal(isDirectExecution(path.resolve("another-entry.ts")), false);
  assert.equal(isDirectExecution(""), false);
  assert.equal(isDirectExecution(fileURLToPath(import.meta.url)), true);

  assert.equal(client === undefined, true);
  assert.equal(apiCostTracker.getSummary().attemptedRequests, 0);
}

// Experiment E: API 호출 없이 상태, 시간, Memory, 비용, 가드를 검증한다.
async function experimentLocalValidation() {
  console.log("\n=== Experiment E: Local Validation ===");
  console.log("참고: Event 수와 Delta 수는 Token 수와 동일하지 않습니다.\n");
  const checks: [string, () => void | Promise<void>][] = [
    ["Delta Accumulation Validation", validateDeltaAccumulation],
    ["State Transition Validation", validateStateTransition],
    ["Timing Validation", validateTiming],
    ["Event Counting Validation", validateEventCounting],
    ["Conversation Memory Validation", validateConversationMemory],
    ["Usage & Cost Validation", validateUsageAndCost],
    ["Internal State Protection Validation", validateInternalStateProtection],
    ["API Execution Guard Validation", validateApiExecutionGuard],
  ];

  let allPassed = true;
  for (const [name, check] of checks) {
    if (!(await runCheck(name, check))) {
      allPassed = false;
    }
  }

  console.log(`\nOverall Validation: ${allPassed ? "passed" : "failed"}`);
  console.log("\nAPI Calls: 0");
  console.log("API Cost: $0");
}

async function main() {
  const executionMode = getExecutionMode(process.argv);
  if (executionMode === "conflict") {
    throw new Error(
      "Choose either --local or --api; they cannot be used together.",
    );
  }
  if (executionMode === "local") {
    await experimentMockStreaming();
    await experimentLocalValidation();
    return;
  }
  if (executionMode === "api") {
    // 한 번에 하나의 실습만 활성화한다.
    // await experimentNonStreaming();

    // await experimentStreaming();
    // await experimentDeltaAccumulation();
    await experimentStreamingCancellation();
    return;
  }
  console.log(
    "No execution mode selected. Use npm run day05:local for local experiments or npm run day05 for API experiments.",
  );
}

function isDirectExecution(entryPoint = process.argv[1]): boolean {
  if (!entryPoint) {
    return false;
  }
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

if (isDirectExecution()) {
  main().catch((error: unknown) => {
    console.error(getSafeErrorMessage(error));
    process.exitCode = 1;
  });
}
