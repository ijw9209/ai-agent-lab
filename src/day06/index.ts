import "dotenv/config";
import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  APIConnectionError,
  APIConnectionTimeoutError,
  APIUserAbortError,
  RateLimitError,
} from "openai";
import {
  calculateEstimatedCost,
  MODEL_PRICING,
  normalizeUsage,
  type ModelPricing,
  type UsageLike,
} from "../utils/token-cost.js";
import {
  classifyLLMError,
  createLLMClient,
  createOpenAITransport,
  sanitizeLLMDiagnostic,
  estimateRequestCost,
  type LLMRequestOptions,
  type LLMRequestResult,
  type LLMTransport,
  type LLMTransportResponse,
} from "../utils/llm-client.js";

const modelComparisonInstructions = `
너는 객관식 평가에 답하는 도우미다.
아래 문제를 풀고 추가 설명 없이 지정한 JSON 객체 하나만 반환한다.
각 문제에 답은 하나이며, id는 입력의 정수 ID, answer는 A/B/C/D 중 하나다.
모든 문제에 빠짐없이 답한다. 정답이나 채점 기준을 추측해 출력하지 않는다.

출력 형식:
{"answers":[{"id":1,"answer":"A"}]}
`.trim();

const evaluationQuestions = [
  {
    id: 1,
    category: "JavaScript",
    question:
      "일반적인 브라우저 환경에서 아래 코드의 출력 순서는? `console.log('A'); Promise.resolve().then(() => console.log('B')); setTimeout(() => console.log('C'), 0); console.log('D');`",
    choices: ["A, D, B, C", "A, B, C, D", "A, D, C, B", "D, A, B, C"],
  },
  {
    id: 2,
    category: "JavaScript",
    question:
      "다음 코드에서 `item.value`를 수정한 뒤 `item`을 다른 객체로 재할당하려 하면 어떤 결과인가? `const item = { value: 1 };`",
    choices: [
      "둘 다 성공한다.",
      "속성 수정은 성공하고 변수 재할당은 TypeError가 난다.",
      "속성 수정만 TypeError가 나고 재할당은 성공한다.",
      "둘 다 TypeError가 난다.",
    ],
  },
  {
    id: 3,
    category: "TypeScript",
    question:
      "`unknown` 타입의 값을 `string` 변수에 안전하게 넣기 위한 필수 단계는?",
    choices: [
      "타입 단언으로 변환한다.",
      "값의 런타임 타입을 검사해 좁힌다.",
      "`unknown`을 `any`에 대입한 뒤 반환한다.",
      "컴파일러가 자동으로 문자열로 변환한다.",
    ],
  },
  {
    id: 4,
    category: "TypeScript",
    question:
      "판별 유니온의 모든 가능한 `kind` 분기를 처리했는지 exhaustive check에 활용하는 타입은?",
    choices: ["void", "never", "unknown", "object"],
  },
  {
    id: 5,
    category: "Async",
    question:
      "`Promise.all([a, b])`에서 `a`가 reject되면 일반적으로 보장되는 동작은?",
    choices: [
      "반환 Promise가 reject되지만 b가 자동 취소된다고 보장하지 않는다.",
      "a와 b가 모두 완료된 후 반드시 resolve한다.",
      "b를 자동으로 취소한 뒤 reject한다.",
      "첫 번째 reject를 무시하고 마지막 결과를 반환한다.",
    ],
  },
  {
    id: 6,
    category: "Async",
    question:
      "서로 독립적인 두 비동기 작업을 동시에 시작하고 둘 다 끝난 뒤 결과를 사용하려면 적절한 방식은?",
    choices: [
      "각 작업을 순차적으로 await한다.",
      "`await Promise.all([first(), second()])`을 사용한다.",
      "두 작업 모두를 `setTimeout`에 넣는다.",
      "두 Promise 중 하나만 await한다.",
    ],
  },
  {
    id: 7,
    category: "Database",
    question: "트랜잭션의 Atomicity가 의미하는 바는?",
    choices: [
      "동시 트랜잭션이 서로 간섭하지 않는다.",
      "커밋된 데이터는 장애 후에도 보존된다.",
      "작업 전체가 적용되거나 전혀 적용되지 않는다.",
      "데이터가 항상 최신 상태로 읽힌다.",
    ],
  },
  {
    id: 8,
    category: "Database",
    question:
      "SQL 트랜잭션에서 COMMIT 전에 ROLLBACK을 실행하면 일반적으로 어떤 결과인가?",
    choices: [
      "현재 트랜잭션의 미커밋 변경을 취소한다.",
      "이미 커밋한 모든 과거 트랜잭션을 취소한다.",
      "변경을 커밋한 뒤 읽기 전용으로 바꾼다.",
      "데이터베이스 연결만 닫고 변경은 항상 유지한다.",
    ],
  },
  {
    id: 9,
    category: "Logic",
    question:
      "명제 `P → Q`가 참이고 Q가 거짓일 때 논리적으로 반드시 참인 것은?",
    choices: ["P", "¬P", "Q", "¬Q → P"],
  },
  {
    id: 10,
    category: "Logic",
    question:
      "모든 A는 B이고, 어떤 B도 C가 아니라고 하자. 다음 중 반드시 참인 결론은?",
    choices: [
      "어떤 A는 C다.",
      "모든 C는 A다.",
      "어떤 A도 C가 아니다.",
      "모든 B는 A다.",
    ],
  },
] as const;

const answerKey: Readonly<Record<number, string>> = {
  1: "A",
  2: "B",
  3: "B",
  4: "B",
  5: "A",
  6: "B",
  7: "C",
  8: "A",
  9: "B",
  10: "C",
};

const apiRequestDefaults = {
  maxOutputTokens: 2000,
  estimatedInputTokens: 3000,
  timeoutMs: 30_000,
  overallTimeoutMs: 60_000,
  maxRetries: 0,
  baseDelayMs: 100,
  maxDelayMs: 2_000,
  jitter: false,
} as const;

let apiLLMClient: ReturnType<typeof createLLMClient> | undefined;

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

function getApiLLMClient(): ReturnType<typeof createLLMClient> {
  assertApiExecutionAllowed();
  apiLLMClient ??= createLLMClient({
    transport: createOpenAITransport(assertApiExecutionAllowed),
    budgetUsd: Number(process.env.DAY06_BUDGET_USD ?? "5"),
  });
  return apiLLMClient;
}

function safeErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return sanitizeLLMDiagnostic(`${error.name}: ${error.message}`);
  }
  return "Unknown error";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

type ParsedAnswers = { id: number; answer: string }[];

type AnswerValidation =
  | {
      parse: "failed";
      parseError: string;
      schema: "skipped";
      content: "skipped";
    }
  | {
      parse: "passed";
      schema: "failed";
      schemaError: string;
      content: "skipped";
    }
  | {
      parse: "passed";
      schema: "passed";
      content: "passed" | "failed" | "skipped";
      correct: number | null;
      answers: ParsedAnswers;
      details: {
        id: number;
        expected: string;
        actual: string;
        correct: boolean;
      }[];
    };

function validateModelAnswers(
  output: string,
  canScore: boolean,
): AnswerValidation {
  let value: unknown;
  try {
    value = JSON.parse(output);
  } catch (error) {
    return {
      parse: "failed",
      parseError: error instanceof Error ? error.message : "Invalid JSON",
      schema: "skipped",
      content: "skipped",
    };
  }
  if (
    !isRecord(value) ||
    Object.keys(value).length !== 1 ||
    !Array.isArray(value.answers)
  ) {
    return {
      parse: "passed",
      schema: "failed",
      schemaError: "Expected exactly one top-level field: answers (array).",
      content: "skipped",
    };
  }
  const answers: ParsedAnswers = [];
  const seen = new Set<number>();
  for (const item of value.answers) {
    if (
      !isRecord(item) ||
      Object.keys(item).length !== 2 ||
      typeof item.id !== "number" ||
      !Number.isSafeInteger(item.id) ||
      typeof item.answer !== "string"
    ) {
      return {
        parse: "passed",
        schema: "failed",
        schemaError:
          "Each answer must contain an integer id and string answer only.",
        content: "skipped",
      };
    }
    if (
      item.id < 1 ||
      item.id > evaluationQuestions.length ||
      seen.has(item.id) ||
      !["A", "B", "C", "D"].includes(item.answer)
    ) {
      return {
        parse: "passed",
        schema: "failed",
        schemaError:
          "Answer IDs must be unique and valid; answer must be A/B/C/D.",
        content: "skipped",
      };
    }
    seen.add(item.id);
    answers.push({ id: item.id, answer: item.answer });
  }
  if (answers.length !== evaluationQuestions.length) {
    return {
      parse: "passed",
      schema: "failed",
      schemaError:
        "Every question ID from 1 through 10 must appear exactly once.",
      content: "skipped",
    };
  }
  if (!canScore) {
    return {
      parse: "passed",
      schema: "passed",
      content: "skipped",
      correct: null,
      answers,
      details: [],
    };
  }
  const details = answers
    .slice()
    .sort((left, right) => left.id - right.id)
    .map((answer) => ({
      id: answer.id,
      expected: answerKey[answer.id]!,
      actual: answer.answer,
      correct: answer.answer === answerKey[answer.id],
    }));
  const correct = details.filter((detail) => detail.correct).length;
  return {
    parse: "passed",
    schema: "passed",
    content: correct === evaluationQuestions.length ? "passed" : "failed",
    correct,
    answers,
    details,
  };
}

function formatCost(value: number | null): string {
  return value === null ? "unavailable" : `$${value.toFixed(12)}`;
}

function printModelResult(result: LLMRequestResult): void {
  console.log("\n[Model Response]");
  console.log(result.responseText ?? "unavailable");
  const validation =
    result.responseText === null
      ? null
      : validateModelAnswers(
          result.responseText,
          result.status === "completed",
        );
  const validatedCorrect =
    validation?.parse === "passed" && validation.schema === "passed"
      ? validation.correct
      : null;
  console.log("Requested Model:", result.requestModel);
  console.log("Response Model:", result.responseModel ?? "unavailable");
  console.log("Response Status:", result.responseStatus ?? result.status);
  console.log("Completed:", result.completed);
  console.log("Total Latency:", `${result.totalLatencyMs.toFixed(0)} ms`);
  console.log("Attempt Count:", result.attemptCount);
  console.log("Retry Count:", result.retryCount);
  console.log("Total Backoff:", `${result.totalBackoffMs.toFixed(0)} ms`);
  console.log("Error Category:", result.errorCategory ?? "none");
  if (result.errorDiagnostics) {
    console.log(
      "Error Name:",
      result.errorDiagnostics.errorName ?? "unavailable",
    );
    console.log(
      "Error Message:",
      result.errorDiagnostics.errorMessage ?? "unavailable",
    );
    if (
      result.errorDiagnostics.causeName ||
      result.errorDiagnostics.causeMessage
    ) {
      console.log(
        "Error Cause:",
        `${result.errorDiagnostics.causeName ?? "Error"}: ${result.errorDiagnostics.causeMessage ?? "unavailable"}`,
      );
    }
    console.log(
      "HTTP Status:",
      result.errorDiagnostics.httpStatus ?? "unavailable",
    );
    console.log(
      "Error Code:",
      result.errorDiagnostics.errorCode ?? "unavailable",
    );
    console.log("Failure Stage:", result.errorDiagnostics.errorStage);
    if (result.errorDiagnostics.sanitizedStackTrace) {
      console.log(
        "Sanitized Stack Trace:",
        result.errorDiagnostics.sanitizedStackTrace,
      );
    }
  }
  console.log("Incomplete Reason:", result.incompleteReason ?? "unavailable");
  console.log("JSON Parse Result:", validation?.parse ?? "skipped");
  console.log("Schema Validation Result:", validation?.schema ?? "skipped");
  console.log("Content Validation Result:", validation?.content ?? "skipped");
  if (validation?.parse === "failed")
    console.log("JSON Parse Error:", validation.parseError);
  if (validation?.schema === "failed")
    console.log("Schema Error:", validation.schemaError);
  if (validation?.schema === "passed") {
    console.log("Correct Answers:", validation.correct ?? "unavailable");
    console.log(
      "Accuracy:",
      validation.correct === null
        ? "unavailable"
        : `${validation.correct}/10 (${validation.correct * 10}%)`,
    );
    if (validation.content !== "skipped") {
      console.log("\n[Question Results]");
      for (const detail of validation.details) {
        console.log(
          `Q${detail.id}: expected ${detail.expected}, received ${detail.actual} — ${detail.correct ? "correct" : "incorrect"}`,
        );
      }
    }
  }
  const usage = result.usage;
  console.log("\n[Token Usage]");
  console.log("Input Tokens:", usage?.inputTokens ?? "unavailable");
  console.log(
    "Cached Input Tokens:",
    usage?.cachedInputTokens ?? "unavailable",
  );
  console.log("Output Tokens:", usage?.outputTokens ?? "unavailable");
  console.log("Reasoning Tokens:", usage?.reasoningTokens ?? "unavailable");
  console.log(
    "Non-Reasoning Output Tokens:",
    usage?.nonReasoningTokens ?? "unavailable",
  );
  console.log("Total Tokens:", usage?.totalTokens ?? "unavailable");
  console.log("\n[Estimated Cost]");
  console.log("Estimated Cost:", formatCost(result.estimatedCostUsd));
  console.log(
    "Cost Per Correct Answer:",
    validatedCorrect === null ||
      validatedCorrect === 0 ||
      result.estimatedCostUsd === null
      ? "unavailable"
      : formatCost(result.estimatedCostUsd / validatedCorrect),
  );
  console.log(
    "Known Session Estimated Cost:",
    formatCost(result.knownSessionEstimatedCostUsd),
  );
  console.log(
    "Unconfirmed Cost Estimate:",
    formatCost(result.unconfirmedCostEstimateUsd),
  );
  console.log("Unconfirmed Cost Requests:", result.unconfirmedCostRequestCount);
  console.log("Budget:", formatCost(result.budgetUsd));
  console.log("Budget Status:", result.budgetStatus);
  console.log("API Requests Attempted:", result.attemptCount);
  console.log(
    "Expected input tokens are a manual budget estimate, not tokenizer output.",
  );
  console.log(
    "Estimated prices are project training values, not the actual bill.",
  );
  console.log("\n[Attempt History]");
  for (const attempt of result.attemptHistory) {
    const error = attempt.errorDiagnostics;
    console.log(
      `#${attempt.attempt}: ${attempt.status}, ${attempt.latencyMs.toFixed(0)}ms, category=${attempt.errorCategory ?? "none"}, error=${error?.errorName ?? "none"}: ${error?.errorMessage ?? "unavailable"}, cause=${error?.causeName ?? "none"}: ${error?.causeMessage ?? "unavailable"}, http=${error?.httpStatus ?? "unavailable"}, code=${error?.errorCode ?? "unavailable"}, stage=${error?.errorStage ?? "none"}, backoff=${attempt.backoffMs}ms, usage=${attempt.usage ? "available" : "unavailable"}, cost=${formatCost(attempt.estimatedCostUsd)}`,
    );
    if (error?.sanitizedStackTrace) {
      console.log("Sanitized Stack Trace:", error.sanitizedStackTrace);
    }
  }
}

async function experimentModel(model: string, label: string): Promise<void> {
  assertApiExecutionAllowed();
  if (process.env.DAY06_MODEL_IDS_CONFIRMED !== "true") {
    throw new Error(
      `${label}: confirm the configured model ID from a trusted source, then set DAY06_MODEL_IDS_CONFIRMED=true. No model-list API call is made by this project.`,
    );
  }
  if (process.env.DAY06_PRICING_CONFIRMED !== "true") {
    throw new Error(
      `${label}: the checked-in model prices are training placeholders. Verify and update the model price entry, then set DAY06_PRICING_CONFIRMED=true.`,
    );
  }
  if (!MODEL_PRICING[model]) {
    throw new Error(
      `${label}: model "${model}" has no pricing entry. Verify its current prices and register them in src/utils/token-cost.ts before making a request.`,
    );
  }
  console.log(`\n=== Experiment ${label}: Model Comparison ===`);
  console.log(
    "Same evaluation set, instructions, output limit, non-streaming, store=false, and retry=0.",
  );
  console.log("A single run is not evidence of general model superiority.");
  const client = getApiLLMClient();
  const request: LLMRequestOptions = {
    model,
    instructions: modelComparisonInstructions,
    input: evaluationQuestions
      .map(
        ({ id, category, question, choices }) =>
          `${id}. [${category}] ${question}\n${choices.map((choice, index) => `${String.fromCharCode(65 + index)}. ${choice}`).join("\n")}`,
      )
      .join("\n\n"),
    ...apiRequestDefaults,
  };
  const result = await client.execute(request);
  printModelResult(result);
  if (result.status !== "completed") process.exitCode = 1;
}

// Experiment A-1: uses OPENAI_LOW_COST_MODEL, falling back to existing OPENAI_MODEL.
export async function experimentLowCostModel(): Promise<void> {
  const model =
    process.env.OPENAI_LOW_COST_MODEL?.trim() ||
    process.env.OPENAI_MODEL?.trim();
  if (!model) {
    throw new Error(
      "Set OPENAI_LOW_COST_MODEL or the existing OPENAI_MODEL first.",
    );
  }
  await experimentModel(model, "A-1");
}

// Experiment A-2: deliberately requires an explicit model and verified price entry.
export async function experimentHighPerformanceModel(): Promise<void> {
  const model = process.env.OPENAI_HIGH_PERFORMANCE_MODEL?.trim();
  if (!model) {
    throw new Error(
      "Set OPENAI_HIGH_PERFORMANCE_MODEL after confirming the model ID.",
    );
  }
  const lowModel =
    process.env.OPENAI_LOW_COST_MODEL?.trim() ||
    process.env.OPENAI_MODEL?.trim();
  if (lowModel === model) {
    throw new Error("The comparison models must be different.");
  }
  await experimentModel(model, "A-2");
}

function defaultRequest(
  overrides: Partial<LLMRequestOptions> = {},
): LLMRequestOptions {
  return {
    model: "gpt-6-luna",
    instructions: "Return a concise result.",
    input: "Test input",
    maxOutputTokens: 100,
    estimatedInputTokens: 100,
    timeoutMs: 500,
    overallTimeoutMs: 2_000,
    maxRetries: 0,
    baseDelayMs: 100,
    maxDelayMs: 1_000,
    jitter: false,
    ...overrides,
  };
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
): LLMTransportResponse {
  return {
    model: "gpt-6-luna",
    status: "completed",
    outputText,
    usage,
  };
}

function sequenceTransport(
  steps: ((signal: AbortSignal) => Promise<LLMTransportResponse>)[],
): LLMTransport & { calls: number; signals: AbortSignal[] } {
  const state = { calls: 0, signals: [] as AbortSignal[] };
  return {
    get calls() {
      return state.calls;
    },
    get signals() {
      return state.signals;
    },
    async execute(_request, signal) {
      const step = steps[state.calls];
      state.calls += 1;
      state.signals.push(signal);
      if (!step) throw new Error("Unexpected mock transport call");
      return step(signal);
    },
  };
}

function throwError(
  status: number,
  code: string,
  message = code,
): Promise<LLMTransportResponse> {
  return Promise.reject(Object.assign(new Error(message), { status, code }));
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

function createMockClient(
  transport: LLMTransport,
  options: {
    budgetUsd?: number;
    pricingTable?: Record<string, ModelPricing>;
    random?: () => number;
  } = {},
) {
  return createLLMClient({
    transport,
    budgetUsd: options.budgetUsd ?? 10,
    ...(options.pricingTable ? { pricingTable: options.pricingTable } : {}),
    ...(options.random ? { random: options.random } : {}),
  });
}

function displayResult(result: LLMRequestResult): void {
  console.log(
    `Status=${result.status}, completed=${result.completed}, attempts=${result.attemptCount}, retries=${result.retryCount}, backoff=${result.totalBackoffMs}ms, cost=${formatCost(result.estimatedCostUsd)}`,
  );
}

// Experiment B: bounded request time, external cancellation and total deadline.
export async function experimentTimeout(): Promise<void> {
  console.log("\n=== Experiment B: Timeout & Deadline ===");
  const normal = createMockClient(
    sequenceTransport([async (signal) => delayResponse(100, signal)]),
  );
  const normalResult = await normal.execute(
    defaultRequest({ timeoutMs: 500, overallTimeoutMs: 1_000 }),
  );
  displayResult(normalResult);
  assert.equal(normalResult.status, "completed");
  assert.equal(normalResult.attemptCount, 1);
  assert.equal(normalResult.errorCategory, null);

  const timedTransport = sequenceTransport([
    async (signal) => delayResponse(500, signal),
  ]);
  const timedResult = await createMockClient(timedTransport).execute(
    defaultRequest({ timeoutMs: 100, overallTimeoutMs: 1_000 }),
  );
  displayResult(timedResult);
  assert.equal(timedResult.status, "timeout");
  assert.equal(timedTransport.calls, 1);
  assert.equal(timedTransport.signals[0]?.aborted, true);

  const cancellation = new AbortController();
  const cancellationTransport = sequenceTransport([
    async (signal) => delayResponse(500, signal),
  ]);
  const cancellationTask = createMockClient(cancellationTransport).execute(
    defaultRequest({
      timeoutMs: 1_000,
      overallTimeoutMs: 2_000,
      signal: cancellation.signal,
    }),
  );
  setTimeout(() => cancellation.abort(), 30);
  const cancelled = await cancellationTask;
  displayResult(cancelled);
  assert.equal(cancelled.status, "cancelled");
  assert.equal(cancellationTransport.calls, 1);

  const deadlineTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => completedResponse(),
  ]);
  const deadlineResult = await createMockClient(deadlineTransport).execute(
    defaultRequest({
      timeoutMs: 500,
      overallTimeoutMs: 80,
      maxRetries: 2,
      baseDelayMs: 150,
      maxDelayMs: 300,
    }),
  );
  displayResult(deadlineResult);
  assert.equal(deadlineResult.status, "deadline-exceeded");
  assert.equal(deadlineTransport.calls, 1);
  assert.ok(deadlineResult.totalBackoffMs > 0);
}

// Experiment C: retryable errors, exponential backoff and full jitter.
export async function experimentRetry(): Promise<void> {
  console.log("\n=== Experiment C: Retry & Backoff ===");
  const recoveredTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => throwError(503, "server_error"),
    async () => completedResponse(),
  ]);
  const recovered = await createMockClient(recoveredTransport).execute(
    defaultRequest({
      maxRetries: 2,
      baseDelayMs: 100,
      maxDelayMs: 500,
    }),
  );
  displayResult(recovered);
  assert.equal(recovered.status, "completed");
  assert.equal(recovered.attemptCount, 3);
  assert.equal(recovered.retryCount, 2);
  assert.ok(Math.abs(recovered.totalBackoffMs - 300) < 50);
  assert.deepEqual(
    recovered.attemptHistory.map((attempt) => attempt.backoffMs),
    [100, 200, 0],
  );

  const exhaustedTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => throwError(503, "server_error"),
    async () => throwError(503, "server_error"),
  ]);
  const exhausted = await createMockClient(exhaustedTransport).execute(
    defaultRequest({ maxRetries: 2, baseDelayMs: 1, maxDelayMs: 2 }),
  );
  displayResult(exhausted);
  assert.equal(exhausted.status, "failed");
  assert.equal(exhausted.attemptCount, 3);
  assert.ok(Math.abs(exhausted.totalBackoffMs - 3) < 50);

  const authTransport = sequenceTransport([
    async () => throwError(401, "invalid_api_key"),
  ]);
  const auth = await createMockClient(authTransport).execute(
    defaultRequest({ maxRetries: 3 }),
  );
  displayResult(auth);
  assert.equal(auth.errorCategory, "authentication");
  assert.equal(auth.attemptCount, 1);

  const timeoutRetryTransport = sequenceTransport([
    async (signal) => delayResponse(100, signal),
    async () => completedResponse(),
  ]);
  const timeoutRetry = await createMockClient(timeoutRetryTransport).execute(
    defaultRequest({
      timeoutMs: 20,
      overallTimeoutMs: 1_000,
      maxRetries: 1,
      baseDelayMs: 0,
      maxDelayMs: 0,
    }),
  );
  assert.equal(timeoutRetry.status, "completed");
  assert.equal(timeoutRetry.attemptCount, 2);
  assert.equal(timeoutRetry.attemptHistory[0]?.status, "timeout");
  console.log("Retry after request timeout:", timeoutRetry.status);

  const jitterTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => completedResponse(),
  ]);
  const jitter = await createMockClient(jitterTransport, {
    random: () => 0.5,
  }).execute(
    defaultRequest({
      maxRetries: 1,
      baseDelayMs: 100,
      maxDelayMs: 100,
      jitter: true,
    }),
  );
  assert.ok(Math.abs(jitter.totalBackoffMs - 50) < 50);
  console.log(
    "Full Jitter delay:",
    jitter.totalBackoffMs,
    "ms (deterministic random=0.5)",
  );
}

// Experiment D: conservative HTTP/API error classification.
export async function experimentErrorHandling(): Promise<void> {
  console.log("\n=== Experiment D: API Error Handling ===");
  const cases: [unknown, string, boolean][] = [
    [{ status: 400 }, "invalid-request", false],
    [{ status: 401 }, "authentication", false],
    [{ status: 403 }, "permission-denied", false],
    [{ status: 429, code: "rate_limit_exceeded" }, "rate-limit", true],
    [{ status: 429, code: "insufficient_quota" }, "quota-exceeded", false],
    [{ status: 429 }, "unknown", false],
    [{ status: 500 }, "server-error", true],
    [
      new APIConnectionError({ message: "connection failed" }),
      "network-error",
      true,
    ],
    [
      new APIConnectionTimeoutError({ message: "request timed out" }),
      "timeout",
      true,
    ],
    [new APIUserAbortError({ message: "user cancelled" }), "cancelled", false],
    [new TypeError("programming error"), "unknown", false],
    [{ status: 418 }, "unknown", false],
  ];
  for (const [error, category, retryable] of cases) {
    const classified = classifyLLMError(error);
    assert.equal(classified.category, category);
    assert.equal(classified.retryable, retryable);
    console.log(`${category}: retryable=${retryable}`);
  }

  const sdkRateLimit = new RateLimitError(
    429,
    { code: "rate_limit_exceeded", message: "Too many requests" },
    "Too many requests",
    new Headers({ "retry-after": "0.02" }),
  );
  assert.deepEqual(classifyLLMError(sdkRateLimit), {
    category: "rate-limit",
    retryable: true,
    retryAfterMs: 20,
  });
  const retryAfterTransport = sequenceTransport([
    async () => {
      throw sdkRateLimit;
    },
    async () => completedResponse(),
  ]);
  const retryAfterResult = await createMockClient(retryAfterTransport).execute(
    defaultRequest({
      maxRetries: 1,
      baseDelayMs: 5,
      maxDelayMs: 50,
    }),
  );
  assert.equal(retryAfterResult.status, "completed");
  assert.equal(retryAfterResult.attemptCount, 2);
  assert.equal(retryAfterResult.attemptHistory[0]?.backoffMs, 20);
  console.log(
    "SDK RateLimitError Retry-After preserved:",
    retryAfterResult.attemptHistory[0]?.backoffMs,
    "ms",
  );

  const sdkConnectionTransport = sequenceTransport([
    async () => {
      throw new APIConnectionError({
        message: "connection failed",
        cause: new TypeError("fetch failed"),
      });
    },
    async () => completedResponse(),
  ]);
  const sdkConnectionResult = await createMockClient(
    sdkConnectionTransport,
  ).execute(defaultRequest({ maxRetries: 1, baseDelayMs: 0, maxDelayMs: 0 }));
  assert.equal(sdkConnectionResult.status, "completed");
  assert.equal(
    sdkConnectionResult.attemptHistory[0]?.errorCategory,
    "network-error",
  );
  assert.equal(
    sdkConnectionResult.attemptHistory[0]?.errorDiagnostics?.causeMessage,
    "fetch failed",
  );

  const sdkTimeoutTransport = sequenceTransport([
    async () => {
      throw new APIConnectionTimeoutError({ message: "request timed out" });
    },
    async () => completedResponse(),
  ]);
  const sdkTimeoutResult = await createMockClient(sdkTimeoutTransport).execute(
    defaultRequest({ maxRetries: 1, baseDelayMs: 0, maxDelayMs: 0 }),
  );
  assert.equal(sdkTimeoutResult.status, "completed");
  assert.equal(sdkTimeoutResult.attemptCount, 2);
  assert.equal(sdkTimeoutResult.attemptHistory[0]?.status, "timeout");

  const programmingErrorTransport = sequenceTransport([
    async () => {
      throw new TypeError("programming error");
    },
    async () => completedResponse(),
  ]);
  const programmingErrorResult = await createMockClient(
    programmingErrorTransport,
  ).execute(defaultRequest({ maxRetries: 2 }));
  assert.equal(programmingErrorResult.status, "failed");
  assert.equal(programmingErrorResult.errorCategory, "unknown");
  assert.equal(programmingErrorTransport.calls, 1);
  assert.equal(programmingErrorResult.errorDiagnostics?.errorName, "TypeError");
  assert.equal(
    programmingErrorResult.errorDiagnostics?.errorMessage,
    "programming error",
  );
  assert.equal(
    programmingErrorResult.errorDiagnostics?.errorStage,
    "transport",
  );
  assert.ok(programmingErrorResult.errorDiagnostics?.sanitizedStackTrace);
  const sanitized = sanitizeLLMDiagnostic(
    "Authorization: Bearer example-secret sk-example-secret token=example-value",
  );
  assert.equal(sanitized.includes("example-secret"), false);
  assert.equal(sanitized.includes("example-value"), false);

  const authTransport = sequenceTransport([
    async () => throwError(401, "invalid_api_key"),
  ]);
  const authResult = await createMockClient(authTransport).execute(
    defaultRequest({ maxRetries: 3 }),
  );
  assert.equal(authResult.attemptCount, 1);
  assert.equal(authResult.errorCategory, "authentication");
  assert.equal(authResult.errorDiagnostics?.httpStatus, 401);
  assert.equal(authResult.errorDiagnostics?.errorCode, "invalid_api_key");
  assert.equal(authResult.errorDiagnostics?.errorStage, "transport");
}

// Fixed synthetic USD/1M rates for Day 06 assertions; never sourced from MODEL_PRICING.
const testPricing: Record<string, ModelPricing> = {
  "gpt-6-luna": { input: 10, cachedInput: 5, output: 40 },
};

function budgetRequest(
  overrides: Partial<LLMRequestOptions> = {},
): LLMRequestOptions {
  return defaultRequest({
    estimatedInputTokens: 1_000,
    maxOutputTokens: 1_000,
    maxRetries: 2,
    ...overrides,
  });
}

// Experiment E: session-local conservative estimates, including retry reservations.
export async function experimentBudgetGuard(): Promise<void> {
  console.log("\n=== Experiment E: Budget Guard ===");
  const requestCost = estimateRequestCost(
    "gpt-6-luna",
    1_000,
    1_000,
    testPricing,
  );
  assert.equal(requestCost, 0.05);
  assert.ok(Math.abs(requestCost * 3 - 0.15) < 1e-12);

  const allowedTransport = sequenceTransport([
    async () => completedResponse("spend", mockUsage(30_000, 0, 0, 0)),
    async () => completedResponse(),
  ]);
  const allowedClient = createMockClient(allowedTransport, {
    budgetUsd: 0.5,
    pricingTable: testPricing,
  });
  await allowedClient.execute(budgetRequest({ maxRetries: 0 }));
  const allowed = await allowedClient.execute(budgetRequest());
  assert.equal(allowed.status, "completed");
  assert.ok(allowedClient.getBudgetSummary().knownSessionCostUsd <= 0.5);
  console.log("E-1 projected $0.45 / budget $0.50: allowed");

  const blockedTransport = sequenceTransport([
    async () => completedResponse("spent", mockUsage(40_000, 0, 0, 0)),
    async () => completedResponse(),
  ]);
  const blockedClient = createMockClient(blockedTransport, {
    budgetUsd: 0.5,
    pricingTable: testPricing,
  });
  await blockedClient.execute(budgetRequest({ maxRetries: 0 }));
  const beforeBlocked = blockedTransport.calls;
  const blocked = await blockedClient.execute(budgetRequest());
  assert.equal(blocked.status, "budget-blocked");
  assert.equal(blockedTransport.calls, beforeBlocked);
  console.log("E-2 projected $0.55 / budget $0.50: blocked before transport");

  const boundaryTransport = sequenceTransport([
    async () => completedResponse("spent", mockUsage(0, 8_750, 0, 0)),
    async () => completedResponse(),
  ]);
  const boundaryClient = createMockClient(boundaryTransport, {
    budgetUsd: 0.5,
    pricingTable: testPricing,
  });
  await boundaryClient.execute(budgetRequest({ maxRetries: 0 }));
  const boundary = await boundaryClient.execute(budgetRequest());
  assert.equal(boundary.status, "completed");
  console.log("E-3 projected $0.50 / budget $0.50: allowed");

  const missingUsageTransport = sequenceTransport([
    async () => completedResponse("no usage", null),
  ]);
  const missingUsageClient = createMockClient(missingUsageTransport, {
    budgetUsd: 1,
    pricingTable: testPricing,
  });
  const missingUsage = await missingUsageClient.execute(
    budgetRequest({ maxRetries: 0 }),
  );
  assert.equal(missingUsage.estimatedCostUsd, null);
  assert.equal(
    missingUsageClient.getBudgetSummary().unconfirmedCostEstimateUsd,
    0.05,
  );
  assert.equal(
    missingUsageClient.getBudgetSummary().unconfirmedCostRequestCount,
    1,
  );
  console.log("E-4 usage unavailable; conservatively retained $0.05 estimate.");

  const retryBudgetTransport = sequenceTransport([
    async () => ({
      ...completedResponse("temporary failure", mockUsage(0, 20_000, 0, 0)),
      status: "failed",
      error: { code: "server_error", message: "temporary" },
    }),
    async () => completedResponse(),
  ]);
  const retryBudgetClient = createMockClient(retryBudgetTransport, {
    budgetUsd: 0.15,
    pricingTable: testPricing,
  });
  const retryBudget = await retryBudgetClient.execute(
    budgetRequest({ baseDelayMs: 0, maxDelayMs: 0 }),
  );
  assert.equal(retryBudget.status, "budget-blocked");
  assert.equal(retryBudgetTransport.calls, 1);
  console.log(
    "E-5 actual first-attempt estimate exceeds reservation; next retry blocked.",
  );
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

async function validateRequestInputs(): Promise<void> {
  const invalidCases: Partial<LLMRequestOptions>[] = [
    { model: " " },
    { input: "" },
    { timeoutMs: 0 },
    { timeoutMs: Number.NaN },
    { overallTimeoutMs: Number.POSITIVE_INFINITY },
    { maxRetries: -1 },
    { maxRetries: 1.5 },
    { maxOutputTokens: 0 },
    { estimatedInputTokens: -1 },
    { estimatedInputTokens: Number.NaN },
    { baseDelayMs: -1 },
    { maxDelayMs: 10, baseDelayMs: 20 },
  ];
  for (const overrides of invalidCases) {
    const transport = sequenceTransport([async () => completedResponse()]);
    const result = await createMockClient(transport).execute(
      defaultRequest(overrides),
    );
    assert.equal(result.status, "failed");
    assert.equal(transport.calls, 0);
  }
  const badPriceTransport = sequenceTransport([
    async () => completedResponse(),
  ]);
  const badPrice = await createMockClient(badPriceTransport, {
    pricingTable: {
      "gpt-6-luna": { input: Number.NaN, cachedInput: 0, output: 1 },
    },
  }).execute(defaultRequest());
  assert.equal(badPrice.status, "failed");
  assert.equal(badPriceTransport.calls, 0);
}

async function validateCancellationAndDeadline(): Promise<void> {
  const alreadyAborted = new AbortController();
  alreadyAborted.abort();
  const alreadyAbortedTransport = sequenceTransport([
    async () => completedResponse(),
  ]);
  const result = await createMockClient(alreadyAbortedTransport).execute(
    defaultRequest({ signal: alreadyAborted.signal }),
  );
  assert.equal(result.status, "cancelled");
  assert.equal(alreadyAbortedTransport.calls, 0);

  const completedController = new AbortController();
  const completedTransport = sequenceTransport([
    async (signal) => delayResponse(0, signal),
  ]);
  const completed = await createMockClient(completedTransport).execute(
    defaultRequest({
      signal: completedController.signal,
      timeoutMs: 20,
      overallTimeoutMs: 25,
    }),
  );
  assert.equal(completed.status, "completed");
  completedController.abort();
  await new Promise((resolve) => setTimeout(resolve, 30));
  assert.equal(completedTransport.signals[0]?.aborted, false);

  const backoffAbort = new AbortController();
  const backoffTransport = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => completedResponse(),
  ]);
  const task = createMockClient(backoffTransport).execute(
    defaultRequest({
      signal: backoffAbort.signal,
      maxRetries: 1,
      baseDelayMs: 500,
      maxDelayMs: 500,
    }),
  );
  setTimeout(() => backoffAbort.abort(), 25);
  const backoffResult = await task;
  assert.equal(backoffResult.status, "cancelled");
  assert.equal(backoffTransport.calls, 1);

  const timeoutTransport = sequenceTransport([
    async (signal) => delayResponse(100, signal),
  ]);
  const timeoutResult = await createMockClient(timeoutTransport).execute(
    defaultRequest({ timeoutMs: 10 }),
  );
  assert.equal(timeoutResult.status, "timeout");
  assert.equal(timeoutTransport.signals[0]?.aborted, true);
}

async function validateRetryAndStatusHandling(): Promise<void> {
  const transient = sequenceTransport([
    async () => throwError(503, "server_error"),
    async () => completedResponse(),
  ]);
  const recovered = await createMockClient(transient).execute(
    defaultRequest({ maxRetries: 1, baseDelayMs: 0, maxDelayMs: 0 }),
  );
  assert.equal(recovered.status, "completed");
  assert.equal(recovered.attemptCount, 2);

  for (const [status, code, category] of [
    [401, "invalid_api_key", "authentication"],
    [429, "insufficient_quota", "quota-exceeded"],
    [418, "unknown", "unknown"],
  ] as const) {
    const transport = sequenceTransport([async () => throwError(status, code)]);
    const result = await createMockClient(transport).execute(
      defaultRequest({ maxRetries: 2 }),
    );
    assert.equal(result.errorCategory, category);
    assert.equal(result.attemptCount, 1);
  }

  const incompleteTransport = sequenceTransport([
    async () => ({
      ...completedResponse("partial"),
      status: "incomplete",
      incompleteReason: "max_output_tokens",
    }),
    async () => completedResponse(),
  ]);
  const incomplete = await createMockClient(incompleteTransport).execute(
    defaultRequest({ maxRetries: 2 }),
  );
  assert.equal(incomplete.status, "incomplete");
  assert.equal(incomplete.completed, false);
  assert.equal(incompleteTransport.calls, 1);

  const failedResponseTransport = sequenceTransport([
    async () => ({
      model: "gpt-6-luna",
      status: "failed" as const,
      outputText: "",
      error: null,
    }),
  ]);
  const failedResponse = await createMockClient(
    failedResponseTransport,
  ).execute(defaultRequest({ maxRetries: 2 }));
  assert.equal(failedResponse.status, "failed");
  assert.equal(failedResponse.errorDiagnostics?.errorStage, "model-response");
  assert.equal(
    failedResponse.errorDiagnostics?.errorMessage,
    "Model returned failed status without error details",
  );
}

function validateJsonEvaluation(): void {
  const valid = JSON.stringify({
    answers: Object.entries(answerKey).map(([id, answer]) => ({
      id: Number(id),
      answer,
    })),
  });
  const passed = validateModelAnswers(valid, true);
  assert.equal(passed.parse, "passed");
  assert.equal(passed.schema, "passed");
  if (passed.parse === "passed" && passed.schema === "passed") {
    assert.equal(passed.correct, 10);
    assert.equal(passed.content, "passed");
  }
  assert.equal(validateModelAnswers("not json", true).parse, "failed");
  const missing = validateModelAnswers(
    JSON.stringify({ answers: [{ id: 1, answer: "A" }] }),
    true,
  );
  assert.equal(missing.schema, "failed");
  const duplicate = validateModelAnswers(
    JSON.stringify({
      answers: [
        { id: 1, answer: "A" },
        { id: 1, answer: "A" },
      ],
    }),
    true,
  );
  assert.equal(duplicate.schema, "failed");
  const invalidOption = validateModelAnswers(
    JSON.stringify({
      answers: Object.entries(answerKey).map(([id, answer], index) => ({
        id: Number(id),
        answer: index === 0 ? "E" : answer,
      })),
    }),
    true,
  );
  assert.equal(invalidOption.schema, "failed");
  const incomplete = validateModelAnswers(valid, false);
  assert.equal(incomplete.schema, "passed");
  if (incomplete.parse === "passed" && incomplete.schema === "passed") {
    assert.equal(incomplete.correct, null);
    assert.equal(incomplete.content, "skipped");
  }
}

function validateUsageAndPricing(): void {
  const usage = mockUsage(100, 50, 20, 15);
  assert.deepEqual(normalizeUsage(usage), {
    inputTokens: 100,
    cachedInputTokens: 20,
    uncachedInputTokens: 80,
    outputTokens: 50,
    reasoningTokens: 15,
    nonReasoningTokens: 35,
    totalTokens: 150,
  });
  const cost = calculateEstimatedCost("gpt-6-luna", usage, testPricing);
  assert.equal(cost.status, "calculated");
  if (cost.status === "calculated") {
    assert.ok(Math.abs(cost.cost.inputCost - 0.0008) < 1e-18);
    assert.ok(Math.abs(cost.cost.cachedInputCost - 0.0001) < 1e-18);
    assert.ok(Math.abs(cost.cost.outputCost - 0.002) < 1e-18);
    assert.equal(cost.usage.outputTokens, 50);
    assert.equal(cost.usage.reasoningTokens, 15);
  }
  assert.equal(
    calculateEstimatedCost("unregistered", usage, testPricing).status,
    "unavailable",
  );
  assert.throws(() => estimateRequestCost("unregistered", 10, 10, testPricing));
  assert.throws(() =>
    estimateRequestCost("gpt-6-luna", Number.NaN, 10, testPricing),
  );
}

async function validateApiSafety(): Promise<void> {
  assert.equal(getExecutionMode([]), "none");
  assert.equal(getExecutionMode(["--local"]), "local");
  assert.equal(getExecutionMode(["--api"]), "api");
  for (const args of [
    ["--api", "--local"],
    ["--anything"],
    ["--local", "extra"],
  ]) {
    assert.throws(() => getExecutionMode(args));
    assert.throws(() => assertApiExecutionAllowed(args));
  }
  assert.throws(() => assertApiExecutionAllowed(["--local"]));
  assert.doesNotThrow(() => assertApiExecutionAllowed(["--api"]));
  let guardCalls = 0;
  const guardedTransport = createOpenAITransport(() => {
    guardCalls += 1;
    throw new Error("blocked before client construction");
  });
  await assert.rejects(
    guardedTransport.execute(defaultRequest(), new AbortController().signal),
    /blocked before client construction/,
  );
  assert.equal(guardCalls, 1);
  const guardedClientResult = await createMockClient(
    createOpenAITransport(() => {
      throw new Error("API guard blocked client initialization");
    }),
  ).execute(defaultRequest());
  assert.equal(
    guardedClientResult.errorDiagnostics?.errorStage,
    "api-execution-guard",
  );
  assert.equal(
    guardedClientResult.errorDiagnostics?.errorMessage,
    "API guard blocked client initialization",
  );
  assert.equal(isDirectExecution(path.resolve("another-entry.js")), false);
  assert.equal(isDirectExecution(""), false);
  assert.equal(isDirectExecution(fileURLToPath(import.meta.url)), true);
}

async function validateIntegratedBudgetFailure(): Promise<void> {
  const transport = sequenceTransport([
    async () => ({
      ...completedResponse("temporary failure", mockUsage(0, 20_000, 0, 0)),
      status: "failed",
      error: { code: "server_error", message: "temporary" },
    }),
    async () => completedResponse(),
  ]);
  const client = createMockClient(transport, {
    budgetUsd: 0.15,
    pricingTable: testPricing,
  });
  const result = await client.execute(
    budgetRequest({ baseDelayMs: 0, maxDelayMs: 0 }),
  );
  assert.equal(result.status, "budget-blocked");
  assert.equal(result.attemptCount, 1);
  assert.equal(transport.calls, 1);
}

// Experiment F: assertion-based local integration tests; all transports are mocks.
export async function experimentCommonClientValidation(): Promise<void> {
  console.log("\n=== Experiment F: Common Client Validation ===");
  await runCheck("F-1 Request and Pricing Validation", validateRequestInputs);
  await runCheck(
    "F-2 Timeout, Cancellation, and Deadline",
    validateCancellationAndDeadline,
  );
  await runCheck(
    "F-3 Retry, Error Policy, and Response Status",
    validateRetryAndStatusHandling,
  );
  await runCheck("F-4 Backoff and Jitter", async () => {
    const transport = sequenceTransport([
      async () => throwError(503, "server_error"),
      async () => throwError(503, "server_error"),
      async () => completedResponse(),
    ]);
    const result = await createMockClient(transport, {
      random: () => 0.25,
    }).execute(
      defaultRequest({
        maxRetries: 2,
        baseDelayMs: 200,
        maxDelayMs: 250,
        jitter: true,
      }),
    );
    assert.equal(result.status, "completed");
    assert.deepEqual(
      result.attemptHistory.map((attempt) => attempt.backoffMs),
      [50, 62.5, 0],
    );
    assert.ok(Math.abs(result.totalBackoffMs - 112.5) < 50);
  });
  await runCheck("F-5 Budget Guard and Retry Recheck", experimentBudgetGuard);
  await runCheck(
    "F-6 Completed, Incomplete, Failed, and No Automatic Incomplete Retry",
    validateRetryAndStatusHandling,
  );
  await runCheck(
    "F-6 JSON, Schema, and Content Validation",
    validateJsonEvaluation,
  );
  await runCheck("F-7 Usage Normalization and Cost", validateUsageAndPricing);
  await runCheck("F-8 API Execution Guard", validateApiSafety);
  await runCheck(
    "F-9 Integrated Failure Stops Before Retry",
    validateIntegratedBudgetFailure,
  );
  console.log("Mock API calls are excluded from actual API usage and cost.");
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
      "Choose npm run day06:local for mock validation or npm run day06 for API experiment A-1.",
    );
    return;
  }
  if (mode === "local") {
    // await experimentTimeout();
    // await experimentRetry();
    // await experimentErrorHandling();
    // await experimentBudgetGuard();
    await experimentCommonClientValidation();
    console.log("\nActual API Calls: 0");
    console.log("Actual API Cost: $0");
    return;
  }
  assertApiExecutionAllowed();
  // API experiments: A-1 is the only active request by default.
  // await experimentLowCostModel();
  // await experimentHighPerformanceModel();
}

if (isDirectExecution()) {
  main().catch((error: unknown) => {
    console.error(safeErrorMessage(error));
    process.exitCode = 1;
  });
}
