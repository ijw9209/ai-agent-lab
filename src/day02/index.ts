import "dotenv/config";
import OpenAI from "openai";
import {
  calculateEstimatedCost,
  createSessionCostAccumulator,
  normalizeUsage,
  type CostCalculationResult,
  type NormalizedTokenUsage,
  type UsageLike,
} from "../utils/token-cost.js";
import assert from "node:assert/strict";

const client = new OpenAI({
  maxRetries: 0,
  timeout: 30_000,
});

const sessionCosts = createSessionCostAccumulator();

function getModel(): string {
  const model = process.env.OPENAI_MODEL?.trim();

  if (!model) {
    throw new Error("OPENAI_MODEL is required");
  }

  return model;
}

function printCost(
  result: CostCalculationResult,
  options: { includeInSession: boolean; label: string } = {
    includeInSession: true,
    label: "Estimated Cost",
  },
): void {
  console.log(`\n=== ${options.label} ===`);

  if (result.status === "unavailable") {
    console.log("Status: 계산 불가");
    console.log("Reason:", result.reason);
    console.log("Session Total Cost: 계산 불가 상태에서는 누적하지 않음");
    return;
  }

  console.log("Input Cost:", result.cost.inputCost.toFixed(12));
  console.log("Cached Input Cost:", result.cost.cachedInputCost.toFixed(12));
  console.log("Output Cost:", result.cost.outputCost.toFixed(12));
  console.log("Total Cost:", result.cost.totalCost.toFixed(12));
  if (options.includeInSession) {
    console.log("Session Total Cost:", sessionCosts.add(result).toFixed(12));
  } else {
    console.log("Session Total Cost: Mock 비용은 누적하지 않음");
  }
}

function printTokenUsage(usage: NormalizedTokenUsage | null): void {
  console.log("\n=== Token Usage ===");

  if (!usage) {
    console.log("Token usage: 계산 불가");
    return;
  }

  console.log("Input Tokens:", usage.inputTokens);
  console.log("Cached Input Tokens:", usage.cachedInputTokens);
  console.log("Uncached Input Tokens:", usage.uncachedInputTokens);
  console.log("Output Tokens:", usage.outputTokens);
  console.log("Reasoning Tokens:", usage.reasoningTokens);
  console.log("Non-reasoning Tokens:", usage.nonReasoningTokens);
  console.log("Total Tokens:", usage.totalTokens);
}

async function requestAndPrint(
  experimentName: string,
  input: string,
  instructions: string,
): Promise<void> {
  const model = getModel();

  // instructions와 max_output_tokens를 직접 바꾸며 결과를 비교할 수 있다.
  const maxOutputTokens = 300;

  console.log(`\n=== ${experimentName} ===`);
  console.log("\n=== Input ===");
  console.log("Text:", input);
  // length는 UTF-16 code unit 기준이라 실제 유니코드 문자 수와 다를 수 있다.
  console.log("String Length:", input.length);

  const startTime = performance.now();
  const response = await client.responses.create({
    model,
    instructions,
    input,
    max_output_tokens: maxOutputTokens,
    store: false,
  });
  const elapsed = performance.now() - startTime;

  if (response.status === "incomplete") {
    console.warn("AI 응답이 완성되지 않았습니다.");
    console.warn("Reason:", response.incomplete_details?.reason);
  }

  console.log("\n=== AI Response ===");
  console.log(response.output_text);

  console.log("\n=== Metadata ===");
  console.log("Model:", response.model);
  console.log("Status:", response.status);
  console.log("Response Time:", elapsed.toFixed(0), "ms");

  // input_tokens에는 사용자 입력 외에 instructions 등 요청 문맥이 포함될 수 있다.
  // 토큰 출력은 모델 가격 등록 여부와 독립적이다.
  const normalizedUsage = response.usage
    ? normalizeUsage(response.usage)
    : null;
  printTokenUsage(normalizedUsage);

  // 비용 계산만 모델 가격 등록 여부의 영향을 받는다.
  const costResult = calculateEstimatedCost(response.model, response.usage);
  printCost(costResult);
}

// Experiment A-1: 영어 문장의 토큰 사용량을 확인한다.
// 동일한 모델, instructions, max_output_tokens 조건에서 입력만 변경한다.
async function experimentEnglish(): Promise<void> {
  const instructions = "입력 내용을 확인하고 OK라고만 답변해주세요.";
  const input = "React is a JavaScript library for building user interfaces.";

  await requestAndPrint("Experiment A-1: English", input, instructions);
}

// Experiment A-2: 한국어 문장의 토큰 사용량을 영어와 비교한다.
async function experimentKorean(): Promise<void> {
  const instructions = "입력 내용을 확인하고 OK라고만 답변해주세요.";
  const input =
    "React는 사용자 인터페이스를 구축하기 위한 JavaScript 라이브러리입니다.";

  await requestAndPrint("Experiment A-2: Korean", input, instructions);
}

// Experiment A-3: TypeScript 코드를 참고 비교 대상으로 측정한다.
async function experimentCode(): Promise<void> {
  const instructions = "입력 내용을 확인하고 OK라고만 답변해주세요.";
  const input = `const users = [
  { id: 1, name: "Alice" },
  { id: 2, name: "Bob" },
];

const names = users.map((user) => user.name);`;

  await requestAndPrint("Experiment A-3: TypeScript Code", input, instructions);
}

const contextInstructions = "질문에 한 문장으로만 답변해주세요.";
const reactDescription =
  "React는 컴포넌트 기반으로 사용자 인터페이스를 구성하고 상태 변화에 따라 화면을 갱신합니다.";
const contextQuestion = "질문: React의 주요 특징을 한 문장으로 설명해주세요.";

function createContextInput(repeatCount: number): string {
  return `${reactDescription}\n`.repeat(repeatCount) + `\n${contextQuestion}`;
}

// Experiment B-1: B-2와 같은 문맥을 1회 제공한다.
async function experimentShortContext(): Promise<void> {
  const repeatCount = 1;
  const input = createContextInput(repeatCount);

  await requestAndPrint(
    "Experiment B-1: Short Context",
    input,
    contextInstructions,
  );
}

// Experiment B-2: B-1과 같은 문맥을 20회 제공한다.
// 한 번의 결과만으로 문맥 길이와 응답 시간의 관계를 일반화하지 않는다.
async function experimentLongContext(): Promise<void> {
  const repeatCount = 20;
  const input = createContextInput(repeatCount);

  await requestAndPrint(
    "Experiment B-2: Long Context",
    input,
    contextInstructions,
  );
}

export function experimentCostCalculation(): void {
  console.log("\n=== Experiment C: Cost Calculation ===");

  const mockUsage: UsageLike = {
    input_tokens: 1000,
    input_tokens_details: {
      cached_tokens: 400,
    },
    output_tokens: 300,
    output_tokens_details: {
      reasoning_tokens: 100,
    },
    total_tokens: 1300,
  };

  const result = calculateEstimatedCost("gpt-6-luna", mockUsage);
  console.log(
    "Mock 데이터 기반 검증입니다. 실제 API 세션 비용에는 포함하지 않습니다.",
  );

  if (result.status !== "calculated") {
    throw new Error("mock usage cost calculation should succeed");
  }

  printTokenUsage(result.usage);
  printCost(result, {
    includeInSession: false,
    label: "Mock Estimated Cost",
  });

  const assertClose = (actual: number, expected: number, message: string) => {
    assert.ok(Math.abs(actual - expected) <= 1e-12, message);
  };

  assertClose(result.cost.inputCost, 0.00006, "uncached input cost mismatch");
  assertClose(
    result.cost.cachedInputCost,
    0.000004,
    "cached input cost mismatch",
  );
  assertClose(result.cost.outputCost, 0.00015, "output cost mismatch");
  assertClose(result.cost.totalCost, 0.000214, "total cost mismatch");

  // 전체 Output Token이 같으면 Reasoning Token을 바꿔도 비용은 변하지 않는다.
  const changedReasoningResult = calculateEstimatedCost("gpt-6-luna", {
    ...mockUsage,
    output_tokens_details: {
      reasoning_tokens: 200,
    },
  });
  assert.equal(changedReasoningResult.status, "calculated");
  if (changedReasoningResult.status === "calculated") {
    assertClose(
      changedReasoningResult.cost.totalCost,
      result.cost.totalCost,
      "reasoning tokens must not change output cost",
    );
  }

  // 잘못된 값, usage 누락, 미등록 모델은 계산 불가 또는 검증 오류로 처리한다.
  assert.equal(
    calculateEstimatedCost("gpt-6-luna", undefined).status,
    "unavailable",
  );
  assert.equal(
    calculateEstimatedCost("unregistered-model", mockUsage).status,
    "unavailable",
  );
  assert.throws(
    () =>
      calculateEstimatedCost("gpt-6-luna", { ...mockUsage, input_tokens: -1 }),
    RangeError,
  );
  assert.throws(
    () =>
      calculateEstimatedCost("gpt-6-luna", {
        ...mockUsage,
        input_tokens: 100,
        input_tokens_details: { cached_tokens: 101 },
      }),
    RangeError,
  );
  assert.throws(
    () =>
      calculateEstimatedCost("gpt-6-luna", {
        ...mockUsage,
        output_tokens: 100,
        output_tokens_details: { reasoning_tokens: 101 },
      }),
    RangeError,
  );
  assert.throws(
    () =>
      calculateEstimatedCost("gpt-6-luna", {
        ...mockUsage,
        total_tokens: 1299,
      }),
    RangeError,
  );

  console.log("Validation: passed");
  console.log(
    "실제 청구액이 아닌 학습용 예상 비용이며, 프로세스 종료 시 누적 비용은 초기화됩니다.",
  );
}

async function main(): Promise<void> {
  // 기본값은 Experiment A-1만 실행한다.
  // await experimentEnglish();

  // 아래 주석을 직접 해제해 원하는 실험만 실행한다.
  // await experimentKorean();
  // await experimentCode();
  // await experimentShortContext();
  // await experimentLongContext();
  experimentCostCalculation();
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
