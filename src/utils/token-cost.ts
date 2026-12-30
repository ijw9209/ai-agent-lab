export interface ModelPricing {
  input: number;
  cachedInput: number;
  output: number;
}

export const MODEL_PRICING: Record<string, ModelPricing> = {
  // 학습용 기준값이며 최신 공식 가격을 검증한 값이 아니다.
  "gpt-6-luna": {
    input: 0.1,
    cachedInput: 0.01,
    output: 0.5,
  },
  "gpt-6.2-sol": {
    input: 2.0,
    cachedInput: 0.1,
    output: 10.0,
  },
};

export interface UsageLike {
  input_tokens: number;
  input_tokens_details?: {
    cached_tokens?: number;
  } | null;
  output_tokens: number;
  output_tokens_details?: {
    reasoning_tokens?: number;
  } | null;
  total_tokens?: number;
}

export interface NormalizedTokenUsage {
  inputTokens: number;
  cachedInputTokens: number;
  uncachedInputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  nonReasoningTokens: number;
  totalTokens: number;
}

export interface EstimatedCost {
  inputCost: number;
  cachedInputCost: number;
  outputCost: number;
  totalCost: number;
}

export type CostCalculationResult =
  | {
      status: "calculated";
      model: string;
      usage: NormalizedTokenUsage;
      pricing: ModelPricing;
      cost: EstimatedCost;
    }
  | {
      status: "unavailable";
      model: string;
      reason: string;
    };

function assertValidTokenValue(name: string, value: number): void {
  if (!Number.isFinite(value) || value < 0 || !Number.isInteger(value)) {
    throw new RangeError(`${name} must be a non-negative integer`);
  }
}

function assertValidPricing(model: string, pricing: ModelPricing): void {
  for (const [name, value] of Object.entries(pricing)) {
    if (!Number.isFinite(value) || value < 0) {
      throw new RangeError(
        `${model} ${name} price must be finite and non-negative`,
      );
    }
  }
}

export function normalizeUsage(usage: UsageLike): NormalizedTokenUsage {
  assertValidTokenValue("input_tokens", usage.input_tokens);
  assertValidTokenValue("output_tokens", usage.output_tokens);

  const cachedInputTokens = usage.input_tokens_details?.cached_tokens ?? 0;
  const reasoningTokens = usage.output_tokens_details?.reasoning_tokens ?? 0;

  assertValidTokenValue("cached_tokens", cachedInputTokens);
  assertValidTokenValue("reasoning_tokens", reasoningTokens);

  if (cachedInputTokens > usage.input_tokens) {
    throw new RangeError("cached_tokens cannot exceed input_tokens");
  }

  if (reasoningTokens > usage.output_tokens) {
    throw new RangeError("reasoning_tokens cannot exceed output_tokens");
  }

  const totalTokens =
    usage.total_tokens ?? usage.input_tokens + usage.output_tokens;

  assertValidTokenValue("total_tokens", totalTokens);

  if (totalTokens !== usage.input_tokens + usage.output_tokens) {
    throw new RangeError(
      "total_tokens must equal input_tokens + output_tokens",
    );
  }

  return {
    inputTokens: usage.input_tokens,
    cachedInputTokens,
    uncachedInputTokens: usage.input_tokens - cachedInputTokens,
    outputTokens: usage.output_tokens,
    reasoningTokens,
    nonReasoningTokens: usage.output_tokens - reasoningTokens,
    totalTokens,
  };
}

export function calculateEstimatedCost(
  model: string,
  usage: UsageLike | null | undefined,
  pricingTable: Record<string, ModelPricing> = MODEL_PRICING,
): CostCalculationResult {
  if (!usage) {
    return {
      status: "unavailable",
      model,
      reason: "usage 데이터가 없습니다.",
    };
  }

  const pricing = pricingTable[model];

  if (!pricing) {
    return {
      status: "unavailable",
      model,
      reason: "등록된 모델 가격이 없습니다.",
    };
  }

  assertValidPricing(model, pricing);
  const normalizedUsage = normalizeUsage(usage);

  const inputCost =
    (normalizedUsage.uncachedInputTokens * pricing.input) / 1_000_000;
  const cachedInputCost =
    (normalizedUsage.cachedInputTokens * pricing.cachedInput) / 1_000_000;
  const outputCost =
    (normalizedUsage.outputTokens * pricing.output) / 1_000_000;

  return {
    status: "calculated",
    model,
    usage: normalizedUsage,
    pricing,
    cost: {
      inputCost,
      cachedInputCost,
      outputCost,
      totalCost: inputCost + cachedInputCost + outputCost,
    },
  };
}

export function createSessionCostAccumulator() {
  let totalCost = 0;

  return {
    add(result: CostCalculationResult): number {
      if (result.status === "calculated") {
        totalCost += result.cost.totalCost;
      }

      return totalCost;
    },
    getTotal(): number {
      return totalCost;
    },
  };
}
