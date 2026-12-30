import {
  APIConnectionError,
  APIConnectionTimeoutError,
  APIUserAbortError,
  OpenAI,
} from "openai";
import type { Response } from "openai/resources/responses/responses.js";
import {
  calculateEstimatedCost,
  MODEL_PRICING,
  normalizeUsage,
  type ModelPricing,
  type NormalizedTokenUsage,
  type UsageLike,
} from "./token-cost.js";

export interface LLMRequestOptions {
  model: string;
  instructions: string;
  input: string;
  maxOutputTokens: number;
  estimatedInputTokens: number;
  timeoutMs: number;
  overallTimeoutMs: number;
  maxRetries: number;
  baseDelayMs: number;
  maxDelayMs: number;
  jitter: boolean;
  signal?: AbortSignal;
}

export interface LLMTransportResponse {
  model: string;
  status: "completed" | "incomplete" | "failed";
  outputText: string;
  usage?: UsageLike | null;
  incompleteReason?: string | null;
  error?: { code?: string | null; message?: string | null } | null;
}

export interface LLMTransport {
  execute(
    request: LLMRequestOptions,
    signal: AbortSignal,
  ): Promise<LLMTransportResponse>;
}

export type LLMErrorCategory =
  | "invalid-request"
  | "authentication"
  | "permission-denied"
  | "rate-limit"
  | "quota-exceeded"
  | "server-error"
  | "network-error"
  | "timeout"
  | "deadline-exceeded"
  | "cancelled"
  | "unknown";

export type LLMRequestStatus =
  | "completed"
  | "incomplete"
  | "failed"
  | "timeout"
  | "deadline-exceeded"
  | "cancelled"
  | "budget-blocked";

export type LLMFailureStage =
  | "request-validation"
  | "budget-guard"
  | "api-execution-guard"
  | "client-initialization"
  | "transport-request"
  | "transport"
  | "model-response"
  | "backoff";

export interface LLMErrorDiagnostics {
  errorName: string | null;
  errorMessage: string | null;
  causeName: string | null;
  causeMessage: string | null;
  httpStatus: number | null;
  errorCode: string | null;
  errorStage: LLMFailureStage;
  sanitizedStackTrace: string | null;
}

export interface LLMAttemptRecord {
  attempt: number;
  status:
    | "completed"
    | "incomplete"
    | "failed"
    | "timeout"
    | "deadline-exceeded"
    | "cancelled";
  latencyMs: number;
  errorCategory: LLMErrorCategory | null;
  backoffMs: number;
  usage: NormalizedTokenUsage | null;
  estimatedCostUsd: number | null;
  errorDiagnostics: LLMErrorDiagnostics | null;
}

interface LLMResultBase {
  requestModel: string;
  responseModel: string | null;
  responseStatus: LLMTransportResponse["status"] | null;
  responseText: string | null;
  totalLatencyMs: number;
  attemptCount: number;
  retryCount: number;
  totalBackoffMs: number;
  usage: NormalizedTokenUsage | null;
  estimatedCostUsd: number | null;
  knownSessionEstimatedCostUsd: number;
  unconfirmedCostEstimateUsd: number;
  unconfirmedCostRequestCount: number;
  budgetUsd: number;
  budgetStatus: "allowed" | "blocked";
  errorCategory: LLMErrorCategory | null;
  errorDiagnostics: LLMErrorDiagnostics | null;
  incompleteReason: string | null;
  attemptHistory: LLMAttemptRecord[];
}

export type LLMRequestResult =
  | (LLMResultBase & {
      status: "completed";
      completed: true;
      responseStatus: "completed";
      responseText: string;
    })
  | (LLMResultBase & {
      status: "incomplete";
      completed: false;
      responseStatus: "incomplete";
      responseText: string;
    })
  | (LLMResultBase & {
      status: "failed" | "timeout" | "deadline-exceeded" | "cancelled" | "budget-blocked";
      completed: false;
      responseStatus: "failed" | null;
      responseText: string | null;
    });

export interface LLMClientOptions {
  transport: LLMTransport;
  budgetUsd: number;
  pricingTable?: Record<string, ModelPricing>;
  random?: () => number;
}

export function estimateRequestCost(
  model: string,
  estimatedInputTokens: number,
  maxOutputTokens: number,
  pricingTable: Record<string, ModelPricing> = MODEL_PRICING,
): number {
  if (!Number.isSafeInteger(estimatedInputTokens) || estimatedInputTokens < 0) {
    throw new RangeError("estimatedInputTokens must be a non-negative safe integer");
  }
  if (!Number.isSafeInteger(maxOutputTokens) || maxOutputTokens <= 0) {
    throw new RangeError("maxOutputTokens must be a positive safe integer");
  }
  const pricing = pricingTable[model];
  if (!pricing) {
    throw new Error(`No verified pricing entry is configured for model "${model}"`);
  }
  for (const [name, price] of Object.entries(pricing)) {
    if (!Number.isFinite(price) || price < 0) {
      throw new RangeError(`${model} ${name} price must be finite and non-negative`);
    }
  }
  const estimated =
    (estimatedInputTokens * pricing.input +
      maxOutputTokens * pricing.output) /
    1_000_000;
  if (!Number.isFinite(estimated)) {
    throw new RangeError("Estimated request cost is not finite");
  }
  return estimated;
}

function assertValidRequest(request: LLMRequestOptions): void {
  if (typeof request.model !== "string" || request.model.trim().length === 0) {
    throw new TypeError("model must be a non-empty string");
  }
  if (
    typeof request.instructions !== "string" ||
    request.instructions.trim().length === 0 ||
    typeof request.input !== "string" ||
    request.input.trim().length === 0
  ) {
    throw new TypeError("instructions and input must be non-empty strings");
  }
  if (!Number.isSafeInteger(request.maxOutputTokens) || request.maxOutputTokens <= 0) {
    throw new RangeError("maxOutputTokens must be a positive safe integer");
  }
  if (!Number.isSafeInteger(request.estimatedInputTokens) || request.estimatedInputTokens < 0) {
    throw new RangeError("estimatedInputTokens must be a non-negative safe integer");
  }
  for (const [name, value] of [
    ["timeoutMs", request.timeoutMs],
    ["overallTimeoutMs", request.overallTimeoutMs],
  ] as const) {
    if (!Number.isFinite(value) || value <= 0) {
      throw new RangeError(`${name} must be a finite positive number`);
    }
  }
  if (!Number.isSafeInteger(request.maxRetries) || request.maxRetries < 0) {
    throw new RangeError("maxRetries must be a non-negative integer");
  }
  for (const [name, value] of [
    ["baseDelayMs", request.baseDelayMs],
    ["maxDelayMs", request.maxDelayMs],
  ] as const) {
    if (!Number.isFinite(value) || value < 0) {
      throw new RangeError(`${name} must be a finite non-negative number`);
    }
  }
  if (request.maxDelayMs < request.baseDelayMs) {
    throw new RangeError("maxDelayMs must be greater than or equal to baseDelayMs");
  }
  if (typeof request.jitter !== "boolean") {
    throw new TypeError("jitter must be a boolean");
  }
  if (request.signal?.aborted) {
    throw new Error("Request cancelled before execution");
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function readErrorField(error: unknown, key: string): unknown {
  if (!isRecord(error)) return undefined;
  const nested = isRecord(error.error) ? error.error : undefined;
  return error[key] ?? nested?.[key];
}

function readStatus(error: unknown): number | null {
  const status = readErrorField(error, "status");
  return typeof status === "number" ? status : null;
}

function readCode(error: unknown): string {
  const code = readErrorField(error, "code");
  return typeof code === "string" ? code.toLowerCase() : "";
}

export function sanitizeLLMDiagnostic(value: string): string {
  const apiKey = process.env.OPENAI_API_KEY?.trim();
  let safe = apiKey ? value.split(apiKey).join("[REDACTED]") : value;
  safe = safe
    .replace(/\bsk-[A-Za-z0-9_*.-]+\b/g, "[REDACTED]")
    .replace(/\bBearer\s+\S+/gi, "Bearer [REDACTED]")
    .replace(/(https?:\/\/)[^/\s@]+@/gi, "$1[REDACTED]@")
    .replace(
      /((?:authorization|api[_-]?key|access[_-]?token|token)\s*[:=]\s*)[^\s,;]+/gi,
      "$1[REDACTED]",
    )
    .replace(/([?&](?:api_key|access_token|token)=)[^&\s]+/gi, "$1[REDACTED]");
  return safe.slice(0, 4_000);
}

export function createLLMErrorDiagnostics(
  error: unknown,
  errorStage: LLMFailureStage,
): LLMErrorDiagnostics {
  const name =
    error instanceof Error
      ? error.name
      : typeof readErrorField(error, "name") === "string"
        ? String(readErrorField(error, "name"))
        : null;
  const message =
    error instanceof Error
      ? error.message
      : typeof readErrorField(error, "message") === "string"
        ? String(readErrorField(error, "message"))
        : null;
  const stack = error instanceof Error ? error.stack ?? null : null;
  const cause = isRecord(error) ? error.cause : undefined;
  return {
    errorName: name === null ? null : sanitizeLLMDiagnostic(name),
    errorMessage: message === null ? null : sanitizeLLMDiagnostic(message),
    causeName:
      cause instanceof Error ? sanitizeLLMDiagnostic(cause.name) : null,
    causeMessage:
      cause instanceof Error ? sanitizeLLMDiagnostic(cause.message) : null,
    httpStatus: readStatus(error),
    errorCode:
      readCode(error).length === 0
        ? null
        : sanitizeLLMDiagnostic(readCode(error)),
    errorStage,
    sanitizedStackTrace:
      stack === null
        ? null
        : sanitizeLLMDiagnostic(stack.split("\n").slice(0, 8).join("\n")),
  };
}

class LLMTransportFailure extends Error {
  constructor(
    readonly stage: "api-execution-guard" | "client-initialization" | "transport-request",
    readonly originalError: unknown,
  ) {
    super(originalError instanceof Error ? originalError.message : "Transport failure");
    this.name = "LLMTransportFailure";
  }
}

export function classifyLLMError(error: unknown): {
  category: LLMErrorCategory;
  retryable: boolean;
  retryAfterMs: number | null;
} {
  if (error instanceof APIConnectionTimeoutError) {
    return { category: "timeout", retryable: true, retryAfterMs: null };
  }
  if (error instanceof APIConnectionError) {
    return { category: "network-error", retryable: true, retryAfterMs: null };
  }
  if (error instanceof APIUserAbortError) {
    return { category: "cancelled", retryable: false, retryAfterMs: null };
  }
  const status = readStatus(error);
  const code = readCode(error);
  const message =
    typeof readErrorField(error, "message") === "string"
      ? String(readErrorField(error, "message")).toLowerCase()
      : "";
  const retryAfter = isRecord(error) ? error.headers : undefined;
  const retryAfterHeader =
    isRecord(retryAfter) &&
    typeof retryAfter.get === "function"
      ? (retryAfter.get as (name: string) => string | null)("retry-after")
      : null;
  let retryAfterMs: number | null = null;
  if (typeof retryAfterHeader === "string") {
    const seconds = Number(retryAfterHeader);
    if (Number.isFinite(seconds) && seconds >= 0) {
      retryAfterMs = seconds * 1000;
    } else {
      const dateMs = Date.parse(retryAfterHeader) - Date.now();
      if (Number.isFinite(dateMs) && dateMs > 0) retryAfterMs = dateMs;
    }
  }

  if (
    code.includes("quota") ||
    code.includes("insufficient_quota") ||
    code.includes("billing") ||
    message.includes("insufficient_quota") ||
    message.includes("billing hard limit")
  ) {
    return { category: "quota-exceeded", retryable: false, retryAfterMs: null };
  }
  if (code.includes("server_error") || code.includes("server-error")) {
    return { category: "server-error", retryable: true, retryAfterMs };
  }
  if (status === 400 || status === 422) {
    return { category: "invalid-request", retryable: false, retryAfterMs: null };
  }
  if (status === 401) {
    return { category: "authentication", retryable: false, retryAfterMs: null };
  }
  if (status === 403) {
    return { category: "permission-denied", retryable: false, retryAfterMs: null };
  }
  if (status === 429) {
    const knownRateLimit =
      code.includes("rate_limit") ||
      code.includes("rate-limit") ||
      message.includes("rate limit") ||
      retryAfterMs !== null;
    return knownRateLimit
      ? { category: "rate-limit", retryable: true, retryAfterMs }
      : { category: "unknown", retryable: false, retryAfterMs: null };
  }
  if (status !== null && status >= 500) {
    return { category: "server-error", retryable: true, retryAfterMs };
  }
  if (
    isRecord(error) &&
      typeof error.code === "string" &&
      /^(ECONN|EAI_|ETIMEDOUT|ENOTFOUND|ECONNRESET)/.test(error.code)
  ) {
    return { category: "network-error", retryable: true, retryAfterMs: null };
  }
  return { category: "unknown", retryable: false, retryAfterMs: null };
}

class LLMAbortError extends Error {
  constructor(readonly reason: "timeout" | "deadline-exceeded" | "cancelled") {
    super(reason);
    this.name = "LLMAbortError";
  }
}

function executeAbortably<T>(
  pending: Promise<T>,
  signal: AbortSignal,
  reason: () => LLMAbortError,
): Promise<T> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(reason());
      return;
    }
    const cleanup = () => signal.removeEventListener("abort", onAbort);
    const onAbort = () => {
      cleanup();
      reject(reason());
    };
    signal.addEventListener("abort", onAbort, { once: true });
    pending.then(
      (value) => {
        cleanup();
        resolve(value);
      },
      (error: unknown) => {
        cleanup();
        reject(error);
      },
    );
  });
}

function waitForDelay(
  delayMs: number,
  signal: AbortSignal,
  reason: () => LLMAbortError,
): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(reason());
      return;
    }
    const timer = setTimeout(finish, delayMs);
    const onAbort = () => finish(reason());
    function finish(error?: LLMAbortError) {
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
      if (error) reject(error);
      else resolve();
    }
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function normalizedUsage(usage: UsageLike | null | undefined): NormalizedTokenUsage | null {
  if (!usage) return null;
  try {
    return normalizeUsage(usage);
  } catch {
    return null;
  }
}

function responseCost(
  model: string,
  usage: UsageLike | null | undefined,
  pricingTable: Record<string, ModelPricing>,
): number | null {
  try {
    const cost = calculateEstimatedCost(model, usage, pricingTable);
    return cost.status === "calculated" ? cost.cost.totalCost : null;
  } catch {
    return null;
  }
}

export function createLLMClient(options: LLMClientOptions) {
  if (!Number.isFinite(options.budgetUsd) || options.budgetUsd < 0) {
    throw new RangeError("budgetUsd must be a finite non-negative number");
  }
  const pricingTable = options.pricingTable ?? MODEL_PRICING;
  const random = options.random ?? Math.random;
  let knownSessionCost = 0;
  let unconfirmedCostRequestCount = 0;
  let unconfirmedCostEstimate = 0;
  let activeRequest = false;

  function getBudgetSummary() {
    return {
      budgetUsd: options.budgetUsd,
      knownSessionCostUsd: knownSessionCost,
      unconfirmedCostEstimateUsd: unconfirmedCostEstimate,
      unconfirmedCostRequestCount,
    };
  }

  async function execute(request: LLMRequestOptions): Promise<LLMRequestResult> {
    const startedAt = performance.now();
    const history: LLMAttemptRecord[] = [];
    let response: LLMTransportResponse | null = null;
    let errorCategory: LLMErrorCategory | null = null;
    let lastStatus: "failed" | "timeout" | "deadline-exceeded" | "cancelled" | "budget-blocked" = "failed";
    let latestUsage: NormalizedTokenUsage | null = null;
    let requestCost = 0;
    let totalBackoffMs = 0;
    let reservedRemaining = 0;
    let lastErrorDiagnostics: LLMErrorDiagnostics | null = null;
    try {
      assertValidRequest(request);
      requestCost = estimateRequestCost(
        request.model,
        request.estimatedInputTokens,
        request.maxOutputTokens,
        pricingTable,
      );
    } catch (error) {
      return makeFailure(
        request.signal?.aborted ? "cancelled" : "failed",
        request,
        startedAt,
        history,
        0,
        null,
        request.signal?.aborted ? "cancelled" : null,
        error,
        "request-validation",
      );
    }
    if (activeRequest) {
      return makeFailure(
        "failed",
        request,
        startedAt,
        history,
        0,
        null,
        "unknown",
        new Error("Concurrent requests are not supported by this session budget guard"),
        "budget-guard",
      );
    }
    activeRequest = true;
    const maximumAttempts = request.maxRetries + 1;
    const initialReservation = requestCost * maximumAttempts;
    if (
      knownSessionCost +
        unconfirmedCostEstimate +
        initialReservation >
      options.budgetUsd + 1e-12
    ) {
      activeRequest = false;
      return {
        ...makeFailure(
          "budget-blocked",
          request,
          startedAt,
          history,
          0,
          null,
          null,
          new Error("Budget Guard blocked the request before transport execution"),
          "budget-guard",
        ),
        estimatedCostUsd: null,
      };
    }
    reservedRemaining = initialReservation;

    const overallController = new AbortController();
    let deadlineExpired = false;
    let activeController: AbortController | null = null;
    const deadlineTimer = setTimeout(() => {
      deadlineExpired = true;
      overallController.abort();
      activeController?.abort();
    }, request.overallTimeoutMs);
    const onExternalAbort = () => {
      activeController?.abort();
      overallController.abort();
    };
    request.signal?.addEventListener("abort", onExternalAbort, { once: true });

    try {
      for (let attempt = 1; attempt <= maximumAttempts; attempt += 1) {
        if (request.signal?.aborted) {
          lastStatus = "cancelled";
          errorCategory = "cancelled";
          break;
        }
        if (deadlineExpired || overallController.signal.aborted) {
          lastStatus = "deadline-exceeded";
          errorCategory = "deadline-exceeded";
          break;
        }
        if (
          attempt > 1 &&
          knownSessionCost +
            unconfirmedCostEstimate +
            reservedRemaining >
            options.budgetUsd + 1e-12
        ) {
          lastStatus = "budget-blocked";
          errorCategory = null;
          lastErrorDiagnostics = createLLMErrorDiagnostics(
            new Error("Budget Guard blocked the next retry before transport execution"),
            "budget-guard",
          );
          break;
        }
        lastStatus = "failed";
        errorCategory = null;

        const attemptStartedAt = performance.now();
        const controller = new AbortController();
        activeController = controller;
        let abortReason: LLMAbortError["reason"] | null = null;
        const abortForExternal = () => {
          abortReason = "cancelled";
          controller.abort();
        };
        const abortForDeadline = () => {
          abortReason = "deadline-exceeded";
          controller.abort();
        };
        if (request.signal?.aborted) abortForExternal();
        else request.signal?.addEventListener("abort", abortForExternal, { once: true });
        overallController.signal.addEventListener("abort", abortForDeadline, { once: true });
        const timeoutTimer = setTimeout(() => {
          abortReason = "timeout";
          controller.abort();
        }, request.timeoutMs);

        let attemptStatus: LLMAttemptRecord["status"] = "failed";
        let attemptCategory: LLMErrorCategory | null = null;
        let attemptErrorPolicy: ReturnType<typeof classifyLLMError> | null = null;
        let attemptErrorDiagnostics: LLMErrorDiagnostics | null = null;
        let backoffMs = 0;
        let attemptUsage: NormalizedTokenUsage | null = null;
        let attemptCost: number | null = null;
        try {
          const pending = options.transport.execute(request, controller.signal);
          response = await executeAbortably(
            pending,
            controller.signal,
            () => new LLMAbortError(abortReason ?? "cancelled"),
          );
          attemptUsage = normalizedUsage(response.usage);
          latestUsage = attemptUsage;
          attemptCost = responseCost(response.model, response.usage, pricingTable);
          if (response.status === "completed") {
            attemptStatus = "completed";
            errorCategory = null;
            lastStatus = "failed";
          } else if (response.status === "incomplete") {
            attemptStatus = "incomplete";
            errorCategory = null;
            lastStatus = "failed";
          } else {
            attemptErrorPolicy = classifyLLMError(response.error);
            attemptErrorDiagnostics = createLLMErrorDiagnostics(
              response.error ??
                new Error("Model returned failed status without error details"),
              "model-response",
            );
            attemptStatus = "failed";
            attemptCategory = attemptErrorPolicy.category;
            errorCategory = attemptErrorPolicy.category;
            if (!attemptErrorPolicy.retryable) lastStatus = "failed";
          }
        } catch (error) {
          if (error instanceof LLMAbortError || abortReason !== null) {
            const reason =
              error instanceof LLMAbortError ? error.reason : abortReason ?? "cancelled";
            attemptStatus =
              reason === "timeout"
                ? "timeout"
                : reason === "deadline-exceeded"
                  ? "deadline-exceeded"
                  : "cancelled";
            attemptCategory = reason;
            errorCategory = reason;
            attemptErrorPolicy = {
              category: reason,
              retryable: reason === "timeout",
              retryAfterMs: null,
            };
            attemptErrorDiagnostics = createLLMErrorDiagnostics(
              error,
              "transport-request",
            );
            lastStatus =
              reason === "timeout"
                ? "timeout"
                : reason === "deadline-exceeded"
                  ? "deadline-exceeded"
                  : "cancelled";
          } else {
            const transportFailure =
              error instanceof LLMTransportFailure ? error : null;
            const originalError = transportFailure
              ? transportFailure.originalError
              : error;
            attemptErrorPolicy = classifyLLMError(originalError);
            attemptErrorDiagnostics = createLLMErrorDiagnostics(
              originalError,
              transportFailure?.stage ?? "transport",
            );
            attemptStatus =
              attemptErrorPolicy.category === "timeout"
                ? "timeout"
                : attemptErrorPolicy.category === "cancelled"
                  ? "cancelled"
                  : "failed";
            attemptCategory = attemptErrorPolicy.category;
            errorCategory = attemptErrorPolicy.category;
            if (attemptErrorPolicy.category === "timeout") lastStatus = "timeout";
            else if (attemptErrorPolicy.category === "cancelled") lastStatus = "cancelled";
          }
        } finally {
          clearTimeout(timeoutTimer);
          request.signal?.removeEventListener("abort", abortForExternal);
          overallController.signal.removeEventListener("abort", abortForDeadline);
          activeController = null;
        }

        reservedRemaining = Math.max(0, reservedRemaining - requestCost);
        if (attemptCost === null) {
          unconfirmedCostRequestCount += 1;
          unconfirmedCostEstimate += requestCost;
        } else {
          knownSessionCost += attemptCost;
        }
        history.push({
          attempt,
          status: attemptStatus,
          latencyMs: performance.now() - attemptStartedAt,
          errorCategory: attemptCategory,
          backoffMs: 0,
          usage: attemptUsage,
          estimatedCostUsd: attemptCost,
          errorDiagnostics: attemptErrorDiagnostics,
        });
        lastErrorDiagnostics = attemptErrorDiagnostics;

        if (response?.status === "completed" || response?.status === "incomplete") {
          break;
        }
        if (lastStatus === "deadline-exceeded" || lastStatus === "cancelled") {
          break;
        }

        const classified = attemptErrorPolicy;
        if (!classified?.retryable || attempt >= maximumAttempts) break;

        const retryIndex = attempt - 1;
        const capped =
          request.baseDelayMs === 0
            ? 0
            : Math.min(
                request.baseDelayMs * 2 ** retryIndex,
                request.maxDelayMs,
              );
        const jittered = request.jitter ? random() * capped : capped;
        if (!Number.isFinite(jittered) || jittered < 0 || jittered > capped) {
          lastStatus = "failed";
          errorCategory = "unknown";
          lastErrorDiagnostics = createLLMErrorDiagnostics(
            new Error("Injected jitter source returned a value outside 0..1"),
            "backoff",
          );
          break;
        }
        backoffMs = Math.max(jittered, classified.retryAfterMs ?? 0);
        if (
          knownSessionCost +
            unconfirmedCostEstimate +
            reservedRemaining >
          options.budgetUsd + 1e-12
        ) {
          lastStatus = "budget-blocked";
          errorCategory = null;
          lastErrorDiagnostics = createLLMErrorDiagnostics(
            new Error("Budget Guard blocked the next retry before backoff"),
            "budget-guard",
          );
          break;
        }
        history[history.length - 1]!.backoffMs = backoffMs;
        const backoffStartedAt = performance.now();
        try {
          await waitForDelay(backoffMs, overallController.signal, () =>
            new LLMAbortError(
              request.signal?.aborted
                ? "cancelled"
                : deadlineExpired
                  ? "deadline-exceeded"
                  : "deadline-exceeded",
            ),
          );
          totalBackoffMs += performance.now() - backoffStartedAt;
        } catch (error) {
          totalBackoffMs += performance.now() - backoffStartedAt;
          const reason =
            request.signal?.aborted
              ? "cancelled"
              : deadlineExpired || error instanceof LLMAbortError
                ? "deadline-exceeded"
                : "deadline-exceeded";
          lastStatus = reason;
          errorCategory = reason;
          lastErrorDiagnostics = createLLMErrorDiagnostics(error, "backoff");
          break;
        }
        response = null;
      }
    } finally {
      clearTimeout(deadlineTimer);
      request.signal?.removeEventListener("abort", onExternalAbort);
      activeRequest = false;
    }

    const finalCost = history.some((item) => item.estimatedCostUsd === null)
      ? null
      : history.reduce(
      (total, item) => total + (item.estimatedCostUsd ?? 0),
      0,
    );
    const finalStatus =
      response?.status === "completed"
        ? "completed"
        : response?.status === "incomplete"
          ? "incomplete"
          : lastStatus;
    const budgetStatus: "allowed" | "blocked" =
      finalStatus === "budget-blocked" ? "blocked" : "allowed";
    const base = {
      requestModel: request.model,
      responseModel: response?.model ?? null,
      responseStatus: response?.status ?? null,
      responseText: response?.outputText ?? null,
      totalLatencyMs: performance.now() - startedAt,
      attemptCount: history.length,
      retryCount: Math.max(0, history.length - 1),
      totalBackoffMs,
      usage: latestUsage,
      estimatedCostUsd: history.length === 0 ? null : finalCost,
      knownSessionEstimatedCostUsd: knownSessionCost,
      unconfirmedCostEstimateUsd: unconfirmedCostEstimate,
      unconfirmedCostRequestCount,
      budgetUsd: options.budgetUsd,
      budgetStatus,
      errorCategory,
      errorDiagnostics: lastErrorDiagnostics,
      incompleteReason: response?.incompleteReason ?? null,
      attemptHistory: history,
    };
    if (finalStatus === "completed" && response) {
      return {
        ...base,
        status: "completed",
        completed: true,
        responseStatus: "completed",
        responseText: response.outputText,
      };
    }
    if (finalStatus === "incomplete" && response) {
      return {
        ...base,
        status: "incomplete",
        completed: false,
        responseStatus: "incomplete",
        responseText: response.outputText,
      };
    }
    const failureStatus:
      | "failed"
      | "timeout"
      | "deadline-exceeded"
      | "cancelled"
      | "budget-blocked" =
      finalStatus === "timeout" ||
      finalStatus === "deadline-exceeded" ||
      finalStatus === "cancelled" ||
      finalStatus === "budget-blocked"
        ? finalStatus
        : "failed";
    return {
      ...base,
      status: failureStatus,
      completed: false,
      responseStatus: response?.status === "failed" ? "failed" : null,
      responseText: response?.status === "failed" ? response.outputText : null,
    };
  }

  function makeFailure(
    status: "failed" | "timeout" | "deadline-exceeded" | "cancelled" | "budget-blocked",
    request: LLMRequestOptions,
    startedAt: number,
    history: LLMAttemptRecord[],
    backoffMs: number,
    response: LLMTransportResponse | null,
    category: LLMErrorCategory | null,
    error: unknown,
    stage: LLMFailureStage,
  ): LLMRequestResult {
    const errorDiagnostics = createLLMErrorDiagnostics(error, stage);
    return {
      status,
      completed: false,
      requestModel: typeof request?.model === "string" ? request.model : "",
      responseModel: response?.model ?? null,
      responseStatus: null,
      responseText: null,
      totalLatencyMs: performance.now() - startedAt,
      attemptCount: history.length,
      retryCount: Math.max(0, history.length - 1),
      totalBackoffMs: backoffMs,
      usage: null,
      estimatedCostUsd: null,
      knownSessionEstimatedCostUsd: knownSessionCost,
      unconfirmedCostEstimateUsd: unconfirmedCostEstimate,
      unconfirmedCostRequestCount,
      budgetUsd: options.budgetUsd,
      budgetStatus: status === "budget-blocked" ? "blocked" : "allowed",
      errorCategory: category,
      errorDiagnostics,
      incompleteReason: null,
      attemptHistory: history,
    };
  }

  return { execute, getBudgetSummary };
}

export function createOpenAITransport(
  assertApiExecutionAllowed: () => void,
): LLMTransport {
  let client: OpenAI | undefined;
  return {
    async execute(request, signal) {
      try {
        assertApiExecutionAllowed();
      } catch (error) {
        throw new LLMTransportFailure("api-execution-guard", error);
      }
      if (!client) {
        try {
          client = new OpenAI({ maxRetries: 0 });
        } catch (error) {
          throw new LLMTransportFailure("client-initialization", error);
        }
      }
      let response: Response;
      try {
        response = await client.responses.create(
          {
            model: request.model,
            instructions: request.instructions,
            input: request.input,
            max_output_tokens: request.maxOutputTokens,
            store: false,
            stream: false,
          },
          {
            signal,
            timeout: request.timeoutMs,
            maxRetries: 0,
          },
        );
      } catch (error) {
        throw new LLMTransportFailure("transport-request", error);
      }
      return {
        model: response.model,
        status:
          response.status === "completed"
            ? "completed"
            : response.status === "incomplete"
              ? "incomplete"
              : "failed",
        outputText: response.output_text ?? "",
        usage: response.usage ?? null,
        incompleteReason: response.incomplete_details?.reason ?? null,
        error: response.error
          ? {
              code: response.error.code,
              message: response.error.message,
            }
          : null,
      };
    },
  };
}
