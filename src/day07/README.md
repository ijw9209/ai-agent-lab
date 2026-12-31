# Day 07 — LLM Client v1.0 Integration

## 1. 학습 목표

Day 01~06에서 만든 LLM 호출, Prompt, Conversation Memory, Streaming, Token/Cost, Timeout, Retry, Budget Guard를 하나의 LLM Client v1.0으로 통합한다.

이번 Day의 목적은 새 기능을 늘리는 것이 아니라, 기존 모듈의 재사용, 실행 순서, 상태 일관성을 검증하는 것이다. 코드 구현과 로컬 검증은 Day 07 산출물이며, 실제 API 실험과 학습 완료는 별개다.

## 2. 기존 Day 01~06 모듈과의 관계

- Day 02 `token-cost.ts`: Usage 정규화, Reasoning Token 포함 관계, 학습용 예상 비용 계산
- Day 04 `conversation-memory.ts`: Turn 저장, 최근 Turn 조회, 초기화
- Day 05 `streaming-response.ts`: Delta 누적, TTFT, exact match, Memory 저장 가능 여부
- Day 06 `llm-client.ts`: Non-streaming 실행 정책, 오류 분류, Budget Guard, API Transport
- Day 07은 위 모듈을 수정해 Day 01~06 실습 코드를 바꾸지 않고, Unified Client로 연결한다.

## 3. LLM Client v1.0 아키텍처

통합 방식은 **기존 Client 확장 + 얇은 Unified 계층**이다.

- `src/utils/llm-client.ts`: Day 06 Client에 Streaming 실행, message input, 공유 Budget/순차 실행 제한을 최소 확장했다. Day 06의 `execute()` 계약은 유지한다.
- `src/utils/unified-llm-client.ts`: 설정 병합, Prompt/History 구성, Memory Commit, 세션 Usage 집계, `chat()`/`stream()` 공개 API를 담당한다.
- `src/day07/index.ts`: Mock 실험 A~F와 사용자 실행용 API 통합 실험을 담당한다.

기존 `createLLMClient()`를 그대로 감싸기만 하면 Streaming이 별도 Budget 상태를 갖게 되므로, 비용 상태를 Client 내부에 공유하도록 확장했다. Budget, Retry, Timeout 루프를 Unified 계층에 다시 구현하지 않았다.

## 4. 공통 실행 생명주기

정상 실행:

```text
Request Preparation
  → Prompt & Context Composition
  → Request / Pricing Validation
  → Budget Check
  → Execution Policy
  → Transport Execution
  → Response Processing
  → Usage & Cost Accounting
  → Response Validation
  → Memory Commit
  → Final Result
```

Retry:

```text
Attempt Failure
  → Error Classification
  → Attempt Usage / Cost Accounting
  → Retry Eligibility
  → Remaining Budget / Deadline Check
  → Backoff
  → Cancellation / Budget / Deadline Recheck
  → Next Attempt
```

응답 검증에 실패해도 이미 확인된 Usage와 비용은 유지한다. 비용 반영과 Memory 저장 조건은 분리되어 있다.

## 5. 공개 인터페이스 사용법

```typescript
const client = createUnifiedLLMClient({
  model,
  budgetUsd: 0.1,
  timeoutMs: 30_000,
  overallTimeoutMs: 60_000,
  maxRetries: 0,
  transport,
  streamingTransport,
});

const result = await client.chat({
  instructions: "너는 시니어 개발자야.",
  input: "React를 설명해줘.",
});

console.log(result.status);
console.log(client.getSessionUsage());
```

조회/초기화:

- `getHistory()`
- `resetConversation()` — Memory만 비우고 세션 비용은 유지
- `getSessionUsage()`
- `getSessionCost()`
- `getBudgetStatus()`

설정 우선순위는 Default → Client → Request다. Request는 Timeout, 모델 등을 재정의할 수 있지만 Client Budget, API 실행 가드, 등록되지 않은 모델/가격 정책은 우회할 수 없다.

## 6. Non-streaming 및 Streaming 사용 예시

Non-streaming은 `chat()`이 최종 결과를 Promise로 반환한다.

Streaming은 `stream()`이 `onDelta`로 Delta를 전달하고, Client가 전체 스트림 소비와 종료 처리를 마친 뒤 최종 결과를 반환한다.

```typescript
const result = await client.stream({
  input: "이전 내용을 요약해줘.",
  onDelta: (delta) => {
    process.stdout.write(delta);
  },
});

console.log(result.status);
```

Timeout과 Overall Deadline은 스트림 연결 이후의 이벤트 소비까지 유지된다. 연결 완료만으로 Timeout을 끝내지 않는다.

## 7. Conversation Memory 저장 정책

현재 사용자 입력은 Memory에 아직 없으므로 History 뒤에 한 번만 붙인다. `recentTurnLimit`이 있으면 `getRecentTurns()`로 Context를 고른다.

Memory Commit 조건:

- 최종 상태가 `completed`
- 응답 내용이 비어 있지 않음
- 응답 검증 통과
- Streaming이면 누적 응답과 최종 응답이 일치

다음 경우에는 정상 Turn을 저장하지 않는다.

- `incomplete`, `failed`, `timeout`, `deadline-exceeded`, `cancelled`, `interrupted`, `budget-blocked`
- 빈 응답, 응답 검증 실패
- Retry 중 실패한 Attempt

최종 성공 시에만 한 번 저장한다. 대화 초기화는 세션 Usage/Cost를 초기화하지 않는다.

## 8. Streaming Retry 및 Cancellation 정책

- 첫 출력 전달 전의 일시적 오류만 기존 Retry 조건을 만족하면 재시도한다.
- 첫 출력 전달 이후, 사용자 취소, Overall Deadline, Incomplete 응답은 자동 Retry하지 않는다.
- 이전 Attempt의 부분 응답과 새 Attempt 응답을 이어 붙이지 않는다.
- `onDelta` 콜백 오류는 Provider 네트워크 오류와 구분하며 자동 Retry하지 않는다.
- Retry 시 Streaming 상태와 AbortController를 새로 만들고, Deadline과 세션 비용은 유지한다.

취소 또는 Deadline 만료 시 Transport에 AbortSignal을 전달하고, 추가 이벤트 처리를 멈추며, Timer/Listener와 가능한 iterator를 정리한다. 부분 응답은 보존하지만 정상 Memory에는 저장하지 않는다. Transport가 signal을 무시하면 Provider 작업 중단은 보장되지 않는다.

## 9. Session Usage 및 Budget Guard 정책

Non-streaming과 Streaming은 같은 세션 비용 상태를 사용한다.

누적 항목은 요청 수, Transport Attempt 수, Retry 수, 완료/미완료/실패/취소 수, 확인된 Token, Usage 기반 추정 비용, 미확정 비용 추정, Usage 미확인 Attempt 수, Budget, 예상 잔여 예산이다.

- Reasoning Token은 Output Token에 포함되며 비용에 다시 더하지 않는다.
- Usage가 없으면 비용을 0으로 확정하지 않고 요청 전 추정액을 미확정 비용으로 유지한다.
- 같은 Attempt의 Usage는 한 번만 반영한다.
- 예상 비용이 Budget과 같으면 허용하고, 부동소수점 오차는 기존 `1e-12` 정책을 따른다.
- 동일 Client의 중첩 요청은 기존 순차 실행 제한으로 차단한다.

이 Budget Guard는 애플리케이션 추정 제어이며 실제 Provider 청구액의 절대 상한이 아니다. Mock 비용과 실제 API 비용은 분리한다.

## 10. Experiment A~F

- A: Unified Client 설정, 요청 재정의, 입력 검증, Mock Transport 주입
- B: Conversation Memory 통합, 실패 응답 미저장, Reset 후 비용 유지. B-4는 사용자 API 실험
- C: Streaming 완료/취소/Timeout/Retry 정책. C-6은 사용자 API 실험
- D: Mixed Usage, Unknown Usage, 중복 Usage 방지, 모드 간 Budget, 경계값, 동시 요청 차단
- E: Retry 성공/소진, Deadline, Budget Recheck, Non-retryable Error, Diagnostics
- F: `node:assert/strict` 기반 End-to-End 및 기존 모듈 회귀 검증

로컬 실행은 F를 통해 A~E를 함께 검증한다. 실제 API 결과는 이 README에 미리 적지 않는다.

## 11. 로컬 실행 방법

macOS:

```bash
npm run typecheck
npm run day07:local
```

Windows PowerShell:

```powershell
npm.cmd run typecheck
npm.cmd run day07:local
```

`--local`은 Mock만 실행하며 API Key가 필요 없다. 로컬 종료 시 Actual API Calls `0`, Actual API Cost `$0`을 출력해야 한다.

## 12. 실제 API 실행 방법

실제 API는 사용자가 직접 실행한다.

macOS:

```bash
npm run day07
```

Windows PowerShell:

```powershell
npm.cmd run day07
```

실행 순서:

1. Experiment B Request 1
2. Experiment B Request 2
3. Experiment C Request 3
4. Session Usage Summary

동일 프로세스, 동일 Unified Client, 동일 Memory, 동일 Budget을 사용한다. 저비용 모델, `maxRetries: 0`, SDK `maxRetries: 0`, `store: false`, 최대 Transport 3회다. 이전 요청이 실패하면 이후 실험을 중단한다. API 실행 중 Mock 실험은 자동 실행하지 않는다.

권장 설정: `budgetUsd: 0.10`, `timeoutMs: 30000`, `overallTimeoutMs: 60000`, `maxOutputTokens: 500`, `estimatedInputTokens: 2000`. Input Token 수는 수동 추정이며 Tokenizer 결과가 아니다. Incomplete가 나와도 제한을 자동으로 늘리거나 재호출하지 않는다.

## 13. API 안전장치

- 인자가 없으면 사용 방법만 출력한다.
- `--api`와 `--local`을 함께 쓰거나 알 수 없는 인자를 주면 차단한다.
- `--api`가 정확히 하나일 때만 API 경로를 허용한다.
- OpenAI Client는 API Transport 실행 시점에만 지연 생성한다.
- Transport 실행 직전에도 `assertApiExecutionAllowed()`를 다시 확인한다.
- Day 06과 같이 모델 ID/가격 확인 플래그가 없으면 실제 요청 전에 차단한다. Day 07은 `DAY07_MODEL_IDS_CONFIRMED`/`DAY07_PRICING_CONFIRMED`를 사용하며, 기존 `DAY06_*` 확인 값도 재사용한다.
- 모듈 import만으로 실험이나 API 호출이 실행되지 않는다.
- API Key, 환경변수 전체, 비밀 값은 출력하지 않는다.

## 14. 현재 구현의 한계

- 상태와 Budget은 단일 프로세스, 순차 요청에서만 유효하다.
- Memory와 비용은 프로세스 재시작 시 초기화된다.
- Budget Guard는 추정 비용 기준이며 실제 청구 상한이 아니다.
- AbortSignal을 무시하는 Transport/Provider의 작업 중단은 보장하지 않는다.
- 자동 모델 라우팅, 대화 요약, Vector DB, 영속 Memory는 포함하지 않는다.
- 실제 API 응답, TTFT, Usage, 비용은 사용자 실행 전까지 검증되지 않았다.
- 학습용 `MODEL_PRICING`은 공식 청구 단가로 확인된 값이 아닐 수 있다.

## 15. 이후 학습에서 확장할 영역

Day 08 이후에는 Structured Output, Tool Calling, 평가/관측처럼 Week 02 범위의 기능을 다룬다. 이번 Day에서는 그 기능을 미리 구현하지 않는다.
