# Day 06 — Model Comparison & Reliability

## 1. 학습 목표

- 동일한 10문제로 모델별 응답 품질, 지연, Usage, 예상 비용을 비교한다.
- Request Timeout과 전체 작업의 Overall Deadline을 구분한다.
- Retry, 지수 Backoff, Full Jitter, 오류별 재시도 정책을 검증한다.
- 요청 전 비용 예약 및 Usage 미수신 비용 추정을 포함한 세션 Budget Guard를 구현한다.
- Mock Transport를 통해 API 없이 공통 실행 정책을 통합 검증한다.

코드 구현과 로컬 검증은 Day 06 산출물이며, 실제 API 실험 및 학습 완료와는 별개다.

## 2. Model Comparison 기준

Experiment A는 같은 Instructions, 10개 평가 문제, 출력 한도 2,000, Non-Streaming, `store: false`, Retry 0회를 사용한다. 계획된 실제 비교 호출은 모델당 1회다. 기본 API 실행은 A-1만 활성화되어 있고, A-2는 소스의 `main()`에서 직접 활성화해야 한다.

문제 구성은 JavaScript, TypeScript, 비동기 처리, 데이터베이스/트랜잭션, 논리 추론 각 2문제다. 정답표는 요청 Input과 분리되어 코드에서만 관리한다. 출력은 JSON 파싱, 구조 및 답변 유효성, 정답 일치 순서로 검사한다. JSON/Schema 실패는 정답률과 구분하며, 미완료 응답은 형식이 유효해도 정답률을 계산하지 않는다.

품질은 10개 중 맞힌 개수와 정확도로 기록한다. Latency는 클라이언트가 관찰한 전체 응답 시간이고 토큰 사용량은 API Usage다. `estimatedInputTokens: 3000`은 예산 계산용 수동 추정치이지 토크나이저로 측정한 값이 아니다. 출력 한도 2,000은 두 모델에 동일하게 전달한다.

단일 요청 결과는 일반적인 정확도나 성능 우위를 입증하지 않는다. 모델별 1회 호출은 비교 실습의 계획치일 뿐, 현재 실행된 호출이 아니다.

## 3. Timeout, Deadline, Retry

- Request Timeout: 각 Transport 시도에 별도 AbortController를 사용하고, `timeoutMs` 이후 signal을 취소한다.
- Overall Deadline: 최초 요청부터 모든 재시도와 대기까지 `overallTimeoutMs`로 제한한다. Deadline 만료는 Request Timeout 및 User Cancellation과 별도 상태다.
- 외부 AbortSignal은 사용자 취소로 분류하며 추가 재시도를 하지 않는다. 이미 취소된 signal은 Transport 이전에 거부한다.
- 재시도는 Rate Limit(원인을 식별할 수 있는 429), Server Error, Network Error, Request Timeout에 한정한다. 인증, 권한, 입력 오류, Quota, 알 수 없는 오류는 재시도하지 않는다. 원인이 불명확한 429는 재시도하지 않는다.
- `Retry-After`가 유효하면 계산한 대기보다 짧지 않도록 반영하고 Overall Deadline을 넘기지 않는다.
- 설치된 OpenAI SDK 7.80.0은 연결 오류를 `APIConnectionError`, timeout을 그 하위 클래스 `APIConnectionTimeoutError`로 제공한다. `APIUserAbortError`는 취소로 분류한다. SDK 오류 타입으로 확인되는 연결/Timeout만 재시도하며 일반 JavaScript `TypeError`는 `unknown`으로 분류해 재시도하지 않는다.
- Backoff는 `min(baseDelayMs × 2^retryIndex, maxDelayMs)`이며, Full Jitter는 그 제한값에 `random()`을 곱한다. 기본 API 비교는 Retry 0회다.
- OpenAI SDK의 자동 재시도는 `maxRetries: 0`으로 꺼 두어 공통 Client의 정책과 중첩되지 않게 한다.
- Model 응답 `incomplete`는 HTTP/API 예외와 다르며 자동 재시도하지 않는다. 특히 `max_output_tokens` incomplete는 같은 설정으로 반복하지 않는다.

Timeout 및 취소는 SDK/Transport에 실제 AbortSignal을 전달한다. Transport가 signal을 무시하면 서버 작업의 중단이나 비용 제거가 보장되지 않는다.

## 4. API 오류와 Budget Guard

HTTP/API 예외 분류와 모델 응답의 `completed`, `incomplete`, `failed` 상태는 별도로 다룬다. 429는 상태 코드만으로 Rate Limit이라 판단하지 않는다. SDK가 제공한 코드/메시지를 우선하며 `insufficient_quota` 등은 Quota로 분류한다. 실패 진단은 Error Name/Message, HTTP Status, Code, 실패 Stage를 기록하고 Stack Trace는 민감 문자열을 제거한 뒤 제한 길이로 출력한다. 오류 객체 전체, headers, API Key와 전체 환경변수는 출력하지 않는다.

요청 전 예상 비용은 등록된 모델 가격, 수동 추정 입력 토큰, 최대 출력 토큰을 사용한다. Cached Input 할인을 사전에 적용하지 않고 일반 입력 가격으로 계산한다. Reasoning Token은 Output Token 안에 포함되므로 중복 가산하지 않는다.

최대 Retry까지의 예상 비용을 먼저 예약한다. 각 시도가 끝나면 Usage가 있으면 실제 Usage 기반 학습용 예상액으로 예약을 대체하고, Usage나 가격을 확인할 수 없으면 해당 시도의 요청 전 추정액을 미확정 비용으로 보수적으로 유지한다. Retry 직전에도 미확정액, 확인된 예상액, 남은 예약을 다시 검사한다. 예약은 실제 청구액의 절대 상한이 아니다. Day 06 비용 Assertion은 고정된 synthetic Mock 가격표를 사용하고 실제 모델 가격표와 분리되어 있다.

Budget Guard는 재사용되는 단일 Client 내 순차 실행 전용이다. 한 프로세스에서 A-1과 A-2를 연속 실행하면 예산/비용 상태를 공유하지만, 별도 프로세스에서 각각 실행하면 상태와 누적 비용이 초기화된다. 프로세스 재시작 시 예산/비용 상태가 초기화되며 DB, 파일 저장 등 영속화나 분산 동시성 제어는 제공하지 않는다. Mock에서 발생한 가상 비용은 실제 API 비용이 아니다.

## 5. 공통 Client와 재사용 코드

`src/utils/llm-client.ts`는 요청 입력 검증, 모델 가격 및 요청 전 비용 계산, 예산 확인, Request Timeout/Overall Deadline, Retry/Backoff/Jitter, 오류 분류, 응답 상태, Usage/예상 비용, 시도 기록을 담당한다.

- `LLMTransport` 주입으로 Mock과 API가 동일한 정책을 사용한다.
- `createOpenAITransport()`는 호출 시마다 실행 가드를 검사하고, 첫 API 요청에서만 Client를 생성한다. SDK Retry는 비활성화하며 요청은 Non-Streaming과 `store: false`다.
- `token-cost.ts`의 Usage 정규화와 실제 Usage 기준 예상 비용 계산을 재사용한다. 요청 전 비용 추정은 가격표의 입력/출력 단가를 사용한다.
- `conversation-memory.ts`와 `streaming-response.ts`는 변경하지 않았다.
- Streaming Client 통합은 Day 07 범위다. 이미 사용자에게 일부 Streaming 응답을 전달한 뒤 재시도하면 서로 다른 응답이 섞이거나 중복될 수 있으므로 이 Client는 Non-Streaming만 처리한다.

## 6. 실험 A~F

- A-1 `experimentLowCostModel()`: `OPENAI_LOW_COST_MODEL`을 우선 사용하고 없으면 기존 `OPENAI_MODEL`로 fallback한다. 이름과 무관하게 실제로 저비용이라고 단정하지 않는다.
- A-2 `experimentHighPerformanceModel()`: `OPENAI_HIGH_PERFORMANCE_MODEL`을 별도 설정한다. A-1과 같은 모델이면 거부한다. 고성능/저비용 상대 평가는 가격 및 모델 정보 확인 후 사용자가 판단한다.
- B `experimentTimeout()`: 100ms 정상 완료, 요청 Timeout, 사용자 취소, Backoff 중 Overall Deadline을 확인한다.
- C `experimentRetry()`: 503 복구/소진, 401 재시도 금지, 지수 Backoff, 결정적 Full Jitter를 확인한다.
- D `experimentErrorHandling()`: API 오류 유형별 분류 및 재시도 가능 여부를 Mock으로 확인한다.
- E `experimentBudgetGuard()`: 예산 허용, 초과 차단, 경계값, Usage 누락, 실제 Usage가 초기 추정치를 넘은 뒤 Retry 재차단을 확인한다.
- F `experimentCommonClientValidation()`: `node:assert/strict`로 잘못된 요청/가격, 취소/Deadline, 재시도, 비용, 응답 상태, API 안전, 통합 실패를 검사한다. 실패 시 프로세스 종료 코드도 실패로 설정한다.

## 7. 모델/가격 사전 설정

현재 `src/utils/token-cost.ts`의 `gpt-6-luna` 값은 학습용 예시 가격이며 최신 공식 가격으로 확인되지 않았다. 고성능 모델 ID 및 가격도 프로젝트에서 확정되지 않았다. 실제 요청 전에 신뢰할 수 있는 공식 자료를 사용자가 직접 확인해야 한다. 모델 목록 조회 API는 실행하지 않는다.

1. 사용자가 확인한 모델 ID와 단가를 `src/utils/token-cost.ts`의 가격표에 반영한다. 단가는 USD / 1M tokens 기준이다.
2. `.env`에 선택 모델을 지정한다.

```dotenv
OPENAI_LOW_COST_MODEL=
OPENAI_HIGH_PERFORMANCE_MODEL=
# OPENAI_MODEL은 A-1의 기존 fallback으로 유지됨
DAY06_BUDGET_USD=5
DAY06_MODEL_IDS_CONFIRMED=true
DAY06_PRICING_CONFIRMED=true
```

`DAY06_MODEL_IDS_CONFIRMED`와 `DAY06_PRICING_CONFIRMED`를 명시적으로 `true`로 설정하지 않으면 API 요청 전 차단된다. 이 확인값은 사용자의 검토를 기록하는 안전 확인이지 모델 ID/단가의 자동 검증은 아니다. `.env` 값이나 API Key는 출력하지 않는다.

## 8. 실행 방법

macOS:

```bash
npm run typecheck
npm run day06:local
npm run day06
```

Windows PowerShell:

```powershell
npm.cmd run typecheck
npm.cmd run day06:local
npm.cmd run day06
```

`day06:local`만 API 없는 로컬 검증 경로다. `day06`은 사용자 직접 실행용 실제 API 경로이며 A-1 요청을 수행한다. 둘 다 인자 없이 실행하면 안내만 나오고, 인자 충돌/추가/알 수 없는 인자는 차단된다. 이 구현 작업 중 `day06`은 실행하지 않았다.

## 9. 검증 및 실험 결과 기록

로컬 검증 결과:

- `npm.cmd run typecheck`: 통과.
- `npm.cmd run day06:local`: 통과.
- B: 정상 완료, Request Timeout, 사용자 취소, Overall Deadline 중 Backoff 취소 및 추가 요청 없음 확인.
- C: 503 두 번 후 복구(3회 시도, Retry 2회, 계획 Backoff 100ms/200ms), Retry 소진, 401 재시도 금지, Request Timeout 후 Retry, 결정적 Full Jitter 확인.
- D: 400/401/403/429 Rate Limit/429 Quota/불명확한 429/5xx, SDK 연결·Timeout·취소 오류, 일반 `TypeError` 오류 분류 및 정책 Assertion 통과. SDK `RateLimitError`의 `Retry-After` 값이 시도 Backoff로 전달되는 Mock Assertion 포함.
- E: 예산 허용, 예산 초과 시 Transport 호출 0, 경계값 허용, Usage 누락 추정액 유지, 실제 Usage 증가 후 Retry 재차단 Assertion 통과.
- F: 잘못된 요청/가격, 취소 및 Deadline, Retry와 incomplete 상태, JSON/Schema/Content 검증, Usage/비용, API 실행 가드, 통합 예산 실패, 진단 필드와 민감 문자열 제거 Assertion 등 모든 그룹 통과.
- 로컬 종료 출력: Actual API Calls `0`, Actual API Cost `$0`.
- Mock 시간과 비용은 실행 환경에 따라 달라질 수 있으며, 실제 API 측정값이 아니다.

실제 API 결과 기록 양식 (현재 미실행):

| Model | Response Model | Status | Completed | Latency | JSON/Schema/Content | Correct / Accuracy | Input / Cached / Output / Reasoning / Total | Estimated Cost | Cost per Correct | API Attempts |
|---|---|---|---|---:|---|---|---|---:|---:|---:|
| A-1 | 미실행 | 미실행 | - | - | - | - | - | - | - | 0 |
| A-2 | 미실행 | 미실행 | - | - | - | - | - | - | - | 0 |

Expected input token 수는 토크나이저 측정값이 아니며, 가격표 기반 비용은 실제 청구액이 아니다. Usage 또는 가격을 확인할 수 없는 비용은 `unavailable`로 기록한다. 정답 수가 0이면 정답당 비용도 `unavailable`이다.

## 10. 한계 및 Day 07 연결

- 모델 ID/가격 확인, 실제 SDK 응답, 실제 청구 비용, 실제 모델별 정확도/Latency는 아직 검증하지 않았다.
- 기존 `gpt-6-luna` 가격은 검증된 공식 가격이 아니다. 사용자가 검토 후 갱신하고 명시적으로 확인하기 전에는 비교 실행을 차단한다.
- 예상 입력 토큰은 예산 목적으로 지정한 수동 추정이며, 모델별 실제 토크나이저 사용량이 아니다. Pricing/estimated cap은 실제 비용의 절대 상한이 아니다.
- Session 예산은 단일 프로세스/순차 요청에서만 유효하며 재시작 시 초기화된다.
- signal을 무시하는 Transport에서는 취소를 보장할 수 없다.
- 로컬 Mock 결과는 실제 모델 품질이나 네트워크 성능을 보여주지 않는다.
- Day 07에서는 Client 공통 계층과 Day 05 Streaming 상태 처리를 정식 통합한다. Streaming 전달이 시작된 후 자동 Retry를 허용할지 별도 정책이 필요하다.
