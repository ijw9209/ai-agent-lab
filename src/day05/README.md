# Day 05 — Streaming

## 1. 학습 목표

OpenAI Responses API의 Streaming 응답을 직접 받아 처리하면서, 생성 중인 텍스트를 전달하고 종료 상태를 판별하는 방법을 익힌다.

- Non-Streaming과 Streaming의 차이를 비교하고 SSE 기반 응답 수신을 이해한다.
- Async Iterable과 `for await...of`로 이벤트를 순서대로 처리한다.
- Token, Chunk, Delta, Event를 구분하고 Delta를 누적해 최종 응답과 비교한다.
- TTFT(Time To First Token) 근사값과 Total Latency를 측정한다.
- Streaming 상태를 관리하고 정상 완료, 불완전 응답, 실패, 오류, 연결 중단, 사용자 취소를 구분한다.
- `AbortController`로 요청을 취소한다.
- Streaming 응답의 토큰 사용량과 예상 비용을 계산한다.
- 부분 응답과 Conversation Memory에 저장할 정상 응답을 구분한다.
- 실제 API 호출 없이 Streaming 동작을 검증한다.

## 2. 핵심 개념

### Non-Streaming과 Streaming

Non-Streaming(`stream: false`)은 생성이 끝난 뒤 전체 응답을 한 번에 받는다. Streaming(`stream: true`)은 생성 도중 이벤트를 순차적으로 받아 먼저 도착한 텍스트부터 보여줄 수 있다.

### SSE

SSE(Server-Sent Events)는 하나의 HTTP 응답 연결을 유지한 채 서버가 클라이언트에게 텍스트 형식의 이벤트를 보내는 단방향 방식이다. 이 실습에서는 OpenAI SDK가 SSE를 파싱해 이벤트 객체로 전달한다.

### Token, Chunk, Delta, Event

| 용어 | 의미 |
| --- | --- |
| Token | 모델이 텍스트를 처리하는 단위이자 사용량 계산 기준 |
| Chunk | 네트워크나 전송 계층에서 한 번에 전달되는 데이터 조각 |
| Delta | 이전까지 받은 내용에 새로 추가되는 텍스트 조각 |
| Event | `type`으로 구분되는 하나의 알림. 생성 시작, 텍스트 추가, 완료 등이 있다 |

이 단위들은 1:1로 대응하지 않는다. 하나의 Delta에 여러 Token이 담길 수 있고, 하나의 Chunk에 여러 Event가 담기거나 하나의 Event가 여러 Chunk에 나뉠 수 있다. Reasoning Token은 Output Token에 포함되지만 일반 텍스트 Delta로 전달되지 않는다.

### Async Iterable

Async Iterable은 값을 비동기적으로 하나씩 꺼낼 수 있는 객체다. `for await...of`는 다음 값이 도착할 때까지 기다렸다가 처리한다. `async function*`와 `yield`로 같은 형태의 Mock Stream을 만들 수 있다.

### 성능 지표

```text
First Text Latency  = First Text Received Time - Request Started Time
Total Latency       = Finished Time - Request Started Time
Generation Duration = Finished Time - First Text Received Time
```

- First Text Latency는 비어 있지 않은 첫 텍스트 Delta를 클라이언트가 받은 시점 기준의 TTFT 근사값이다. 네트워크, 대기열, Reasoning 시간 등이 포함될 수 있으며 모델 내부의 정확한 TTFT가 아니다.
- Non-Streaming에서는 첫 텍스트 시점을 관찰할 수 없어 `N/A`로 표시한다.
- Generation Duration도 클라이언트가 관찰한 구간이다. 첫 텍스트가 없으면 이 값과 First Text Latency는 `null`이다.

### Streaming 상태 관리

아래 상태는 애플리케이션 내부 상태이며 OpenAI API의 `response.status`와 별개의 개념이다.

| 상태 | 의미 |
| --- | --- |
| `idle` | 시작 전 |
| `connecting` | 요청을 시작했고 아직 텍스트를 받지 않음 |
| `streaming` | 첫 텍스트 Delta를 받음 |
| `completed` | 완료 이벤트와 최종 `response.status`를 확인함 |
| `incomplete` | `response.incomplete` 수신 |
| `failed` | `response.failed` 수신 |
| `error` | `error` 이벤트, 예외, 처리할 수 없는 응답 |
| `interrupted` | 종료 이벤트 없이 반복문 종료 |
| `cancelled` | 사용자 취소로 클라이언트 수신 종료 |

### AbortController

`AbortController`의 `signal`을 요청에 연결하고 `abort()`를 호출하면 클라이언트의 요청과 수신을 중단한다. 취소를 요청한 시점과 반복문이 실제로 끝난 시점은 구분한다.

### 부분 응답 처리

오류나 취소 전에 받은 텍스트는 `accumulatedText`에 보존한다. 신뢰할 수 있는 최종 완료 응답의 텍스트만 `finalText`에 기록하고, 그 외에는 `null`로 둔다.

### Streaming과 비용의 관계

Streaming은 전달 방식이며, 비용은 같은 모델과 같은 usage라면 Non-Streaming과 동일하게 계산한다. usage는 종료 이벤트의 최종 응답에서 얻는다. 취소나 오류로 usage를 받지 못하면 비용을 `unavailable`로 표시한다. 이는 무료라는 뜻이 아니며, 클라이언트 취소가 서버 측 생성을 즉시 멈추거나 비용을 없앤다고 가정하지 않는다.

## 3. 실습 환경 및 구현

```text
src/
├── day05/
│   ├── index.ts                  # 실습 실행, 이벤트 처리, 비용 집계, 실행 가드
│   └── README.md
└── utils/
    ├── streaming-response.ts     # 상태, Delta 누적, 시간 측정, 저장 가능 여부
    ├── conversation-memory.ts    # 기존 모듈, 변경하지 않음
    └── token-cost.ts             # 기존 모듈, 변경하지 않음
```

- OpenAI SDK 7.80.0과 기존 `OPENAI_MODEL`, API Key 환경 변수를 사용한다. 모델명은 trim 처리한다.
- Client는 `maxRetries: 0`, `timeout: 30_000`으로 API 요청 시점에만 생성한다.
- 요청은 `max_output_tokens: 1000`(C는 `2000`), `store: false`를 사용하며 추론 수준이나 temperature는 지정하지 않는다.

### StreamingResponseAccumulator

- `start()` → `recordEvent()` / `appendDelta()` → 종료 메서드 순으로 사용한다.
- `idle`에서 `start()` 외의 변경을 하거나 진행 중에 `start()`를 다시 호출하면 오류가 발생한다.
- 종료 상태 이후의 변경 호출은 모두 무시한다.
- Delta는 받은 순서대로 이어 붙인다. 빈 문자열은 제외하고 공백과 줄바꿈은 보존한다.
- 기본 시계는 `performance.now()`이며 생성자에 가짜 시계를 주입할 수 있다.
- `getResult()`는 내부 상태의 복사본을 반환한다.

### 이벤트 처리

| 이벤트 | 처리 |
| --- | --- |
| `response.created`, `response.in_progress` | API 응답 상태 기록 |
| `response.output_text.delta` | 누적 및 `process.stdout.write()` 출력 |
| `response.output_text.done` | 완료된 텍스트 부분 수만 기록 |
| `response.completed` | `response.status` 확인 후 최종 텍스트 추출 |
| `response.incomplete` | `incomplete_details.reason` 기록 |
| `response.failed` | `response.error`의 code와 message 기록 |
| `error` | `error` 상태로 처리 |

- 그 외 이벤트(reasoning 포함)는 개수만 집계한다.
- SDK 7.80.0은 기본적으로 SSE `event: error`를 `APIError` 예외로 던진다. 이 경우에도 `error` 상태가 되지만 해당 이벤트는 Event Count에 포함되지 않는다.
- SDK는 Streaming 이벤트의 `response`에 `output_text` 편의 속성을 추가하지 않으므로 `response.output`의 `output_text` 콘텐츠를 순서대로 이어 붙인다.
- `reasoning` item은 건너뛴다. refusal 등 지원하지 않는 출력이나 순서가 뒤섞인 텍스트 부분은 구현 한계로 보고 `error` 처리한다.
- `consumeStream()` 하나를 실제 API와 Mock이 함께 사용한다.

### 기존 모듈 재사용

- `token-cost.ts`: `normalizeUsage`, `calculateEstimatedCost`, `createSessionCostAccumulator`를 사용한다. 가격이 없는 모델도 usage는 출력하고, 요청당 비용은 한 번만 누적한다. 확인할 수 없는 비용이 있으면 Session Estimated Cost가 확인 가능한 비용의 합계임을 표시한다. 예상 비용은 학습용 가격 기준이며 실제 청구액과 다를 수 있다.
- `conversation-memory.ts`: `canSaveAssistantMessage()`를 통과한 응답만 `addTurn()`으로 저장한다. 조건은 `completed` 상태, `completed === true`, 비어 있지 않은 `finalText`, 두 텍스트의 정확한 일치다. 기존 Memory가 공백뿐인 문자열을 거부하므로 이런 최종 응답도 빈 응답으로 본다.

### API 실행 가드

- `--api`는 API 실습, `--local`은 D와 E만 실행한다. 둘을 함께 주면 오류로 종료하고, 옵션이 없으면 실행 방법만 안내한다.
- 요청 함수와 Client 생성 함수 안에서도 `--api` 여부를 다시 확인한다.
- Day 04와 같은 `isDirectExecution()` 방식으로, 모듈을 import하는 것만으로는 실행되지 않는다.

## 4. 실습

API 실습은 `main()`에서 한 번에 하나만 활성화하고 `npm.cmd run day05`로 실행한다. 기본값은 A-1이다.

```ts
await experimentNonStreaming();

// await experimentStreaming();
// await experimentDeltaAccumulation();
// await experimentStreamingCancellation();
```

### Experiment A-1 — Non-Streaming

- 함수: `experimentNonStreaming` (기본 활성화)
- 목적: 전체 응답을 한 번에 받는 방식을 관찰한다.
- 관찰: 응답, 모델, 상태, incomplete reason, Total Latency, 문자열 길이, usage, 예상 비용
- 확인: First Text Latency는 `N/A`이며 `Completed`는 `response.status`로 판단한다.

### Experiment A-2 — Streaming

- 함수: `experimentStreaming`
- 목적: A-1과 같은 조건에서 `stream: true`만 바꿔 실시간 출력을 관찰한다.
- 관찰: 시간 지표, Delta 수, Event 수, 이벤트 유형별 횟수, 내부 상태와 API 상태, usage, 예상 비용
- 확인: 정상 완료는 `response.completed`와 `response.status === "completed"`로 판단한다.
- 두 실습은 별개의 요청이므로 답변, 토큰, 시간이 달라질 수 있다. 한 번의 결과로 Streaming이 생성 속도를 높인다고 결론 내리지 않는다.

### Experiment B — Delta Accumulation

- 함수: `experimentDeltaAccumulation`
- 목적: 누적 텍스트와 최종 응답 텍스트가 정확히 같은지 확인한다.
- 관찰: 두 텍스트와 길이, Exact Match, Delta 수와 Output Token 수, 저장 전후 Memory 개수
- 확인: trim 없이 비교하고 최종 응답이 없으면 `unavailable`이다. 검증을 통과할 때만 새 `ConversationMemory`에 저장한다. 일치는 누적 로직의 검증이며 내용의 사실 여부와는 무관하다.

### Experiment C — Streaming Cancellation

- 함수: `experimentStreamingCancellation`
- 목적: `AbortController` 취소와 부분 응답 보존을 관찰한다.
- 관찰: 취소 요청 여부와 시점, 실제 종료 방식, 부분 응답, usage 유무
- 확인: 비어 있지 않은 Delta 5회에서 자동 취소한다. 5회는 실습용 기준이다. 그 전에 끝나면 취소가 발생하지 않았다고 출력하고, 자동 재요청은 하지 않는다.

### Experiment D — Mock Streaming

- 함수: `experimentMockStreaming`, 실행: `npm.cmd run day05:local`
- 목적: async generator로 정상, 오류, 불완전, 연결 중단, 취소를 재현한다.
- 관찰 및 확인: 각 상황의 상태, 보존된 텍스트, 저장 가능 여부를 assertion으로 검사한다. 지연 시간은 시연용이다.

### Experiment E — Local Validation

- 함수: `experimentLocalValidation`, 실행: `npm.cmd run day05:local`
- 목적: `node:assert/strict`로 누적, 상태 전이, 시간, 이벤트 집계, Memory, 비용, 내부 상태 보호, 실행 가드를 검증한다.
- 확인: 실패하면 원인과 기대값, 실제값을 출력하고 `process.exitCode`를 1로 설정한다.

## 5. 실습 결과 및 분석

실제 API 실습은 실행하지 않았다. 결과는 사용자가 실행한 뒤 기록한다.

| 실험 | 실행 함수 | 실행/측정 결과 |
| --- | --- | --- |
| A-1 Non-Streaming | `experimentNonStreaming` | 사용자 실행 후 기록 |
| A-2 Streaming | `experimentStreaming` | 사용자 실행 후 기록 |
| B Delta Accumulation | `experimentDeltaAccumulation` | 사용자 실행 후 기록 |
| C Streaming Cancellation | `experimentStreamingCancellation` | 사용자 실행 후 기록 |

로컬 검증 기록 (`npm.cmd run day05:local`):

| 실험 | Status | Text Delta Count | Event Count | Exact Match | Can Save | 결과 |
| --- | --- | ---: | ---: | --- | --- | --- |
| D-1 | completed | 5 | 9 | true | true | passed |
| D-2 | error | 2 | 4 | unavailable | false | passed |
| D-3 | incomplete (`max_output_tokens`) | 2 | 5 | unavailable | false | passed |
| D-4 | interrupted | 2 | 4 | unavailable | false | passed |
| D-5 | cancelled | 2 | 4 | unavailable | false | passed |

- D-1 누적 결과: `React는 JavaScript 라이브러리입니다.`
- D-2 오류 메시지: `Error: Mock network error`. D-5는 취소 이후의 Delta 2개를 처리하지 않았다.
- Experiment E: 8개 검증 항목 모두 passed, Overall Validation: passed.
- Mock usage의 예상 비용 `$0.000214` 검증을 통과했으며 실제 API Session 비용에는 포함하지 않았다.
- TypeScript Typecheck: `npm.cmd run typecheck` 통과.
- API Calls: 0, API Cost: `$0`.
- Day 05 학습 완료 여부: ChatGPT의 실험 결과 분석 및 평가 전까지 판단하지 않음.

## 6. 실무 적용

- AI 채팅 인터페이스: 연결 중, 생성 중, 완료, 오류 상태를 화면에 구분해 보여준다.
- 실시간 AI 답변 출력: Delta를 이어 붙이고, 잦은 갱신은 묶어서 렌더링하거나 스크롤 위치를 관리한다.
- 사용자 취소 기능: 중지 버튼을 `AbortController`에 연결하고 연결이 끊기면 서버 쪽 요청도 정리한다.
- AI Agent 진행 상태 표시: 텍스트 외의 이벤트로 현재 단계를 알릴 수 있다.
- 부분 응답과 오류 상태 관리: 받은 텍스트는 남기되 중단되었다는 사실과 재시도 방법을 함께 제공한다.
- Conversation Memory 저장 정책: 이 실습은 정상 응답만 저장한다. 실제 서비스는 부분 응답을 별도 상태로 저장할 수도 있다.
- 백엔드와 프론트엔드 연결: API Key는 백엔드에 두고, 백엔드가 SSE나 스트림 응답으로 전달하면 프론트엔드는 `fetch`와 `ReadableStream` 등으로 읽는다. 프록시 버퍼링과 타임아웃도 확인해야 한다.

## 7. 핵심 요약

- Streaming의 핵심은 생성 중인 데이터를 먼저 전달해 체감 응답 속도를 개선하는 것이다. 모델 생성 속도 자체를 높이는 기능이 아니다.
- Streaming 이벤트 수와 Delta 수는 Token 수와 동일하지 않다.
- 연결 종료와 정상 완료는 구분해야 하며, 정상 완료는 완료 이벤트로 판단한다.
- 취소된 요청도 비용이 발생할 수 있다.
