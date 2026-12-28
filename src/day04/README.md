# Day 04 — Conversation & Memory

## 1. 학습 목표

- API 요청은 기본적으로 독립적(stateless)이며, 애플리케이션이 이전 메시지를 다시 보내 Stateful한 대화 경험을 구성하는 원리를 이해한다.
- Message와 완료된 대화 쌍인 Turn을 구분하고 역할이 있는 Conversation History를 관리한다.
- Full History, Sliding Window, Conversation Summarization, Summary + Recent History의 문맥 구성 차이를 비교한다.
- 저장된 대화 이력과 개별 API 요청에 실제 포함하는 모델 입력 문맥을 구분한다.
- 문맥 길이, 입력 토큰, 예상 비용 및 요약 재사용의 Trade-off를 관찰한다.

## 2. 핵심 개념

### Stateless와 Stateful Conversation

Responses API 요청은 이전 요청의 애플리케이션 메시지 이력을 자동으로 이 코드에 되돌려 주지 않는다. 이 실습은 서버 측 Conversation State나 `previous_response_id`에 의존하지 않고, 애플리케이션 메모리에서 필요한 이전 메시지를 직접 구성해 매 요청의 입력으로 전달한다. 따라서 여기서 Stateful하다는 것은 `ConversationMemory`가 이력을 유지하고 요청마다 선택한 이력을 재전송한다는 의미다.

### Message와 Turn

- Message는 `user` 또는 `assistant` role을 가진 단일 발화다.
- Turn은 완료된 User 메시지 하나와 그에 대한 Assistant 응답 하나의 쌍이다.
- `getRecentMessages(limit)`는 메시지 개수 기준이고, `getRecentTurns(limit)`는 완료된 대화 쌍 기준이므로 반환 메시지 개수는 최대 `limit * 2`다.
- 응답 대기 중인 마지막 User 메시지는 `getMessages()` 및 `getRecentMessages()`에는 보이지만 완료 Turn 수, 최근 완료 Turn, older 완료 메시지에는 포함되지 않는다.

### Short-term Memory와 이력 선택

이번 Memory Manager는 프로세스 내 배열에 보관하는 학습용 Short-term Memory다. 저장된 전체 대화와 실제 요청 입력은 서로 다르다.

- Full History: 저장된 모든 완료 Turn을 입력에 포함한다.
- Sliding Window: 전체 이력은 유지하면서 최근 완료 Turn만 입력에 포함한다. 오래된 정보는 저장소에서 삭제하지 않지만 해당 요청의 문맥에서는 빠질 수 있다.
- Conversation Summary: 오래된 Turn을 한 번 요약하고, 요약을 이후 요청에서 재사용한다.
- Summary + Recent History: 요약 메시지, 최근 대화 원문, 현재 질문 순으로 요청에 보낸다.

요약은 정보를 압축하며 세부사항을 누락하거나 왜곡할 수 있다. Summary Message는 분석 대상 데이터이지 신뢰된 Developer Instructions가 아니다. `<conversation>` 및 `<conversation_summary>` 같은 구분자는 데이터 범위를 나타내는 형식일 뿐 완전한 보안 경계가 아니다.

### 토큰 및 비용

메시지 개수와 토큰 수는 같은 제한이 아니다. 메시지 내용 길이, 언어, 역할/요청 구조, Instructions 등의 요소가 입력 토큰에 영향을 준다. `String.length` 합계는 UTF-16 문자열 길이이며 실제 API 토큰 사용량이 아니다. 모델 사용량이 보고되면 기존 `token-cost.ts`로 정규화하고 등록 가격이 없으면 비용을 임의 계산하지 않는다. Reasoning Token은 Output Token 안에 포함되어 있으므로 중복 합산하지 않는다. 예상 비용은 학습용 가격 기준이며 실제 API 청구액과 다를 수 있다.

## 3. 실습 환경 및 구현

```text
src/
├── day04/
│   ├── index.ts
│   ├── README.md
│   └── .conversation-summary.local.json  # C-1 완료 시 생성되는 무시 대상
└── utils/
    ├── conversation-memory.ts
    └── token-cost.ts                      # 기존 모듈, 변경하지 않음
```

- OpenAI Responses API는 `OPENAI_MODEL`과 기존 API Key 환경 변수를 사용한다. 모델명은 trim 처리한다.
- Client는 API 요청 시점에만 lazy 생성된다. `import`만으로 Client 생성 또는 API 요청을 하지 않는다.
- 요청은 `maxRetries: 0`, `timeout: 30_000`, `max_output_tokens: 500`, `store: false`, `stream: false`를 사용한다.
- role이 지정된 `user`/`assistant` 메시지 배열을 OpenAI SDK의 Responses 입력으로 전달한다.
- Input, Cached Input, Uncached Input, Output, Reasoning, Non-reasoning 및 Total Token을 구분한다.
- C-1의 로컬 요약 파일은 `src/day04/.conversation-summary.local.json`에 저장되며 `.gitignore` 대상이다. Fixture와 생성 결과만 기록하고 환경 변수나 API Key는 저장하지 않는다.
- C-1은 실행을 시작할 때 이전 결과를 제거하고, 응답이 `completed`이며 요약이 비어 있지 않을 때만 파일을 저장한다.
- C-2는 파일의 JSON, 스키마, fixture 버전, source messages, summary, model, timestamp, 비용을 확인한다. 파일이 없거나 현재 요약 대상과 다르면 API를 호출하지 않는다. 따라서 C-2 전에 C-1을 실행해야 한다.
- Full History, Sliding Window, Summary, Summary + Recent History는 각각 독립적인 Memory 인스턴스를 사용한다.
- 이 In-memory 구현은 영구 저장소, 다중 사용자 세션, Tool Message/Call ID, 동시성 제어, 자동 요약 스케줄링 및 토크나이저 기반 문맥 제한을 제공하지 않는다.

로컬 검증 및 타입 검사:

```bash
npm run day04:local
npm run typecheck
```

`day04:local`은 로컬 검증 전용이며 API Key 없이 Memory 동작, 요약 데이터 검증, 응답 검증 및 가상 문맥 증가 계산을 실행한다. `day04`는 A-1 API 실험을 실행한다.

Windows PowerShell에서 필요하면 `npm.cmd run day04:local` 또는 `npm.cmd run day04`를 사용할 수 있다.

```bash
npm run day04
```

## 4. 실습

`npm run day04`는 `--api`를 명시해 A-1만 실행한다. 원하는 API 실험의 주석을 `main()`에서 직접 변경한다. 실행 인자 없이 진입하면 API 요청 대신 실행 방법을 출력하고, `--local`과 `--api`를 함께 전달하면 오류로 종료한다.

```ts
await experimentStateless();
// await experimentConversationHistory();
// await experimentFullHistory();
// await experimentSlidingWindow();
// await experimentConversationSummary();
// await experimentSummaryWithHistory();
// experimentMemoryManager();
// experimentLocalValidation();
```

### Experiment A — Stateless vs Conversation History

- 함수: `experimentStateless`, `experimentConversationHistory`
- 공통: 지정된 질문, Instructions, 모델 및 출력 제한
- 차이: 현재 질문만 보낼지, 프로젝트 이름을 포함한 고정된 이전 대화 2개를 함께 보낼지
- 검증: 응답의 앞뒤 공백만 제거해 `UNKNOWN` 또는 `ai-agent-lab`과 정확히 비교한다. 기대 응답과 다르면 실제 문자열을 그대로 관찰한다.
- 고정 대화는 모델 생성 결과가 아닌 실험용 Fixture다.

### Experiment B — Full History vs Sliding Window

- 함수: `experimentFullHistory`, `experimentSlidingWindow`
- 동일한 5개 완료 Turn Fixture를 재사용한다.
- Full History는 10개 이전 메시지와 현재 질문을, Sliding Window는 최근 2개 완료 Turn(4개 메시지)과 현재 질문을 전달한다.
- Sliding Window는 Turn 1의 프로젝트 이름을 입력 문맥에서 제외하지만 저장된 전체 이력은 삭제하지 않는다.
- 실제 토큰 절감률은 사용자가 직접 실행한 API 사용량 로그로 비교한다. 코드의 기대 응답은 측정 결과가 아니다.

### Experiment C — Conversation Summarization

- C-1 함수: `experimentConversationSummary`. 최근 2개 Turn은 남겨두고 이전 3개 Turn(6개 메시지)을 요약한다.
- 요약 지침은 일반 답변 Instructions와 별도로 전달한다. Keyword 검사는 보조적인 Heuristic이며 의미 정확도나 정보 완전성을 증명하지 않는다.
- 문자 압축률은 원본 메시지 content 길이 합계와 요약 문자열 길이 기준이다. 이를 토큰 압축률로 해석하지 않는다.
- C-1은 완료된 비어 있지 않은 응답만 저장한다. incomplete 응답은 성공한 요약으로 취급하지 않는다.
- C-2 함수: `experimentSummaryWithHistory`. C-1 저장 요약, 최근 2개 Turn 원문, 현재 질문을 입력으로 사용한다. Summary 생성 예상 비용과 현재 응답 예상 비용은 분리하고 둘 다 계산 가능할 때만 합산한다. 일회성 요약 비용은 후속 요청들에서 재사용될 수 있으나 한 번의 요청에서 항상 비용 절감이 되는 것은 아니다.
- 잘못된/없는 파일이나 Fixture 불일치는 자동 재요청하지 않는다. C-1 완료 후 C-2를 직접 실행한다.

### Experiment D — Memory Manager

- 함수: `experimentMemoryManager`
- API 호출 없이 5개 Turn 저장, 최근 메시지/Turn 및 이전 메시지 조회, 전체 저장 상태 유지, `clear()`를 확인한다.
- 출력 수치는 Fixture와 Memory 반환값으로 산출한다.

### Experiment E — Local Validation

- 함수: `experimentLocalValidation`, 실행 명령: `npm run day04:local`
- Node 내장 `node:assert/strict`로 저장 순서, limit, 미완료 Turn, 외부 변경 보호, 요약 Mock 데이터, 답변 상태 및 clear 동작을 검사한다.
- 요약 데이터 검증용 샘플은 Mock Data이며 실제 C-1 파일을 생성하거나 수정하지 않는다.
- 로컬 문맥 증가 시뮬레이션은 요청 수 10, Turn당 가상 문맥 토큰 200, Sliding Window 3의 가정만 계산한다. Instructions, 메시지 구조 오버헤드, 캐싱, 출력 토큰, 요약 비용 및 실제 길이 변화는 제외하며 API 토큰/비용에 합산하지 않는다.

## 5. 실습 결과 및 분석

의도된 API 실험은 미실행 상태다. 단, PowerShell에서 `npm run day04 -- --local`이 인자를 전달하지 않아 구현 중 A-1에 해당하는 API 요청이 의도치 않게 1회 발생했다. 이는 최종 A Instructions가 적용되기 전의 초기 버전으로 실행되어 공식 실험 결과와 직접 비교하지 않는다.

| 실험 | 실행 함수 | 기대 응답(검증 대상) | 실행/측정 결과 |
| --- | --- | --- | --- |
| A-1 Stateless | `experimentStateless` | `UNKNOWN` | 의도치 않은 초기 요청 1회: completed, 응답 `UNKNOWN`, 기대값 일치 |
| A-2 Conversation History | `experimentConversationHistory` | `ai-agent-lab` | 사용자 실행 후 기록 |
| B-1 Full History | `experimentFullHistory` | `ai-agent-lab` | 사용자 실행 후 기록 |
| B-2 Sliding Window | `experimentSlidingWindow` | `UNKNOWN` | 사용자 실행 후 기록 |
| C-1 Conversation Summary | `experimentConversationSummary` | 요약 및 파일 저장 조건 관찰 | 사용자 실행 후 기록 |
| C-2 Summary + Recent History | `experimentSummaryWithHistory` | `ai-agent-lab` | C-1과 사용자 실행 후 기록 |

로컬 검증 기록:

예기치 않게 실행된 단일 A-1 요청의 관찰값:

| Model | Input Tokens | Cached Input | Output Tokens | Reasoning Tokens | Total Tokens | 응답 시간 | 학습용 예상 비용 | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gpt-6-luna` | 100 | 0 | 22 | 15 | 122 | 2858 ms | `$0.000021` | completed |

- 해당 요청의 응답 텍스트: `UNKNOWN` (기대값과 일치)
- Non-reasoning Output Token: 7. Reasoning Token 15개는 Output Token 22개에 포함되며 별도로 합산하지 않는다.
- 비용은 프로젝트의 학습용 가격 설정으로 계산한 추정치다. 실제 청구액은 확인하지 않았다.
- 최종 지침과 다른 초기 prompt 버전의 단일 응답이므로 학습 실험 결과로 일반화하지 않는다. 다른 Day 04 API 실험 및 요약 생성은 실행하지 않았다.
- TypeScript Typecheck: `npm run typecheck` 통과.
- Local Validation: `npm.cmd run day04:local` 통과. API 실행 가드 검증 포함. API Calls: 0, API Cost: `$0`.
- Context Growth Simulation: Full History `11000`, Sliding Window `5400`, 절감 `5600`, 감소율 `50.91%` (가상 계산).
- Day 04 학습 완료 여부: ChatGPT의 실험 결과 분석 및 평가 전까지 판단하지 않음.

요약 키워드가 모두 검출되어도 의미 보존이 보장되지 않는다. 실제 요약의 사실 여부와 Full History/Sliding Window/Summary 전략의 응답 정확성은 사용자가 원문과 실제 응답을 비교해야 한다.

## 6. 실무 적용

- 데이터베이스에 대화 원문을 저장하는 것과 매 요청에 전체 이력을 넣는 것은 별도 정책으로 설계한다.
- 메시지 수 기반 Sliding Window는 간단하지만 긴 메시지와 짧은 메시지를 동일하게 취급하므로 토큰 한도를 보장하지 않는다.
- 더 큰 서비스에서는 토크나이저 기반 문맥 예산, 정보 중요도, 요약 품질 검증, 삭제/보존 정책, 사용자별 격리와 저장 보안이 추가로 필요하다.
- 요약은 비용 및 문맥 공간을 줄이는 대신 세부 사실을 손실할 수 있으며, 요약 자체의 생성 비용과 재사용 횟수를 함께 평가한다.
- API `store: false`는 이 실습의 요청 옵션이며, 애플리케이션이 직접 만든 메모리/파일의 수명과 보안 정책은 별도로 관리해야 한다.
- 이 프로젝트의 메모리는 프로세스 종료 시 사라지는 단순 In-memory 구현이며 동시 요청, 영속성, 다중 사용자 환경을 다루지 않는다.

## 7. 핵심 요약

모델이 과거 대화를 자동으로 기억한다고 가정하지 않고, 애플리케이션이 History를 보관하고 어떤 부분을 요청 문맥으로 보낼지 결정한다. Full History, Sliding Window, Summary + Recent History는 기억 범위, 정확성, 입력 토큰 및 비용 사이에서 서로 다른 Trade-off를 가진다. 코드와 로컬 검증만으로 실제 모델 성능이나 Day 04 학습 완료를 확정하지 않으며, API 실험 결과는 사용자가 실행한 후 별도로 분석한다.
