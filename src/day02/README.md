# Day 2 — Token, Context Window & Cost Management

## 1. 학습 주제

Tokenization, Context Window, Prompt Caching과 API 비용 계산을 학습한다.

## 2. 학습 목표

- 입력 유형별 토큰 사용량을 비교한다.
- Context Window와 입력 문맥 길이의 관계를 이해한다.
- Input, Cached Input, Output, Reasoning Token의 포함 관계를 구분한다.
- Prompt Caching의 개념과 비용 영향을 이해한다.
- 재사용 가능한 비용 계산 모듈을 구현한다.

## 3. 핵심 개념

### Tokenization

모델은 문자열 전체가 아니라 토큰 단위로 입력을 처리하고 출력을 생성한다. JavaScript의 `String.length`와 토큰 수는 서로 다른 값이며, `length`는 UTF-16 code unit 기준이라 실제 유니코드 문자 수와도 다를 수 있다.

API의 `input_tokens`에는 사용자 입력뿐 아니라 `instructions` 등 요청 문맥의 토큰이 포함될 수 있다. TypeScript 코드는 영어와 한국어 문장과 의미나 길이가 동일하지 않으므로 참고 비교 대상으로 해석한다.

### Context Window

Context Window는 한 요청에서 모델이 처리할 수 있는 입력과 출력 문맥의 한도다. 이번 실습에서는 한도를 실제로 초과시키지 않고, 문맥 길이 변화에 따른 토큰 사용량과 비용을 관찰한다. 단일 실행 결과만으로 문맥 길이와 응답 시간의 관계를 일반화하지 않는다.

### Token 포함 관계

- Cached Input Token은 전체 Input Token에 포함된다.
- Uncached Input Token은 `Input Token - Cached Input Token`이다.
- Reasoning Token은 전체 Output Token에 포함된다.
- Non-reasoning Token은 `Output Token - Reasoning Token`이다.
- Total Token은 `Input Token + Output Token`이며, Cached 또는 Reasoning Token을 다시 더하지 않는다.

### Prompt Caching

반복되는 입력 문맥이 캐시로 재사용되면 Cached Input Token으로 집계될 수 있다. 실제 캐시 적용 여부와 가격은 모델 및 API 정책에 따라 달라지므로, 이 프로젝트의 가격은 학습용 기준값으로만 사용한다.

## 4. 구현 파일

```text
src/
├── day01/
│   ├── index.ts
│   └── README.md
├── day02/
│   ├── index.ts
│   └── README.md
├── utils/
│   └── token-cost.ts
└── models.ts
```

- `src/day02/index.ts`: A, B, C 실험을 독립적인 함수로 제공한다.
- `src/utils/token-cost.ts`: 토큰 정규화, 가격 계산, 누적 비용 계산을 제공한다.
- 모델명과 API Key는 환경 변수에서 읽으며 코드에 하드코딩하지 않는다.

## 5. 비용 계산 공식

가격 단위는 100만 토큰당 USD다.

```text
uncachedInputTokens = inputTokens - cachedTokens
nonReasoningTokens = outputTokens - reasoningTokens
totalTokens = inputTokens + outputTokens

inputCost = uncachedInputTokens × inputPrice / 1,000,000
cachedInputCost = cachedTokens × cachedInputPrice / 1,000,000
outputCost = outputTokens × outputPrice / 1,000,000
totalCost = inputCost + cachedInputCost + outputCost
```

현재 등록된 `gpt-6-luna` 가격은 `input: 0.1`, `cachedInput: 0.01`, `output: 0.5`인 학습용 기준값이다. 최신 공식 가격으로 검증된 값이 아니며, 예상 비용과 실제 청구액은 구분해야 한다. usage가 없거나 미등록 모델이면 비용을 0으로 처리하지 않고 계산 불가 상태로 표시한다.

## 6. 실행 방법

```bash
npm run day02
npm run typecheck
```

`npm run day02`는 실제 OpenAI API를 호출한다. 실행 전 기존 `.env`의 `OPENAI_MODEL`과 API Key 설정을 사용한다. 이번 작업에서는 API를 호출하지 않았다.

## 7. 실험별 주석 및 파라미터 변경 방법

`src/day02/index.ts`의 `main`에서 기본적으로 Experiment A-1만 활성화되어 있다.

```ts
await experimentEnglish();

// await experimentKorean();
// await experimentCode();
// await experimentShortContext();
// await experimentLongContext();
// experimentCostCalculation();
```

학습자가 원하는 실험의 주석을 해제하고 나머지는 주석 상태로 유지한다. CLI 메뉴나 자동 일괄 실행은 제공하지 않는다.

| 실험 | 직접 변경할 부분 | 관찰할 내용 |
| --- | --- | --- |
| A-1 영어 | `input`, `instructions`, `maxOutputTokens` | 문자열 길이, Input/Output Token, 비용 |
| A-2 한국어 | `input` | 영어와 토큰 수의 차이 |
| A-3 TypeScript | 코드 문자열 | 코드 입력의 토큰화 특성 |
| B-1 짧은 문맥 | 동일한 React 설명의 `repeatCount = 1` | 기준 문맥의 사용량과 응답 시간 |
| B-2 긴 문맥 | 동일한 React 설명의 `repeatCount = 20` | 반복 횟수 증가에 따른 사용량과 비용 |
| C 비용 계산 | `mockUsage`, 잘못된 값 | API 없이 비용 공식과 검증 로직 |

누적 비용은 실제 API 응답에서 계산된 성공적인 비용만 집계한다. Experiment C의 Mock 비용은 검증용이므로 세션 누적 비용에 포함하지 않는다. 프로그램을 종료하고 다시 실행하면 누적 비용은 초기화되며, 파일이나 데이터베이스에 영구 저장하지 않는다.

## 8. 실험 결과 기록

실제 API 실험 전이므로 결과는 기록하지 않았다.

| 실험 | Input Tokens | Cached Input | Output Tokens | Reasoning Tokens | Total Tokens | 응답 시간 | 예상 비용 | 상태 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A-1 영어 | - | - | - | - | - | - | - | 미실행 |
| A-2 한국어 | - | - | - | - | - | - | - | 미실행 |
| A-3 TypeScript | - | - | - | - | - | - | - | 미실행 |
| B-1 짧은 문맥 | - | - | - | - | - | - | - | 미실행 |
| B-2 긴 문맥 | - | - | - | - | - | - | - | 미실행 |

## 9. 검증 결과

- Experiment C 가상 usage 계산: 구현 완료
- 잘못된 토큰 값 검증: 구현 완료
- `total_tokens`와 `input_tokens + output_tokens` 일치 여부 검증
- usage 누락 및 미등록 모델: 계산 불가 상태 처리
- Mock 비용의 실제 세션 누적 제외
- API 호출 실험: 미실행
- Day 2 학습 완료 여부: 아직 평가 전

## 10. 비용 및 보안 주의 사항

- 실제 API 호출은 학습자가 필요한 실험만 직접 실행한다.
- 기본 실행은 A-1 한 번이며, 전체 계획은 A 3회와 B 2회다.
- 전체 학습 API 예산은 `$5`다.
- API Key와 환경 변수는 코드, 로그, README에 노출하지 않는다.
- 이 모듈의 비용은 학습용 예상 비용이며 실제 청구액이 아니다.
- Day 1 코드와 학습 기록은 변경하지 않았다.
