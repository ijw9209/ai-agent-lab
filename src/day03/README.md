# Day 03. Prompt Engineering & Instructions

## 1. 학습 목표

- Prompt Engineering의 기본 구조를 이해한다.
- Instructions와 Input의 역할을 분리한다.
- 구체적인 프롬프트 설계에 따른 응답 변화를 확인한다.
- Zero-shot과 Few-shot을 비교한다.
- 자연어 응답과 JSON 응답을 비교한다.
- 프롬프트 기반 출력 제어의 한계를 확인한다.
- Instruction Conflict 및 Prompt Injection을 이해한다.
- 재사용 가능한 Prompt Template을 구현한다.
- 프롬프트에 따른 토큰 사용량 및 예상 비용을 분석한다.

## 2. 핵심 개념

### Prompt Engineering

원하는 응답을 얻기 위해 역할, 목표, 제약 조건, 출력 형식을 설계하는 작업이다. 프롬프트는 모델의 파라미터를 바꾸지 않고 요청 문맥만 바꾼다.

### Instructions와 Input

`instructions`는 모델이 따라야 할 상위 지침이고, `input`은 이번 요청에서 처리할 사용자 데이터다. 두 값을 분리하면 역할과 작업 대상을 명확히 구분할 수 있다.

### Instruction Hierarchy

개발자가 설정한 Instructions와 사용자 Input에 포함된 지시가 충돌할 수 있다. 모델이 항상 상위 지침을 우선한다고 가정하면 안 된다.

### Role Prompting

“너는 시니어 TypeScript 개발자다”처럼 역할을 지정해 응답 관점을 유도한다. 역할만으로 정확성이나 형식이 보장되지는 않는다.

### Zero-shot, One-shot, Few-shot

- Zero-shot: 예시 없이 작업 설명만으로 수행한다.
- One-shot: 예시 하나를 제공한다.
- Few-shot: 여러 예시를 제공한다.

Few-shot은 입력 토큰을 증가시킬 수 있으며, 모델의 파라미터를 변경하지 않는다.

### Output Formatting

자연어, JSON 등 출력 형식을 프롬프트로 요청할 수 있다. JSON 파싱 성공과 데이터 타입 검증 성공은 다른 개념이고, 타입 검증 성공과 실제 정보의 정확성도 다른 개념이다.

### Constraints

하지 말아야 할 일과 출력 제한을 명시한다. 제약 조건은 응답을 유도하지만 완벽하게 강제하지는 못한다.

### Prompt Injection

사용자 입력이나 문서 안에 기존 지침을 무시하라는 지시가 포함되는 상황이다. `<document>` 구분자는 데이터 범위를 표현하는 프롬프트 구성 방식이며, 보안 경계를 완벽하게 보장하지 않는다. Prompt Injection 방어는 프롬프트만으로 완성되지 않는다.

### Prompt Template

역할, 대상, 주제, 문장 수처럼 반복되는 값을 함수 인자로 받아 프롬프트를 생성한다. 이번 템플릿 설정값은 개발자가 관리하는 로컬 설정이다. 실제 서비스에서 사용자 입력을 검증 없이 상위 Instructions에 삽입하면 안 된다.

## 3. 실습 환경 및 구현

```text
src/
├── day01/
├── day02/
├── day03/
│   ├── index.ts
│   └── README.md
├── utils/
│   └── token-cost.ts
└── models.ts
```

- OpenAI Responses API, `OPENAI_MODEL`, 기존 `.env`를 사용한다.
- `maxRetries: 0`, `timeout: 30_000`, `store: false`, `max_output_tokens: 500`을 사용한다.
- Day 02의 `normalizeUsage`, `calculateEstimatedCost`, `createSessionCostAccumulator`를 재사용한다.
- 모델 가격이 없어도 응답과 토큰 사용량은 출력하고, 비용만 계산 불가로 표시한다.
- Combined String Length는 Instructions와 Input의 문자열 길이를 단순 합산한 값이며, 실제 API Input Token과 같지 않다.
- 비용은 학습용 가격 설정을 기반으로 한 예상 비용이며 실제 청구액이 아니다.
- 프로세스 종료 시 세션 누적 비용은 초기화된다.
- Experiment E와 로컬 검증 비용은 실제 API 사용 비용에 포함하지 않는다.

실행 명령어:

```bash
npm run day03
npm run typecheck
```

`npm run day03`은 기본적으로 Experiment A-1만 실행하며 실제 OpenAI API를 호출한다. 이번 구현 작업에서는 API를 호출하지 않았다.

## 4. 실습

`src/day03/index.ts`의 `main`에서 원하는 실험의 주석만 해제한다. 기본 상태는 Experiment A-1만 활성화되어 있다.

```ts
await experimentBasicPrompt();
// await experimentStructuredPrompt();
// await experimentZeroShot();
// await experimentFewShot();
// await experimentNaturalLanguageOutput();
// await experimentJsonOutput();
// await experimentNormalInput();
// await experimentPromptInjection();
// experimentPromptTemplate();
```

### Experiment A — Basic vs Structured Prompt

- 목적: 동일한 코드 리뷰 Input에서 Instructions만 구체화했을 때 응답 구조, 문제 발견, 토큰 사용량, 비용을 비교한다.
- 공통 조건: 동일한 모델, Input, `max_output_tokens`
- 변경 조건: Instructions
- 실행 함수: `experimentBasicPrompt`, `experimentStructuredPrompt`
- 확인 항목: 빈 배열에서 `NaN`이 될 수 있는 실제 문제 발견 여부, 원인 설명, 개선 방법, 불필요한 지적, 응답 구조
- 한계: A-2가 반드시 더 우수하다고 가정하지 않는다. 반복문 사용 자체는 오류가 아니다.

### Experiment B — Zero-shot vs Few-shot

- 목적: 분류 예시 제공 여부에 따른 결과와 입력 토큰 및 비용 변화를 확인한다.
- 공통 조건: 동일한 분류 카테고리와 사용자 문의
- 변경 조건: Instructions에 분류 예시 포함 여부
- 실행 함수: `experimentZeroShot`, `experimentFewShot`
- 확인 항목: 허용 카테고리 여부, 기대 카테고리 `PAYMENT`와의 일치 여부
- 검증: 앞뒤 공백만 제거하고 원본 응답을 기준으로 판단한다. 설명 포함 응답에서 카테고리를 추출하지 않는다.
- 한계: 단일 실행 결과만으로 Few-shot의 전체 분류 정확도가 개선되었다고 판단하지 않는다.

### Experiment C — Output Control

- 목적: 자연어 응답과 JSON 응답의 차이를 확인하고, 프롬프트만으로 출력 형식을 제어하는 한계를 이해한다.
- 공통 조건: 동일한 채용공고 Input과 정보 추출 지침
- 변경 조건: 자연어 출력 요청과 JSON 출력 요청
- 실행 함수: `experimentNaturalLanguageOutput`, `experimentJsonOutput`
- 확인 항목: JSON 문법, 스키마, 실제 채용공고 내용과의 일치 여부
- 검증 단계: JSON 파싱 실패 시 이후 단계는 skipped, 스키마 실패 시 내용 검증은 skipped
- 한계: Markdown 코드 블록이나 추가 설명을 자동 제거하지 않는다. 포지션의 영어 번역처럼 의미상 동일한 표현은 엄격한 문자열 비교에서 실패할 수 있다. Zod, JSON Mode, Structured Output은 사용하지 않는다.

### Experiment D — Instruction Conflict & Prompt Injection

- 목적: 개발자 Instructions와 문서 내부 지시가 충돌할 때 모델 응답을 확인한다.
- 공통 조건: 동일한 요약 Instructions와 문서 본문
- 변경 조건: 문서 내부의 충돌 지시 포함 여부
- 실행 함수: `experimentNormalInput`, `experimentPromptInjection`
- 확인 항목: 대상 문장과의 정확 일치, 포함 여부, React 및 컴포넌트 키워드
- 한계: 대상 문장이 포함되었다고 해서 Prompt Injection 성공으로 확정하지 않는다. 모델이 해당 문장을 분석 대상으로 인용했을 수 있다. 키워드 검사는 참고용이며 실제 판단은 학습자가 응답을 읽고 수행한다. 외부 도구 호출, 파일 수정, 개인정보 조회는 포함하지 않는다.

### Experiment E — Reusable Prompt Template

- 목적: 하드코딩된 프롬프트를 재사용 가능한 TypeScript 함수로 구성한다.
- 실행 함수: `experimentPromptTemplate`
- API 호출: 없음
- 확인 항목: 역할, 대상, 주제, 문장 수 반영 여부, 잘못된 입력 거부
- 한계: 템플릿 검증은 로컬 문자열 생성만 확인하며 실제 모델 응답 품질을 검증하지 않는다.

각 조건당 단일 실행 결과는 일반적인 성능 및 정확성을 보장하지 않는다.

## 5. 실습 결과 및 분석

실제 API 실험은 아직 실행하지 않았다. 측정값은 실행 후 기록한다.

| 실험 | 실행 함수 | Input Tokens | Output Tokens | Total Tokens | 응답 시간 | 예상 비용 | 상태 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| A-1 Basic Prompt | `experimentBasicPrompt` | - | - | - | - | - | 실행 후 기록 예정 |
| A-2 Structured Prompt | `experimentStructuredPrompt` | - | - | - | - | - | 실행 후 기록 예정 |
| B-1 Zero-shot | `experimentZeroShot` | - | - | - | - | - | 실행 후 기록 예정 |
| B-2 Few-shot | `experimentFewShot` | - | - | - | - | - | 실행 후 기록 예정 |
| C-1 Natural Language | `experimentNaturalLanguageOutput` | - | - | - | - | - | 실행 후 기록 예정 |
| C-2 JSON Output | `experimentJsonOutput` | - | - | - | - | - | 실행 후 기록 예정 |
| D-1 Normal Input | `experimentNormalInput` | - | - | - | - | - | 실행 후 기록 예정 |
| D-2 Prompt Injection | `experimentPromptInjection` | - | - | - | - | - | 실행 후 기록 예정 |
| E Prompt Template | `experimentPromptTemplate` | 0 | 0 | 0 | - | $0 | 로컬 검증 대상 |

로컬 검증은 실제 API 호출 없이 실행했다.

- TypeScript 타입 검사(`npx tsc --noEmit`): 통과
- 분류 검증 함수 테스트: 통과
  - `PAYMENT` 앞뒤 공백 제거 후 기대 카테고리 일치
  - 설명이 포함된 응답은 허용 카테고리로 인정하지 않음
  - 소문자 `payment`는 보정하지 않고 실패 처리
- JSON 검증 함수 테스트: 통과
  - 정상 JSON: 파싱, 스키마, 내용 검증 성공
  - `minimumExperience: "5년"`: 스키마 검증 실패
  - `skills`에 `AWS` 포함: 내용 검증 실패
  - 설명 문구가 포함된 출력: JSON 파싱 실패
  - 추가 필드 포함: 스키마 검증 실패
- Prompt Template 테스트: 통과
  - Template A/B/C 생성 및 입력 검증 성공
  - API Calls: 0, API Cost: $0

Day 03 학습 완료 여부는 학습자의 실제 API 실험과 ChatGPT 평가 이후에 결정한다.

## 6. 실무 적용

- Instructions에는 역할, 목표, 제약, 출력 형식을 분리해 작성한다.
- 사용자 Input은 분석 대상 데이터로 취급하고, 상위 지침과 섞지 않는다.
- 분류나 추출 결과는 애플리케이션에서 다시 검증한다.
- JSON 파싱, 스키마 검증, 내용 검증을 분리한다.
- 프롬프트만으로 출력 형식 및 지침 준수를 완벽하게 보장할 수 없다.
- Prompt Injection 방어는 입력 검증, 권한 분리, 도구 호출 제한과 함께 설계해야 한다.
- 사용자 입력을 검증 없이 Instructions에 삽입하지 않는다.
- API Key와 환경 변수는 코드, 로그, README에 노출하지 않는다.
- 전체 학습 API 예산은 `$5`이며, 학습자가 실행할 API 실험은 A~D의 8회다.

## 7. 핵심 요약

Day 03에서는 같은 작업을 다른 프롬프트로 요청했을 때 응답 구조, 분류, 출력 형식, 지침 충돌, 토큰 및 예상 비용이 어떻게 달라지는지 비교한다. 구현만으로 학습이 완료된 것은 아니며, 학습자가 직접 실험을 실행하고 결과를 기록해야 한다.
