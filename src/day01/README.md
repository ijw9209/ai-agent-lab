# Day 1 — LLM Fundamentals

## 1. 학습 주제

LLM의 기본 동작 원리와 OpenAI Responses API의 기본 사용법을 학습한다.

## 2. 학습 목표

- Autoregressive Generation, Transformer, Attention의 역할을 이해한다.
- Reasoning과 Hallucination의 차이 및 한계를 이해한다.
- `instructions`, `input`, `max_output_tokens`를 사용해 Responses API를 호출한다.
- 응답 상태와 토큰 사용량을 확인한다.
- API Key를 환경 변수로 관리한다.

## 3. 핵심 개념

- LLM은 입력 문맥을 바탕으로 다음 토큰을 순차적으로 생성한다.
- Transformer의 Attention은 입력 토큰 사이의 관계를 계산한다.
- Reasoning 토큰은 모델의 내부 추론에 사용되며 출력 토큰 사용량에 포함된다.
- `response.status`와 `response.incomplete_details`로 응답 완료 여부를 확인할 수 있다.
- API Key와 모델명은 코드에 하드코딩하지 않고 환경 변수에서 읽는다.

## 4. 실습 요구사항

- OpenAI Responses API를 사용해 질문에 답변을 요청한다.
- 모델, 응답 상태, 응답 시간, 토큰 사용량을 출력한다.
- `OPENAI_MODEL`이 없으면 명확한 오류를 발생시킨다.
- API 응답이 `incomplete`인 경우 원인을 출력한다.

## 5. 구현 내용

- `src/day01/index.ts`
  - `dotenv/config`으로 환경 변수를 로드한다.
  - `OPENAI_MODEL`을 읽어 Responses API를 호출한다.
  - 응답 텍스트, 모델, 상태, 응답 시간, 사용량을 출력한다.
  - 불완전한 응답의 원인을 출력한다.
- `src/models.ts`
  - OpenAI 모델 목록을 조회하고 모델 ID를 정렬해 출력한다.

## 6. 실행 방법

```bash
npm run day01
npm run models
npm run typecheck
```

`day01`과 `models`는 OpenAI API 호출이 발생하므로 실행 전 `.env`에 필요한 환경 변수가 설정되어 있어야 한다.

## 7. 실험 결과

Day 1 학습 중 다음 결과를 기록했다.

| 항목 | Experiment A | Experiment B | Experiment C |
| --- | ---: | ---: | ---: |
| Input Token | 38 | 38 | 38 |
| Output Token | 116 | 106 | 100 |
| Reasoning Token | 39 | 25 | 22 |
| Total Token | 154 | 144 | 138 |
| 응답 시간(ms) | 3265 | 2706 | 2316 |
| Status | completed | completed | incomplete |

- 총 사용 토큰: 436개
- 당시 단가 기준 예상 비용: `$0.0001724`
- 실제 청구액: 별도 확인 필요
- 이해도 테스트: 87.5점
- Reasoning Token 관련 오답 복습 완료

## 8. 트러블슈팅

- `OPENAI_MODEL is required`: `.env`에 `OPENAI_MODEL`을 설정해야 한다.
- API Key는 코드나 문서에 기록하지 않고 환경 변수로 관리한다.
- `incomplete` 응답은 `response.incomplete_details?.reason`으로 원인을 확인한다.

## 9. 학습 결과 및 추가 확인 사항

Day 1 학습을 완료했다. LLM의 생성 원리, Responses API의 기본 요청 구조, 응답 상태 및 토큰 사용량 확인 방법을 학습했다.

실제 비용은 API 제공자의 청구 내역으로 별도 확인해야 하며, Day 2에서는 토큰화와 문맥 길이 및 비용의 관계를 실험한다.
