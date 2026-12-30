# AI Engineering Learning Roadmap

## 프로젝트 목표

`ai-agent-lab`은 TypeScript 기반의 AI Engineering 학습 프로젝트다.

최종 목표는 LLM API를 단순 호출하는 수준을 넘어, 실제 서비스를 위한 AI 시스템과 AI Agent를 직접 설계·구현할 수 있는 역량을 갖추는 것이다.

- LLM의 동작 원리 이해
- API 통합 및 비용 관리
- Prompt Engineering과 Context Engineering
- RAG 및 검색 기반 지식 활용
- MCP와 Tool Calling
- Agent Planning 및 Execution
- 평가, 관측, 신뢰성, 비용 최적화
- 실제 서비스 형태의 Agent 구현

## 학습 진행 현황

| Day | 주제 | 주요 학습 내용 | 상태 |
|---|---|---|---|
| Day 01 | LLM Fundamentals | LLM, Transformer, Attention, Hallucination, Reasoning Token, 응답 완료 상태 | 완료 |
| Day 02 | Token & Context Window | Token, Context Window, Input/Output/Cached Token, 비용 계산 | 완료 |
| Day 03 | Prompt Engineering | Structured Prompt, Zero-shot, Few-shot, JSON 검증, Prompt Injection, Template | 완료 |
| Day 04 | Context Engineering & Conversation Memory | Stateless, History, Full History, Sliding Window, Summarization, Memory 관리 | 완료 |
| Day 05 | Streaming & Response Handling | Non-Streaming, Streaming, SSE Event, Delta, TTFT, Cancellation, Memory 연동 | 완료 |
| Day 06 | Model Comparison & Reliability | 모델 비교, Timeout/Deadline, Retry/Backoff, 오류 분류, Budget Guard, 공통 LLM Client | 코드 구현 및 로컬 검증 완료; 실제 API/학습 평가 대기 |

> Day 06 이후의 세부 주제와 순서는 학습 대화에서 기존 로드맵을 확인한 후 확정한다. 확인되지 않은 주제를 이미 확정된 커리큘럼처럼 취급하지 않는다.

## Day별 핵심 산출물

### Day 01 — LLM Fundamentals

- Transformer와 Attention의 기본 원리 이해
- Hallucination이 발생할 수 있는 이유 이해
- Reasoning Token과 Output Token 구분
- 응답 완료 상태와 출력 제한 이해

### Day 02 — Token & Context Window

- 문자열 길이와 Token 수가 다르다는 점 이해
- 언어 및 코드에 따른 Token 사용량 비교
- Context Window 이해
- Input, Cached Input, Output Token 비용 계산
- `src/utils/token-cost.ts` 구현

### Day 03 — Prompt Engineering

- Basic Prompt와 Structured Prompt 비교
- Zero-shot과 Few-shot 비교
- 자연어 출력과 JSON 출력 제어
- JSON Parsing, Schema Validation, Content Validation
- Prompt Injection 대응 개념과 Prompt Template 실습

### Day 04 — Context Engineering & Conversation Memory

- Stateless와 Conversation History 비교
- Full History와 Sliding Window 비교
- Conversation Summarization
- Summary + Recent History
- `src/utils/conversation-memory.ts` 구현
- 메모리 관리와 Context 비용의 균형 확인

### Day 05 — Streaming & Response Handling

- Non-Streaming과 Streaming 비교
- SSE Event와 Text Delta 이해
- Async Iterator 기반 이벤트 처리
- Delta Accumulation
- TTFT 및 전체 응답 시간 측정
- AbortController 기반 취소
- 완료된 응답만 Conversation Memory에 저장
- `src/utils/streaming-response.ts` 구현

## 이후 확장 영역

아래는 장기 목표를 구성하는 학습 영역이다. 실제 진행 순서는 선수 개념과 실습 결과에 따라 조정한다.

1. Structured Output 및 안정적인 데이터 계약
2. Tool Calling / Function Calling
3. Embedding 및 Semantic Search
4. RAG 파이프라인
5. Vector Database
6. MCP Server / Client
7. Agent Planning 및 Execution
8. 상태 관리와 장기 메모리
9. Multi-Agent 협업
10. Agent Evaluation 및 테스트
11. Observability, 비용·성능 최적화
12. 실제 서비스 형태의 AI Agent 프로젝트

## 학습 완료 기준

각 Day는 다음 조건을 확인한 뒤 완료로 처리한다.

- 핵심 개념 학습
- 사전 평가 및 오답 보완
- 실습 코드 구현
- TypeScript 타입 검사 통과
- API 없는 로컬 검증 통과
- 사용자가 실행한 실제 API 실험 결과 분석
- 주요 개념 이해도 평가
- Notion 정리 문서 작성

코드 구현만 완료된 상태와 학습까지 완료된 상태를 구분한다.
