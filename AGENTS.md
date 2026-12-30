# AGENTS.md

## 프로젝트 개요

이 저장소는 `ai-agent-lab`이며, TypeScript와 OpenAI API를 사용해 AI Engineering 및 AI Agent 구현 역량을 단계적으로 학습하는 프로젝트다.

학습의 최종 목표는 LLM API 호출에 그치지 않고, Context Engineering, RAG, MCP, Tool Calling, Agent Planning/Execution, 평가·관측·비용 최적화까지 직접 설계하고 구현하는 것이다.

## 공통 개발 원칙

1. 작업 전 기존 디렉터리 구조, `package.json`, 관련 Day의 코드와 README를 먼저 확인한다.
2. 기존 구현과 규칙을 우선 재사용한다. 특히 다음 공통 유틸리티를 먼저 검토한다.
   - `src/utils/token-cost.ts`
   - `src/utils/conversation-memory.ts`
   - `src/utils/streaming-response.ts`
3. 기존 Day의 코드는 학습 범위에 직접 필요하지 않다면 수정하지 않는다.
4. 실험은 독립 함수로 분리하고, 공통 로직은 적절히 재사용한다.
5. TypeScript 타입 안정성을 확보하고 `any`, 불필요한 추상화, 불필요한 의존성 추가를 지양한다.
6. 입력 검증, 실패, 중단, 불완전 응답 등 예외 상황을 명시적으로 처리한다.
7. API 응답의 HTTP 성공 여부와 모델 응답의 완료 상태를 구분한다.
8. 실제 API Usage가 없으면 비용을 `0`으로 간주하지 말고 `unavailable`로 표시한다.
9. README에는 학습 목표, 개념, 실행 방법, 실험별 결과 기록 방법, 검증 결과와 한계를 작성한다.
10. 변경 범위를 최소화하고 작업 후 `git diff`로 의도하지 않은 변경이 없는지 확인한다.

## API 호출 및 비용 안전 정책 — 필수

**Cursor 작업 중 실제 OpenAI API를 호출하지 않는다.**

Cursor가 수행할 수 있는 작업:
- 코드 작성 및 수정
- 정적 분석과 타입 검사
- API 호출 없는 로컬 테스트
- Mock 기반 실험 및 검증
- README와 문서 작성

Cursor가 수행하면 안 되는 작업:
- 실제 OpenAI API 요청
- API Key를 이용한 호출 또는 비용 발생
- 사용자가 요청하지 않은 외부 API 호출
- Git commit 또는 push

실제 API 실험은 사용자가 직접 실행하고 승인한다. 코드 작성 및 검증 과정에서는 API를 호출하지 않는 테스트 경로만 사용한다.

### 실행 스크립트 규칙

각 Day는 가능한 한 다음과 같이 API 실행과 로컬 검증을 분리한다.

- `npm.cmd run dayXX`: 사용자가 명시적으로 API 실험을 실행하는 경로
- `npm.cmd run dayXX:local`: API 호출이 전혀 없는 로컬 검증 경로
- `npm.cmd run typecheck`: 타입 검사

Windows PowerShell에서 실행할 수 있도록 `npm.cmd` 사용 예시를 README에 제공한다.

API 실행 가드는 다음 조건을 만족해야 한다.

- 명시적으로 `--api`가 전달된 경우에만 API 요청을 허용한다.
- 인자 누락, 충돌, 잘못된 인자는 API 요청 전에 차단한다.
- 요청 함수와 API Client 생성 경로에서도 실행 권한을 확인한다.
- 로컬 검증에서는 API Client를 생성하거나 네트워크 요청을 보내지 않는다.
- `--local` 실행 경로가 PowerShell/npm 인자 전달 방식에 의존해 실수로 API를 호출하지 않도록 검증한다.
- 로컬 검증에서 API Calls `0`, API Cost `$0`을 확인한다.

API Key, 환경변수 전체, 비밀 값 또는 민감한 설정을 로그로 출력하지 않는다.

## 실험 구현 원칙

- 실험별 함수를 분리한다.
- 기본 실행 실험은 하나만 활성화한다.
- 사용자가 주석을 변경해 직접 실험을 선택할 수 있도록 기존 프로젝트 패턴을 유지한다.
- 실험 간 비교에서는 입력, 모델, 설정 등 통제 조건과 달라진 조건을 명확히 기록한다.
- 단일 실행 결과만으로 성능 향상이나 일반적인 경향을 단정하지 않는다.
- Token, Event, Delta, Character 등 서로 다른 단위를 혼동하지 않는다.
- 예상 비용은 프로젝트의 학습용 가격 설정에 기반한 추정치임을 명시한다. 실제 청구액과 구분한다.
- 취소된 요청에서 Usage가 없으면 비용을 무료 또는 0으로 단정하지 않는다.

## 기존 학습 구조

```text
src/
  day01/
  day02/
  day03/
  day04/
  day05/
  utils/
    token-cost.ts
    conversation-memory.ts
    streaming-response.ts
```

새 Day를 추가할 때는 기존 구조와 명명 규칙을 우선 따른다. 새 공통 유틸리티는 여러 실험에서 재사용할 명확한 이유가 있을 때만 추가한다.

## 완료 보고 형식

작업 완료 시 다음을 보고한다.

1. 생성·수정 파일
2. 구현한 실험과 함수
3. 로컬 검증 및 타입 검사 결과
4. 실제 API 호출 횟수와 비용 — Cursor 작업 중에는 항상 0회 / $0
5. 실행 방법
6. 미검증 사항과 한계
7. 사용자가 다음으로 수행할 작업

실제 API 실험 결과를 실행하지 않았다면 성공했다고 표현하지 않는다.
