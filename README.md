# ai-agent-lab

TypeScript와 OpenAI API로 AI Engineering / AI Agent 구현을 단계적으로 학습하는 프로젝트다.

## LLM Client v1.0

Day 07에서 Day 01~06 기능을 하나의 Client로 통합했다.

- `src/utils/llm-client.ts`: 요청 검증, Timeout/Deadline, Retry, Budget Guard, Non-streaming/Streaming Transport
- `src/utils/unified-llm-client.ts`: Prompt/History 구성, Memory Commit, 세션 Usage, `chat()` / `stream()`
- `src/utils/token-cost.ts`, `conversation-memory.ts`, `streaming-response.ts`: 기존 공통 모듈 재사용

```typescript
import { createUnifiedLLMClient } from "./src/utils/unified-llm-client.js";

const client = createUnifiedLLMClient({
  model: "gpt-6-luna",
  budgetUsd: 0.1,
  timeoutMs: 30_000,
  overallTimeoutMs: 60_000,
  maxRetries: 0,
  transport,
  streamingTransport,
});

const chat = await client.chat({
  instructions: "너는 시니어 개발자야.",
  input: "React를 설명해줘.",
});

const streamed = await client.stream({
  input: "이전 내용을 요약해줘.",
  onDelta: (delta) => process.stdout.write(delta),
});
```

로컬 검증과 실제 API 실행은 분리되어 있다.

```bash
npm run typecheck
npm run day07:local
```

실제 API 통합 실험은 사용자가 직접 실행한다.

```bash
npm run day07
```

자세한 정책과 실험 설명은 `src/day07/README.md`를 본다. 예상 비용은 학습용 가격표 기반 추정이며 실제 청구액과 다를 수 있다.
