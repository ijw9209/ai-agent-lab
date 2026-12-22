import "dotenv/config";
import OpenAI from "openai";

const client = new OpenAI({
  maxRetries: 0,
  timeout: 30_000,
});

async function main() {
  const model = process.env.OPENAI_MODEL?.trim();

  if (!model) {
    throw new Error("OPENAI_MODEL is required");
  }

  console.log("Requested Model:", JSON.stringify(model));

  const startTime = performance.now();

  const response = await client.responses.create({
    model,
    instructions: "너는 시니어 소프트웨어 엔지니어야.",
    // instructions: "너는 초등학생에게 설명하는 선생님이야.",
    input: "React의 Virtual DOM을 3문장으로 설명해줘.",
    max_output_tokens: 100,
    store: false,
  });

  if (response.status === "incomplete") {
    console.warn("AI 응답이 완성되지 않았습니다.");
    console.warn("Reason:", response.incomplete_details?.reason);
  }

  const elapsed = performance.now() - startTime;

  console.log("=== AI Response ===");
  console.log(response.output_text);

  console.log("\n=== Metadata ===");
  console.log("Model:", response.model);
  console.log("Status:", response.status);
  console.log("Response Time:", elapsed.toFixed(0), "ms");

  console.log("\n=== Token Usage ===");
  console.log(response.usage);
}

main().catch(console.error);
