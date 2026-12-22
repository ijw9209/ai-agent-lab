import "dotenv/config";
import OpenAI from "openai";

const client = new OpenAI();

async function main() {
  const models = await client.models.list();

  const modelIds = models.data.map((model) => model.id).sort();

  console.log(modelIds.join("\n"));
}

main().catch(console.error);
