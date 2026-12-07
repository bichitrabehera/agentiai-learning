import "dotenv/config";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createAgent } from "langchain";
import { HumanMessage } from "@langchain/core/messages";
import { QdrantVectorStore } from "@langchain/qdrant";
import {
  GoogleGenerativeAIEmbeddings,
  ChatGoogleGenerativeAI,
} from "@langchain/google-genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "gemini-embedding-001",
  apiKey: process.env.GOOGLE_API_KEY,
});

const vectorDb = await QdrantVectorStore.fromExistingCollection(embeddings, {
  url: "http://localhost:6333",
  collectionName: "langchainjs-testing",
});

const query = "What is Rust?";

const search_result = await vectorDb.similaritySearch(query, 4);

const context = search_result.map((doc) => doc.pageContent).join("\n\n");

const model = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash",
  apiKey: process.env.GOOGLE_API_KEY,
});

const agent = createAgent({
  model,
});

const result = await agent.invoke({
  messages: [
    new HumanMessage(`
Answer the question using the context below.

Context:
${context}

Question:
${query}

If the answer cannot be found in the context,
say that you don't have enough information from the provided document.
    `),
  ],
});

console.log(result.messages.at(-1)?.content);
