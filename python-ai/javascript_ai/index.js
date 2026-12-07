import "dotenv/config";
import * as z from "zod";
import { createAgent, providerStrategy } from "langchain";
import { SystemMessage, HumanMessage } from "langchain";
import { Command, MemorySaver } from "@langchain/langgraph";
import { humanInTheLoopMiddleware, tool } from "langchain";
// const Actor = z.object({
//   name: z.string().describe("name of the actor"),
//   role: z.string().describe("role of the actor in the movie"),
// });

// const MovieInfo = z.object({
//   title: z.string().describe("title of the movie"),
//   year: z.number().describe("release year of the movie"),
//   director: z.string().describe("director of the movie"),
//   actors: z.array(Actor).describe("list of actors in the movie"),
//   genre: z.string().describe("genre of the movie"),
//   rating: z.number().describe("rating of the movie"),
// });

const read_email_Tool = tool(
  async ({ email }) => {
    return `Email content for ID: ${email}`;
  },
  {
    name: "read_email_Tool",
    description: "Read email content by email ID",
    schema: z.object({
      email: z.string().describe("The email ID to read"),
    }),
  },
);

const send_email_Tool = tool(
  async ({ recipient, subject, body }) => {
    return `Email sent to ${recipient} with subject '${subject}'`;
  },
  {
    name: "send_email_Tool",
    description: "Send an email to a recipient",
    schema: z.object({
      recipient: z.string().describe("The recipient email address"),
      subject: z.string().describe("The subject of the email"),
      body: z.string().describe("The body content of the email"),
    }),
  },
);
const checkpointer = new MemorySaver();

const agent = createAgent({
  model: "gpt-5-nano",
  tools: [read_email_Tool, send_email_Tool],
  checkpointer: checkpointer,
  middleware: [
    humanInTheLoopMiddleware({
      interruptOn: {
        send_email_Tool: {
          allowedDecisions: ["approve", "edit", "reject"],
        },
        read_email_Tool: false,
      },
    }),
  ],
});

const thread = { configurable: { thread_id: "123" } };

const result = await agent.invoke(
  {
    messages: [
      new HumanMessage(
        "Please send an email to bichitrabehera.345@gmail.com with subject something like a hackthon appectance email and body with details of the hackthon and the acceptance letter",
      ),
    ],
  },
  thread,
);

if ("__interrupt__" in result) {
  result = await agent.invoke(
    new Command({
      resume: {
        decisions: [
          {
            type: "edit",
            editedAction: {
              name: "send_email_Tool",
              args: {
                recipient: "test@gmail.com",
                subject: "correct email",
                body: "edited by human",
              },
            },
          },
        ],
      },
    }),
    thread,
  );
}

console.log(result["messages"][result["messages"].length - 1].content);
