import express from "express";
import { Ollama } from "ollama";

const ollama = new Ollama({
  host: "http://localhost:11434",
});

const app = express();
const PORT: Number = 8000;

app.use(express.json());

app.get("/", (req, res) => {
  res.send("Welcome to typescript backend!");
});

app.post("/chat", async (req, res) => {
  try {
    const { message } = req.body;

    if (!message) {
      return res.status(400).json({
        error: "Message is required",
      });
    }

    const result = await ollama.chat({
      model: "tinyllama:latest",
      messages: [
        {
          role: "user",
          content: message,
        },
      ],
    });

    res.json({
      message: result.message.content,
    });
  } catch (e) {
    console.log(e);
    res.status(500).json({ error: "Failed to communicate with ollama " });
  }
});

app.listen(PORT, () => {
  console.log(
    "The application is listening " + "on port http://localhost:" + PORT,
  );
});
