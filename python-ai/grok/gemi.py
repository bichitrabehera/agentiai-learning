
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv(Path(__file__).parent / ".env", override=True)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    output_dimensionality=768,
)

result = embeddings.embed_query("Rust is a systems programming language.")

print("Embedding successful!")
print("Dimensions:", len(result))
print("First 5 values:", result[:5])
