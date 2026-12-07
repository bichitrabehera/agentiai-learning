import getpass
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.agents import create_agent


embeddings = OpenAIEmbeddings(
    model="gemini-embedding-001"
)

vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning",
    embedding=embeddings
)

user = input("ask ra soemthing")

search_result = vector_db.similarity_search(query=user)

context = "\n\n".join(
    doc.page_content for doc in search_result
)

model = ChatOpenAI(
    model="gpt-4.0-nano",
    temperature=0,
)

agent = create_agent(
    model=model,
)

SYSTEM_PROMPT = f"""
Answer the question using the context below.

Context:
{context}

Question:
{user}

If the answer cannot be found in the context, say that you don't
have enough information from the provided document.
"""


response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": SYSTEM_PROMPT ,
            }
        ]
    }
)


print(response["messages"][-1].content)

