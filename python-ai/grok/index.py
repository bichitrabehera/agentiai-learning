
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_pinecone import PineconeVectorStore

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env", override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

PDF_PATH = BASE_DIR / "rust_book.pdf"

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing in .env")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY is missing in .env")

if not PINECONE_INDEX_NAME:
    raise ValueError("PINECONE_INDEX_NAME is missing in .env")

if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF not found: {PDF_PATH}")


# --------------------------------------------------
# GEMINI EMBEDDINGS
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
    output_dimensionality=768,
)


# --------------------------------------------------
# GEMINI CHAT MODEL
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
)


# --------------------------------------------------
# PINECONE VECTOR STORE
# --------------------------------------------------

vector_store = PineconeVectorStore(
    index_name=PINECONE_INDEX_NAME,
    embedding=embeddings,
    pinecone_api_key=PINECONE_API_KEY,
)


# --------------------------------------------------
# DOCUMENT INGESTION
# --------------------------------------------------

def index_document():

    print("\nLoading PDF...")

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    print(f"Loaded {len(documents)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    # Avoid embedding all 1517 chunks at once.
    batch_size = 50

    print("\nEmbedding and uploading to Pinecone...")

    for i in range(0, len(chunks), batch_size):

        batch = chunks[i:i + batch_size]

        vector_store.add_documents(
            documents=batch
        )

        print(
            f"Uploaded {min(i + batch_size, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    print("\nDocument successfully indexed in Pinecone!")


# --------------------------------------------------
# RAG CHAIN
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant specialized in the Rust programming language.

Answer the user's question using the retrieved context below.

Rules:
- Use the context to answer accurately.
- If the context does not contain the answer, say that you don't know based on the provided document.
- Explain technical concepts clearly.
- Include code examples when useful.

Context:
{context}

Question:
{question}

Answer:
""")

rag_chain = prompt | llm | StrOutputParser()


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

def ask_question(question):

    print("\nSearching Pinecone...")

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    relevant_docs = retriever.invoke(question)

    if not relevant_docs:
        print("No relevant documents found.")
        return

    context = "\n\n".join(
        doc.page_content
        for doc in relevant_docs
    )

    answer = rag_chain.invoke({
        "context": context,
        "question": question,
    })

    print("\nAnswer:")
    print(answer)

    print("\nSources:")

    for doc in relevant_docs:
        page = doc.metadata.get("page", "Unknown")
        print(f"- rust_book.pdf | Page {page + 1 if isinstance(page, int) else page}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    print("\n================================")
    print("      RUST BOOK - GEMINI RAG")
    print("================================")

    choice = input(
        "\nDo you want to index the PDF? (y/n): "
    ).strip().lower()

    if choice == "y":
        index_document()

    print("\nRAG is ready!")

    while True:

        question = input(
            "\nAsk a question (or type 'exit'): "
        ).strip()

        if question.lower() in ["exit", "quit"]:
            print("Exiting...")
            break

        if not question:
            continue

        ask_question(question)
