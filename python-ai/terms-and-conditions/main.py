from pathlib import Path
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_qdrant import QdrantVectorStore


PDF_PATH = Path(__file__).with_name("terms.pdf")

OLLAMA_URL = "http://localhost:11434"
QDRANT_URL = "http://localhost:6333"

LLM_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "nomic-embed-text"
COLLECTION_NAME = "clausewise"


def ingest_document(pdf_path: str | Path):
    documents = PyMuPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL
    )

    return QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        force_recreate=True
    )


def answer_question(vector_store, question: str):
    llm = OllamaLLM(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,
        temperature=0
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(question)
    context = "\n\n".join(
        f"Page {doc.metadata.get('page', 0) + 1}:\n{doc.page_content}"
        for doc in relevant_docs
    )
    prompt = f"""
You are ClauseWise, an AI assistant that analyzes
Terms and Conditions documents.

Answer the user's question using ONLY the provided context.

Instructions:
- Explain legal terms in simple English.
- Do not invent information.
- If the answer is not present, say:
  "This information is not found in the document."
- Highlight relevant risks when applicable.
- Cite the source page numbers.

Context:
{context}

Question:
{question}

Answer:
"""
    answer = llm.invoke(prompt)
    pages = sorted({doc.metadata.get("page", 0) + 1 for doc in relevant_docs})
    return answer, pages


st.set_page_config(page_title="ClauseWise", page_icon="📄")
st.title("ClauseWise")
st.caption("Ask questions about your Terms & Conditions document.")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Document")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    button_label = "Index uploaded PDF" if uploaded_file else "Index terms.pdf"

    if st.button(button_label, type="primary", use_container_width=True):
        source_path = PDF_PATH
        temporary_path = None
        try:
            if uploaded_file:
                temporary_file = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                )
                temporary_file.write(uploaded_file.getvalue())
                temporary_file.close()
                temporary_path = Path(temporary_file.name)
                source_path = temporary_path

            with st.spinner("Reading and indexing the document..."):
                st.session_state.vector_store = ingest_document(source_path)
            st.session_state.messages = []
            st.success("Document indexed.")
        except Exception as error:
            st.error(f"Could not index the document: {error}")
        finally:
            if temporary_path:
                temporary_path.unlink(missing_ok=True)

if st.session_state.vector_store is None:
    st.info("Index a document from the sidebar to start asking questions.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about the document...")
if question:
    if st.session_state.vector_store is None:
        st.warning("Please index a document first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the document..."):
                try:
                    answer, pages = answer_question(
                        st.session_state.vector_store,
                        question
                    )
                    response = f"{answer}\n\n**Sources:** Pages {pages}"
                    st.markdown(response)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": response}
                    )
                except Exception as error:
                    st.error(f"Could not answer the question: {error}")
