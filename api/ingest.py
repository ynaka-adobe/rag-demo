"""
Ingest content from https://www.aem.live/ into a FAISS vector store.
Run this once (or when you want to refresh the index) before using the RAG API.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Enable LangSmith tracing for ingestion
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_PROJECT", os.environ.get("LANGSMITH_PROJECT", "rag training"))

AEM_URLS = [
    "https://www.aem.live/",
    "https://www.aem.live/docs/faq",
    "https://www.aem.live/developer/tutorial",
]

VECTOR_STORE_PATH = Path(__file__).resolve().parent.parent / "vector_store"


def ingest():
    """Load AEM pages, split into chunks, embed with OpenAI, and save FAISS index."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY must be set in .env")

    loader = WebBaseLoader(AEM_URLS)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    splits = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(openai_api_key=api_key)
    vector_store = FAISS.from_documents(splits, embeddings)

    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(VECTOR_STORE_PATH))
    print(f"Ingested {len(splits)} chunks from {len(documents)} documents into {VECTOR_STORE_PATH}")
    return len(splits)


if __name__ == "__main__":
    ingest()
