"""
RAG agent for answering questions from AEM (aem.live) documentation.
All calls are traced in LangSmith when LANGSMITH_TRACING and LANGSMITH_API_KEY are set.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Enable LangSmith observability for every RAG call
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_PROJECT", os.environ.get("LANGSMITH_PROJECT", "rag training"))

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain


def _format_docs(state: dict) -> dict:
    """Turn list of retrieved documents into a single context string."""
    docs = state.get("context") or []
    state["context"] = "\n\n".join(d.page_content for d in docs)
    return state

VECTOR_STORE_PATH = Path(__file__).resolve().parent.parent / "vector_store"

_system = """You are a helpful assistant that answers questions about Adobe Experience Manager (AEM) using only the provided context from https://www.aem.live/. If the answer cannot be found in the context, say so. Keep answers concise and accurate."""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _system),
    ("human", """Context from AEM documentation:

{context}

Question: {input}

Answer:"""),
])


def _get_openai_embeddings():
    """OpenAI embeddings for retrieval (uses OPENAI_API_KEY from env)."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY must be set in .env")
    return OpenAIEmbeddings(openai_api_key=api_key)


def _get_vector_store():
    """Load FAISS index from vector_store/ (must run ingest first)."""
    if not VECTOR_STORE_PATH.exists() or not (VECTOR_STORE_PATH / "index.faiss").exists():
        raise FileNotFoundError(
            "Vector store not found. Run: python -m api.ingest"
        )
    embeddings = _get_openai_embeddings()
    return FAISS.load_local(
        str(VECTOR_STORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_rag_chain():
    """Build and return the RAG chain (retriever + LLM). Traced in LangSmith."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY must be set in .env")
    vector_store = _get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=api_key)
    combine_chain = (
        RunnableLambda(_format_docs)
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    chain = create_retrieval_chain(retriever, combine_chain)
    return chain


def ask(question: str) -> str:
    """Ask the RAG agent a question. Returns the answer string. Traced in LangSmith."""
    chain = get_rag_chain()
    result = chain.invoke(
        {"input": question},
        config={"run_name": "AEM RAG"},
    )
    return result.get("answer", "")
