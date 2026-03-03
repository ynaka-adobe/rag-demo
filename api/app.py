"""
Flask API for the AEM RAG agent. All RAG and ingest calls are traced in LangSmith.
"""
import os

from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_PROJECT", os.environ.get("LANGSMITH_PROJECT", "rag training"))

from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/ask", methods=["POST"])
def ask():
    """Ask the RAG agent a question about AEM. Request body: {"question": "..."}."""
    try:
        from api.rag import ask as rag_ask
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    data = request.get_json() or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Missing or empty 'question' in JSON body"}), 400

    answer = rag_ask(question)
    return jsonify({"answer": answer})


@app.route("/ingest", methods=["POST"])
def ingest():
    """Rebuild the vector store from https://www.aem.live/. Traced in LangSmith."""
    try:
        from api.ingest import ingest as run_ingest
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    count = run_ingest()
    return jsonify({"status": "ok", "chunks_ingested": count})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
