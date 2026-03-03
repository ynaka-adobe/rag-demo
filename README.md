# RAG Demo – AEM (aem.live) Q&A

Simple RAG agent that answers questions using content from [https://www.aem.live/](https://www.aem.live/), with **LangSmith** tracing for observability.

## Setup

1. Copy `env_example` to `.env` and set:
   - `OPENAI_API_KEY` – from [OpenAI](https://openai.com/api)
   - `LANGSMITH_API_KEY` – from [LangSmith](https://smith.langchain.com/) (Settings)
2. Load env: `export $(grep -v '^#' .env | xargs)`
3. Create venv and install deps:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

## Build the vector index (once)

Ingest AEM pages and build the FAISS index (traced in LangSmith):

```bash
python -m api.ingest
```

Or via the API after starting the server:

```bash
curl -X POST http://localhost:5000/ingest
```

## Run the API

```bash
python -m flask --app api.app run --port 5000
```

Or: `python api.app.py`

### Node chatbox (optional)

To use the simple Node chatbox UI:

1. Start the Flask API first (see above).
2. Install and run the chatbox:
   ```bash
   npm install
   npm start
   ```
3. Open http://localhost:3000 (set `PORT` or `AGENT_URL` in env if needed).

## Ask a question

**API:**

```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I use the AEM Sidekick?"}'
```

**Response:** `{"answer": "..."}`

## LangSmith

With `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` set in `.env`, every RAG and ingest call is traced in the project named by `LANGSMITH_PROJECT` (e.g. `rag training`) at [smith.langchain.com](https://smith.langchain.com).
