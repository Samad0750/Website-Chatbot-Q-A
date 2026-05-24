# Website RAG Chatbot

A retrieval-augmented generation chatbot for website content using Gemini, Chroma, and LangChain.

## Repository structure

- `app.py` — entrypoint for local execution.
- `src/website_rag_chatbot/` — package implementation.
  - `config.py` — environment-driven configuration.
  - `loaders.py` — website document loading.
  - `embeddings.py` — embedding model creation.
  - `llm.py` — Gemini model wrapper.
  - `vector_store.py` — Chroma vector database and retriever.
  - `prompt.py` — prompt templates and prompt builder.
  - `chain.py` — retrieval chain assembly.
  - `chat.py` — interactive chat loop and output formatting.
  - `cli.py` — orchestration and CLI entrypoint.
- `tests/` — unit tests for core utilities.
- `.env.example` — example environment variables.
- `requirements.txt` — runtime dependencies.
- `requirements-dev.txt` — test and developer dependencies.

## Setup

1. Create or activate your Python virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\activate
```

2. Install runtime dependencies:

```powershell
pip install -r requirements.txt
```

3. Copy environment variables:

```powershell
copy .env.example .env
```

4. Edit `.env` and set `GEMINI_API_KEY`.

## Configuration

Environment variables are loaded from `.env` and can be overridden in your shell.

- `GEMINI_API_KEY` — required API key for Gemini.
- `SOURCE_URLS` — comma-separated website URLs.
- `CHUNK_SIZE` — chunk size for text splitting.
- `CHUNK_OVERLAP` — chunk overlap for text splitting.
- `EMBEDDING_MODEL` — Hugging Face embedding model.
- `LLM_MODEL` — Gemini model name.
- `PERSIST_DIRECTORY` — Chroma persistence path.
- `RETRIEVAL_K` — number of retrieved documents.

## Run

```powershell
python app.py
```

Or:

```powershell
python -m website_rag_chatbot
```

## Testing

Install dev dependencies and run tests:

```powershell
pip install -r requirements-dev.txt
pytest
```

## Notes

- The repo now uses a package layout under `src/website_rag_chatbot`.
- `PERSIST_DIRECTORY` defaults to `chroma_db` but can be updated without changing code.
- Existing generated persistence data is ignored by `.gitignore`.
