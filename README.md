# RAG-Powered Document Assistant

Local retrieval-augmented question answering over AI, machine learning, deep learning, and data science study material. The API uses FastAPI, persistent Chroma retrieval, Sentence Transformers embeddings, and a local Ollama model. Streamlit provides the chat interface.

## Architecture

```text
PDF / Markdown / text in data/raw_docs/
                  |
                  v
       Notebook ingestion pipeline
   parse -> chunk -> embed -> persistent Chroma
                  |                    |
                  |                    +---- backend/data/vector_store/
                  v
       FastAPI: /query -> retrieve -> grounded prompt
                                      |
                                      v
                               Local Ollama
                                      |
                                      v
                           Streamlit chat frontend
```

## Technology and layout

- Python 3.10+, FastAPI, Pydantic Settings, ChromaDB, Sentence Transformers, Ollama, Streamlit.
- `notebooks/rag_pipeline.ipynb`: corpus report, chunking, embedding, retrieval checks, ten-question generation evaluation, and persistent store export.
- `data/raw_docs/`: small reproducible sample corpus; add your own PDFs, `.txt`, or `.md` files here.
- `backend/app/`: configuration, schemas, API route, retrieval/generation services, and logging.
- `backend/data/vector_store/`: persisted Chroma store and pipeline configuration.
- `frontend/`: Streamlit UI and isolated HTTP client.
- Assignment reference: [Medhat-66/rag-assistant-app](https://github.com/Medhat-66/rag-assistant-app.git). Published implementation: [Medhat-66/rag-assistant-project](https://github.com/Medhat-66/rag-assistant-project).

The sample corpus contains three short references covering supervised learning and evaluation, neural-network architectures, and practical data science. If you start with an empty corpus, run `python scripts/ensure_sample_corpus.py`; it only creates samples when no supported documents are present. Large/private source files and generated vector database files are ignored by Git.

## Setup and run

Use three terminals from the project root. Install Ollama from its official distribution, then pull a local model:

```bash
ollama pull llama3.2:3b
```

Create and activate a Python environment, then install the backend dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
```

Create local environment files and prepare the persistent collection:

```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
python scripts/ensure_sample_corpus.py
```

Open `notebooks/rag_pipeline.ipynb` in VS Code/Jupyter, select the same Python environment, then run **Restart & Run All**. First embedding-model use downloads the public Sentence Transformers model. The notebook writes `pipeline_config.json` and Chroma data inside the selected vector-store directory. If that project folder is not writable, it falls back to `%LOCALAPPDATA%/rag-assistant-project/vector_store`; set `VECTOR_STORE_PATH` in `backend/.env` to the same location. The ten-row evaluation CSV is saved beside the vector store's parent directory as `evaluation_results.csv`. Ollama generation may take time; if Ollama is unavailable, all cells complete and the table records that no answers were generated.

Start the API from the backend directory so its `.env` and Python package imports resolve as expected:

```bash
cd backend
uvicorn app.main:app --reload
```

Run the backend tests in another terminal from `backend/`:

```bash
pytest
```

Start the chat UI from the frontend directory:

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

For the frontend terminal, install packages in the same virtual environment if using one. Open the Streamlit URL printed by the command, normally port 8501. The backend requires a prepared vector store and returns a helpful startup error until the notebook has been run.

### Run the API in Docker

Prepare the vector store with the notebook first, then build the backend image:

```bash
docker build -t rag-assistant-api ./backend
```

Mount the prepared store into the container. In PowerShell, the default project location is:

```powershell
$vectorStore = (Resolve-Path .\backend\data\vector_store).Path
docker run --rm -p 8000:8000 `
  -v "${vectorStore}:/app/data/vector_store" `
  -e VECTOR_STORE_PATH=/app/data/vector_store `
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 `
  -e OLLAMA_MODEL=llama3.2:3b `
  rag-assistant-api
```

If the notebook selected its `%LOCALAPPDATA%` fallback, set `$vectorStore` to the directory configured in `backend/.env` instead. The container loads the embedding model on first use, so it needs network access then (or a pre-populated Hugging Face model cache). Ollama must be running on the host with the configured model pulled.

## Environment variables

Copy the relevant `.env.example` to `.env` in `backend/` or `frontend/`. Never commit `.env` files.

| Variable | Default | Purpose |
|---|---|---|
| `VECTOR_STORE_PATH` | `data/vector_store` | Persistent Chroma directory, relative to backend/ when not absolute |
| `COLLECTION_NAME` | `ai_ml_notes` | Chroma collection produced by the notebook |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Shared document/query embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama service address |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model name already pulled in Ollama |
| `TOP_K` | `4` | Number of context passages retrieved per question (1–20) |
| `ALLOWED_CORS_ORIGINS` | `["http://localhost:8501"]` | JSON list of browser origins allowed by the API |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `API_BASE_URL` | `http://localhost:8000` | FastAPI base URL read by the frontend API client |

## API reference

`GET /health` reports service and vector-store status, indexed chunk count, and the Ollama/model readiness checked during API startup.

`POST /query` accepts a non-blank question and returns the answer with source citations:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Why can accuracy be misleading for imbalanced datasets?"}'
```

Example response shape:

```json
{
  "answer": "Accuracy can hide poor performance on a minority class. ... [ai_ml_study_notes.md (page n/a, chunk ...)]",
  "sources": ["ai_ml_study_notes.md (page n/a, chunk ...)"]
}
```

Blank questions return HTTP 422. Ollama connectivity/model errors return HTTP 503 with a user-readable detail.

## Evaluation summary (Phase 2.6)

The notebook runs retrieval against ten realistic questions spanning classification/regression, metrics, leakage, regularization, optimization, backpropagation, CNNs, transformers, and time-series splitting. The resulting table includes `question`, `retrieved_source`, `answer`, `is_correct`, and `notes`. `is_correct` is assessed by a second local Ollama judge against a reference answer and retrieved evidence (`yes`, `no`, or `review` if judging fails). This is a screening signal, so inspect cited evidence before reporting benchmark scores. Inspect `evaluation_results.csv` beside the selected vector-store directory's parent after running the notebook for observed results from your local Ollama model.

Expected failure modes include boundary-split evidence, ambiguous wording, and near-duplicate passages crowding retrieval. The configured overlap preserves neighboring context, citations expose evidence, and the prompt requires abstention for missing facts. For a larger collection, review the ten questions, tune top-k/chunking, and consider metadata filters or reranking. This is a small demonstration corpus, not a measured benchmark.

## Screenshots and demo walkthrough

- Screenshot: add a capture of the Streamlit chat with a cited answer here.
- Demo: start Ollama, FastAPI, and Streamlit; ask one supported question; expand Sources; then ask something absent from the corpus and confirm the assistant abstains.
