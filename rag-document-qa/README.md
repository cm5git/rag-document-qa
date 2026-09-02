# RAG Document Q&A API

A production-ready Retrieval-Augmented Generation (RAG) API that allows users to upload PDF documents and query them using natural language. Built with LangChain, Google Gemini, ChromaDB, and FastAPI.

---

## Demo

Upload any PDF, ask a question, get a grounded answer with source citations — in seconds.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key recommendations in this document?"}'
```

```json
{
  "question": "What are the key recommendations in this document?",
  "answer": "The document recommends early antenatal care registration, iron supplementation throughout pregnancy, and postnatal follow-up within 48 hours of discharge.",
  "sources": ["Page 3", "Page 7"]
}
```

---

## Architecture

```
User Query
    │
    ▼
FastAPI /ask endpoint
    │
    ▼
LangChain LCEL Retrieval Chain
    │
    ├── Retriever: ChromaDB vector store (similarity search, k=4)
    │       └── Embeddings: Google gemini-embedding-001
    │
    └── LLM: Google Gemini 2.5 Flash
    │
    ▼
Grounded Answer + Source Citations
```

**Ingestion Pipeline:**

```
PDF Upload → PyPDF Loader → Text Chunker (1000 tokens, 100 overlap)
    → Batch Embedder (Gemini) → ChromaDB vector store
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI |
| RAG Framework | LangChain (LCEL) |
| LLM | Google Gemini 2.5 Flash |
| Embeddings | Google gemini-embedding-001 |
| Vector Store | ChromaDB |
| PDF Parsing | PyPDF |
| Containerisation | Docker |

---

## Features

- **PDF Upload endpoint** — ingest any PDF via REST API, chunked and embedded automatically
- **Natural language Q&A** — ask questions in plain English, get grounded answers with page citations
- **Rate-limit aware ingestion** — batched embedding with automatic delays for API free tier compatibility
- **Interactive API docs** — full Swagger UI at `/docs`
- **Dockerised** — single command deployment
- **Modern LCEL chain** — uses LangChain Expression Language, not deprecated RetrievalQA

---

## Getting Started

### Prerequisites

- Python 3.10+
- Google API key (Gemini) — [get one free here](https://aistudio.google.com/)

### Installation

```bash
# Clone the repository
git clone https://github.com/cm5git/rag-document-qa.git
cd rag-document-qa

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Add your Google API key to .env
```

### Running the API

```bash
uvicorn app.main:app --reload --reload-dir app
```

Visit **http://127.0.0.1:8000/docs** for the interactive Swagger UI.

### Running with Docker

```bash
docker build -t rag-document-qa .
docker run -p 8000:8000 --env-file .env rag-document-qa
```

---

## Testing

```bash
pip install -r requirements.txt
pytest tests/ -v
```

The LLM and vector store are mocked, so tests run offline without a Google API key:
- `test_api.py` — FastAPI endpoint behavior: file-type validation, chunk-count response, empty-question rejection, and error handling when ingestion or retrieval fails.
- `test_rag.py` — document formatting and the response shape `ask_question()` builds (source page numbers, 200-character content previews, behavior when nothing is retrieved).

---

## API Endpoints

### `GET /`
Health check — returns API status.

### `POST /upload`
Upload and index a PDF document.

**Request:** `multipart/form-data` with a PDF file

**Response:**
```json
{
  "message": "Successfully indexed document.pdf",
  "chunks_stored": 47
}
```

### `POST /ask`
Ask a natural language question against the indexed documents.

**Request:**
```json
{
  "question": "What does the document say about postnatal care?"
}
```

**Response:**
```json
{
  "question": "What does the document say about postnatal care?",
  "answer": "The document recommends a postnatal check within 48 hours...",
  "sources": ["Page 5", "Page 9"]
}
```

---

## Project Structure

```
rag-document-qa/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app — upload and ask endpoints
│   ├── rag.py           # LangChain LCEL chain with Gemini LLM
│   ├── ingest.py        # PDF loader, chunker, batch embedder
│   └── evaluate.py      # Manual evaluation against test questions
├── tests/
│   ├── test_api.py
│   └── test_rag.py
├── .env.example
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Design Decisions

**Why LangChain LCEL over RetrievalQA?**
RetrievalQA is deprecated. LCEL gives explicit, composable chain construction with better observability and future-proofing.

**Why ChromaDB?**
Lightweight, runs fully locally with no external dependencies, and integrates cleanly with LangChain. Ideal for a self-contained deployable application.

**Why batch embeddings with delays?**
Google's free tier has rate limits. The ingestion pipeline batches chunks in groups of 20 with 15-second delays between batches — making the project accessible without a paid API key.

**Chunk size: 1000 tokens, overlap: 100**
Balances retrieval precision against API call volume. Larger chunks reduce the number of embedding calls while still providing sufficient context for the LLM.

---

## Roadmap

- [ ] Persistent multi-document support with document metadata filtering
- [ ] Streaming responses via Server-Sent Events
- [ ] Clean web UI (in progress)
- [ ] Deployment to Railway
- [ ] Swap to OpenAI embeddings for production use

---

## Author

**Chirag Modi**  
[GitHub](https://github.com/cm5git) · [Email](mailto:chiragmodi446@gmail.com)
