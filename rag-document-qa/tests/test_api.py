"""
Tests for the FastAPI layer (app/main.py).

External dependencies (PDF ingestion, the RAG chain) are mocked here —
these tests check the API's own behavior (routing, validation, error
handling, response shape), not the RAG pipeline itself. The RAG logic
is covered separately in test_rag.py.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_returns_status_message():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_upload_rejects_non_pdf_file():
    """Only .pdf files should be accepted — anything else is a 400."""
    response = client.post(
        "/upload",
        files={"file": ("notes.txt", b"just some text", "text/plain")},
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


@patch("app.main.ingest_pdf")
def test_upload_accepts_pdf_and_returns_chunk_count(mock_ingest_pdf):
    """A valid .pdf upload should be passed to ingest_pdf and report chunks stored."""
    mock_ingest_pdf.return_value = 12

    response = client.post(
        "/upload",
        files={"file": ("document.pdf", b"%PDF-1.4 fake pdf bytes", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["chunks_stored"] == 12
    assert "document.pdf" in body["message"]
    mock_ingest_pdf.assert_called_once()


@patch("app.main.ingest_pdf")
def test_upload_returns_500_when_ingestion_fails(mock_ingest_pdf):
    """If ingest_pdf raises (e.g. a malformed PDF), the API should surface a 500, not crash."""
    mock_ingest_pdf.side_effect = ValueError("could not parse PDF")

    response = client.post(
        "/upload",
        files={"file": ("broken.pdf", b"not really a pdf", "application/pdf")},
    )

    assert response.status_code == 500
    assert "could not parse PDF" in response.json()["detail"]


def test_ask_rejects_empty_question():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400


@patch("app.main.ask_question")
def test_ask_returns_answer_and_sources(mock_ask_question):
    """A well-formed question should be forwarded to ask_question and its result returned as-is."""
    mock_ask_question.return_value = {
        "question": "What is this document about?",
        "answer": "The document is about antenatal care guidelines.",
        "sources": [
            {"page": 1, "content": "Antenatal care overview..."},
            {"page": 4, "content": "Recommended screening schedule..."},
        ],
    }

    response = client.post("/ask", json={"question": "What is this document about?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The document is about antenatal care guidelines."
    assert len(body["sources"]) == 2
    mock_ask_question.assert_called_once_with("What is this document about?")


@patch("app.main.ask_question")
def test_ask_returns_500_when_rag_pipeline_fails(mock_ask_question):
    mock_ask_question.side_effect = RuntimeError("vector store not found")

    response = client.post("/ask", json={"question": "Anything?"})

    assert response.status_code == 500
    assert "vector store not found" in response.json()["detail"]
