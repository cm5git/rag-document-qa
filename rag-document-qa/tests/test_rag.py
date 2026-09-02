"""
Tests for the RAG pipeline (app/rag.py).

No real Gemini API calls or ChromaDB reads happen here — the LLM and
retriever are mocked so these tests run offline, for free, and
deterministically. What's actually being tested is our own logic:
document formatting, and how ask_question() assembles its response
(including the source citation and content-truncation behavior).
"""

from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from app.rag import ask_question, format_docs


def test_format_docs_joins_chunks_with_blank_line():
    docs = [
        Document(page_content="First chunk of text."),
        Document(page_content="Second chunk of text."),
    ]
    result = format_docs(docs)
    assert result == "First chunk of text.\n\nSecond chunk of text."


def test_format_docs_handles_single_document():
    docs = [Document(page_content="Only one chunk.")]
    assert format_docs(docs) == "Only one chunk."


def test_format_docs_handles_empty_list():
    assert format_docs([]) == ""


@patch("app.rag.get_rag_chain")
def test_ask_question_returns_answer_with_sources(mock_get_rag_chain):
    """
    ask_question should return the LLM's answer plus a source list built
    from the retriever's documents — one entry per retrieved chunk, with
    page number and a content preview.
    """
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "Iron supplementation is recommended throughout pregnancy."

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="Iron supplements should be taken daily.", metadata={"page": 3}),
        Document(page_content="Antenatal visits should begin in the first trimester.", metadata={"page": 1}),
    ]

    mock_get_rag_chain.return_value = (mock_chain, mock_retriever)

    result = ask_question("What does the document say about iron supplementation?")

    assert result["question"] == "What does the document say about iron supplementation?"
    assert result["answer"] == "Iron supplementation is recommended throughout pregnancy."
    assert len(result["sources"]) == 2
    assert result["sources"][0]["page"] == 3
    assert result["sources"][0]["content"] == "Iron supplements should be taken daily."
    mock_chain.invoke.assert_called_once_with("What does the document say about iron supplementation?")


@patch("app.rag.get_rag_chain")
def test_ask_question_truncates_source_content_to_200_chars(mock_get_rag_chain):
    long_text = "A" * 500

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "Some answer."

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [Document(page_content=long_text, metadata={"page": 2})]

    mock_get_rag_chain.return_value = (mock_chain, mock_retriever)

    result = ask_question("A question")

    assert len(result["sources"][0]["content"]) == 200


@patch("app.rag.get_rag_chain")
def test_ask_question_defaults_page_to_unknown_when_missing(mock_get_rag_chain):
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "Some answer."

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [Document(page_content="No page metadata here.", metadata={})]

    mock_get_rag_chain.return_value = (mock_chain, mock_retriever)

    result = ask_question("A question")

    assert result["sources"][0]["page"] == "unknown"


@patch("app.rag.get_rag_chain")
def test_ask_question_returns_no_sources_when_nothing_retrieved(mock_get_rag_chain):
    """If retrieval comes back empty, ask_question should still return a valid response shape."""
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "I don't have enough information to answer that question."

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = []

    mock_get_rag_chain.return_value = (mock_chain, mock_retriever)

    result = ask_question("Something not in the document")

    assert result["sources"] == []
    assert "don't have enough information" in result["answer"]
