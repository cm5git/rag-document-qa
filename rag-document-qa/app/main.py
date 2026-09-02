import os
import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from app.ingest import ingest_pdf
from app.rag import ask_question

app = FastAPI(
    title="RAG Document Q&A",
    description="Upload a PDF and ask questions about it using RAG.",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list


@app.get("/")
def root():
    return {"message": "RAG Document Q&A API is running."}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF document and index it into ChromaDB.
    Returns the number of chunks stored.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save uploaded file to a temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        num_chunks = ingest_pdf(tmp_path)
        return JSONResponse({
            "message": f"Successfully indexed {file.filename}",
            "chunks_stored": num_chunks
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.post("/ask", response_model=QuestionResponse)
def ask(request: QuestionRequest):
    """
    Ask a question about the indexed documents.
    Returns an answer grounded in the document content with source citations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask_question(request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))