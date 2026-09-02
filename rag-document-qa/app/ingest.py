import os
import sys
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
load_dotenv()

CHROMA_PATH = "chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


def ingest_pdf(file_path: str) -> int:
    """
    Load a PDF, split into chunks, embed and store in ChromaDB.
    Returns the number of chunks stored.
    """
    # Load the PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks, embedding in batches...")

    # Embed in small batches to respect free tier rate limits
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    batch_size = 20
    all_chunks = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        print(f"Embedding batch {i // batch_size + 1} of {(len(chunks) // batch_size) + 1}...")

        if i == 0:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=CHROMA_PATH
            )
        else:
            vectorstore.add_documents(batch)

        # Wait between batches to avoid rate limit
        if i + batch_size < len(chunks):
            print("Waiting 15 seconds to respect rate limits...")
            time.sleep(15)

    print(f"Successfully stored {len(chunks)} chunks from {file_path}")
    return len(chunks)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ingest_pdf(sys.argv[1])
    else:
        print("Usage: python3 -m app.ingest <path-to-pdf>")