import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

CHROMA_PATH = "chroma_db"


def format_docs(docs):
    """Combine retrieved document chunks into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


def get_retriever():
    """Load ChromaDB and return a retriever."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )


def get_rag_chain():
    """
    Build and return the RAG chain using modern LangChain LCEL syntax.
    Retriever pulls relevant chunks, LLM generates a grounded answer.
    """
    retriever = get_retriever()

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2
    )

    prompt_template = PromptTemplate.from_template("""You are a helpful assistant \
that answers questions based strictly on the provided context. \
If the answer is not in the context, say \
"I don't have enough information to answer that question."

Context:
{context}

Question: {question}

Answer:""")

    # Modern LCEL chain — cleaner and more maintainable than RetrievalQA
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def ask_question(question: str) -> dict:
    """
    Ask a question and return the answer with source documents.
    """
    chain, retriever = get_rag_chain()

    # Get source documents separately for citation
    source_docs = retriever.invoke(question)

    # Run the chain
    answer = chain.invoke(question)

    return {
        "question": question,
        "answer": answer,
        "sources": [
            {
                "page": doc.metadata.get("page", "unknown"),
                "content": doc.page_content[:200]
            }
            for doc in source_docs
        ]
    }


if __name__ == "__main__":
    question = "What is this document about?"
    print(f"Question: {question}\n")
    result = ask_question(question)
    print(f"Answer: {result['answer']}\n")
    print("Sources:")
    for source in result["sources"]:
        print(f"  Page {source['page']}: {source['content']}...")