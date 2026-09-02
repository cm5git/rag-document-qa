"""
Evaluation module using a simple manual approach.
Tests the RAG system against a set of questions and grades the answers.
RAGAS integration can be added once OpenAI credits are available.
"""
from app.rag import ask_question

# Test questions relevant to a maternal health document
# Update these to match your actual PDF content
TEST_QUESTIONS = [
    "What is this document about?",
    "What are the main topics covered?",
    "What safety measures are described?",
    "How does the system handle high-risk queries?",
    "What languages does the system support?",
]


def run_evaluation():
    """
    Run the RAG system against test questions and print results.
    This gives a qualitative sense of answer quality and source relevance.
    """
    print("=" * 60)
    print("RAG SYSTEM EVALUATION")
    print("=" * 60)

    results = []

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\nQuestion {i}/{len(TEST_QUESTIONS)}: {question}")
        print("-" * 40)

        try:
            result = ask_question(question)
            answer = result["answer"]
            sources = result["sources"]

            print(f"Answer: {answer}")
            print(f"Sources retrieved: {len(sources)}")
            for source in sources:
                print(f"  Page {source['page']}: {source['content'][:100]}...")

            results.append({
                "question": question,
                "answer": answer,
                "num_sources": len(sources),
                "status": "success"
            })

        except Exception as e:
            print(f"Error: {e}")
            results.append({
                "question": question,
                "answer": None,
                "num_sources": 0,
                "status": "error"
            })

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    successful = sum(1 for r in results if r["status"] == "success")
    print(f"Questions answered successfully: {successful}/{len(TEST_QUESTIONS)}")
    avg_sources = sum(r["num_sources"] for r in results) / len(results)
    print(f"Average sources retrieved per question: {avg_sources:.1f}")

    return results


if __name__ == "__main__":
    run_evaluation()