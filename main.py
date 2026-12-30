import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.hybrid_retriever import hybrid_search
from src.vector_store import load_stored_documents, load_vector_store


def answer_question(question, documents, vector_store):
    """Retrieve context and generate a grounded answer using Groq."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to the .env file.")

    retrieved_documents = hybrid_search(
        documents,
        vector_store,
        question,
        k=5,
    )

    if not retrieved_documents:
        return "No relevant document context was found."

    context_parts = []
    for document in retrieved_documents:
        source = document.metadata.get("source", "unknown")
        context_parts.append(f"[Source: {source}]\n{document.page_content}")

    context = "\n\n".join(context_parts)
    prompt = (
        "Answer the question using only the document context below. "
        "If the answer is not present in the context, say that it is not found "
        "in the provided documents.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=api_key,
    )
    response = model.invoke(prompt)
    return response.content


def main():
    load_dotenv()

    vector_store = load_vector_store()
    documents = load_stored_documents(vector_store)
    if not documents:
        print("No ingested documents found. Run `uv run python ingest.py` first.")
        return

    question = input("Ask a question: ").strip()
    if not question:
        print("Please enter a question.")
        return

    answer = answer_question(question, documents, vector_store)
    print(f"\n{'=' * 60}\nAnswer\n{'=' * 60}\n\n{answer}\n\n{'=' * 60}")


if __name__ == "__main__":
    main()
