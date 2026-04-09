import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ingestion'))

from chromadb import PersistentClient
from dotenv import load_dotenv

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "sec_filings"


def get_retriever():
    """
    Connect to the existing ChromaDB collection.
    """
    client = PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    return collection


def retrieve(query: str, company: str = None, n_results: int = 5) -> list:
    """
    Retrieve the most relevant chunks for a query.
    Optionally filter by company so the agent can target
    specific filings.
    """
    collection = get_retriever()

    # Build optional metadata filter
    where = {"company": company} if company else None

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where
    )

    # Package results into clean dicts the agent can work with
    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "text": doc,
            "company": results["metadatas"][0][i]["company"],
            "chunk_index": results["metadatas"][0][i]["chunk_index"]
        })

    return chunks


def format_context(chunks: list) -> str:
    """
    Format retrieved chunks into a single context string
    to pass to the LLM.
    """
    context_parts = []
    for chunk in chunks:
        context_parts.append(
            f"[{chunk['company'].upper()} 10-K]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)


if __name__ == "__main__":
    # Quick test
    query = "What are the main risk factors?"
    
    print(f"Query: {query}\n")
    
    # Test without company filter
    chunks = retrieve(query, n_results=3)
    print(format_context(chunks))