import os
from dotenv import load_dotenv
from chromadb import PersistentClient
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.embeddings import resolve_embed_model
from chunker import process_all_filings

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "sec_filings"


def get_chroma_client():
    """
    Create a persistent ChromaDB client.
    Persistent means it saves to disk — data survives between runs.
    """
    client = PersistentClient(path=CHROMA_PERSIST_DIR)
    return client


def embed_and_store(nodes: list, company: str, client) -> None:
    """
    Take LlamaIndex nodes, embed them using a local sentence-transformer
    model, and store them in ChromaDB with company metadata.
    """
    collection = client.get_or_create_collection(COLLECTION_NAME)

    documents = []
    metadatas = []
    ids = []

    for i, node in enumerate(nodes):
        documents.append(node.get_content())
        metadatas.append({
            "company": company,
            "source": "SEC 10-K filing",
            "chunk_index": i
        })
        ids.append(f"{company}_chunk_{i}")

    # Add to ChromaDB in one batch
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(f"  Stored {len(nodes)} chunks for {company} in ChromaDB")


def build_vector_store() -> None:
    """
    Full pipeline: process all filings, embed, store in ChromaDB.
    """
    print("Starting embedding pipeline...\n")

    # Step 1 — chunk all filings
    all_nodes = process_all_filings()

    # Step 2 — connect to ChromaDB
    client = get_chroma_client()
    print(f"\nConnected to ChromaDB at {CHROMA_PERSIST_DIR}")

    # Step 3 — embed and store each company
    for company, nodes in all_nodes.items():
        print(f"\nEmbedding {company}...")
        embed_and_store(nodes, company, client)

    # Step 4 — verify
    collection = client.get_collection(COLLECTION_NAME)
    total = collection.count()
    print(f"\nDone. Total chunks in ChromaDB: {total}")


def verify_retrieval() -> None:
    """
    Quick sanity check — query ChromaDB directly to confirm
    retrieval works before we build the agent.
    """
    client = get_chroma_client()
    collection = client.get_collection(COLLECTION_NAME)

    test_queries = [
        "What are the main risk factors?",
        "What was the revenue?",
        "What are the key business segments?"
    ]

    print("\nVerifying retrieval...\n")
    for query in test_queries:
        results = collection.query(
            query_texts=[query],
            n_results=2
        )
        print(f"Query: '{query}'")
        for i, doc in enumerate(results["documents"][0]):
            company = results["metadatas"][0][i]["company"]
            print(f"  [{company}] {doc[:150]}...")
        print()


if __name__ == "__main__":
    build_vector_store()
    verify_retrieval()