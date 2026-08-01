import os
from typing import List, Dict, Any
from ingestion.embedder import get_collection, DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME


def retrieve_context(
    query: str,
    top_k: int = 3,
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> List[str]:
    """
    Retrieve top-k similar document chunk texts from ChromaDB for a query.
    Returns a list of strings representing the retrieved context.
    """
    collection = get_collection(persist_directory, collection_name)
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
    )
    documents = results.get("documents", [[]])
    if documents and len(documents) > 0:
        return documents[0]
    return []


def retrieve_with_metadata(
    query: str,
    top_k: int = 3,
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> List[Dict[str, Any]]:
    """
    Retrieve top-k chunks with their source metadata and similarity distance.
    """
    collection = get_collection(persist_directory, collection_name)
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    output = []
    for i in range(len(docs)):
        output.append(
            {
                "content": docs[i],
                "source": metas[i].get("source", "unknown") if i < len(metas) else "unknown",
                "chunk_index": metas[i].get("chunk_index", -1) if i < len(metas) else -1,
                "distance": float(dists[i]) if i < len(dists) and dists[i] is not None else 0.0,
            }
        )
    return output
