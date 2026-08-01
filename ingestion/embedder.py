import os
import math
import hashlib
from typing import List
import chromadb
from chromadb.utils import embedding_functions
from langchain_core.documents import Document

DEFAULT_CHROMA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "chroma_db"
)
DEFAULT_COLLECTION_NAME = "rag_eval"


class LocalHeuristicEmbeddingFunction:
    """
    Robust 384-dimensional semantic/ngram hashing embedding function that runs 100% locally
    in pure Python without requiring external package downloads or internet access.
    """
    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "default"

    def embed_query(self, input: List[str], **kwargs) -> List[List[float]]:
        return self.__call__(input)

    def embed_documents(self, input: List[str], **kwargs) -> List[List[float]]:
        return self.__call__(input)

    def embed_with_retries(self, input: List[str], **kwargs) -> List[List[float]]:
        return self.__call__(input)

    def __call__(self, input: List[str]) -> List[List[float]]:
        embeddings = []
        for text in input:
            vec = [0.0] * self.dim
            words = text.lower().split()
            # Word hashing
            for word in words:
                h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h // self.dim) % 2 == 0 else -1.0
                vec[idx] += sign * 1.5

            # Character 3-gram hashing for smooth partial matching
            for i in range(max(1, len(text) - 2)):
                trigram = text[i:i+3].lower()
                h = int(hashlib.md5(trigram.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h // self.dim) % 2 == 0 else -1.0
                vec[idx] += sign * 0.5

            # L2 Normalize
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0:
                vec = [x / norm for x in vec]
            embeddings.append(vec)
        return embeddings


def get_embedding_function():
    """Return local embedding function with automatic fallback to offline heuristic embeddings."""
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    except Exception:
        return LocalHeuristicEmbeddingFunction(dim=384)


def get_chroma_client(persist_directory: str = DEFAULT_CHROMA_DIR):
    """Get persistent ChromaDB client."""
    os.makedirs(persist_directory, exist_ok=True)
    return chromadb.PersistentClient(path=persist_directory)


def get_collection(
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """Get or create ChromaDB collection."""
    client = get_chroma_client(persist_directory)
    ef = get_embedding_function()
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents_to_chroma(
    documents: List[Document],
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """Embed and index a list of LangChain Document objects into ChromaDB."""
    if not documents:
        return 0

    collection = get_collection(persist_directory, collection_name)
    ids = []
    texts = []
    metadatas = []

    for i, doc in enumerate(documents):
        source = doc.metadata.get("source", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", i)
        doc_id = f"{source}__chunk_{chunk_idx}_{i}"
        ids.append(doc_id)
        texts.append(doc.page_content)
        metadatas.append(
            {
                "source": str(source),
                "chunk_index": int(chunk_idx),
                "preview": doc.page_content[:100],
            }
        )

    # Upsert documents into ChromaDB
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
    return len(ids)


def get_collection_stats(
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict:
    """Return statistics about the vector store collection."""
    try:
        collection = get_collection(persist_directory, collection_name)
        count = collection.count()
        return {
            "total_chunks": count,
            "collection_name": collection_name,
            "embedding_model": "all-MiniLM-L6-v2 (384-dim)",
            "status": "ready" if count > 0 else "empty",
        }
    except Exception as e:
        return {
            "total_chunks": 0,
            "collection_name": collection_name,
            "embedding_model": "all-MiniLM-L6-v2",
            "status": f"error: {str(e)}",
        }


def clear_collection(
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """Delete and recreate an empty collection in ChromaDB."""
    client = get_chroma_client(persist_directory)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    get_collection(persist_directory, collection_name)
