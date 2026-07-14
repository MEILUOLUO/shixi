from langchain_chroma import Chroma
from config import CHROMA_PERSIST_DIR

COLLECTION_NAME = "rag_docs"


class OllamaEmbeddings:
    """LangChain-compatible embeddings wrapper for Ollama."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from indexing.embedder import embed_documents
        return embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        from indexing.embedder import embed_documents
        return embed_documents([text])[0]


def get_chroma() -> Chroma:
    """Return the Chroma collection. Raises ValueError if empty."""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=OllamaEmbeddings(),
    )
    if store._collection.count() == 0:
        raise ValueError("向量库为空，请先上传文档")
    return store


def add_to_store(docs: list) -> int:
    """Embed and store documents. Returns number of chunks added."""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=OllamaEmbeddings(),
    )
    store.add_documents(docs)
    return store._collection.count()


def get_store_size() -> int:
    """Return total number of chunks in the collection."""
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        col = client.get_collection(COLLECTION_NAME)
        return col.count()
    except Exception:
        return 0
