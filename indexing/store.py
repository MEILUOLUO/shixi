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
    """返回 Chroma 集合，为空时抛出 ValueError。"""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=OllamaEmbeddings(),
    )
    if store._collection.count() == 0:
        raise ValueError("向量库为空，请先上传文档")
    return store


def add_to_store(docs: list) -> int:
    """向量化并存储文档，返回已添加的文本块数量。"""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=OllamaEmbeddings(),
    )
    store.add_documents(docs)
    return store._collection.count()


def get_store_size() -> int:
    """返回集合中的文本块总数。"""
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        col = client.get_collection(COLLECTION_NAME)
        return col.count()
    except Exception:
        return 0
