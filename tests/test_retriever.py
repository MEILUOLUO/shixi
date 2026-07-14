import chromadb
from langchain_core.documents import Document
from config import CHROMA_PERSIST_DIR
from indexing.store import add_to_store, COLLECTION_NAME
from retrieval.retriever import hybrid_search


def _reset():
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass


def test_hybrid_search_returns_results():
    _reset()
    docs = [
        Document(page_content="Python是一种广泛使用的编程语言", metadata={"source": "python.txt", "page": 1}),
        Document(page_content="Java是一种面向对象的编程语言", metadata={"source": "java.txt", "page": 1}),
    ]
    add_to_store(docs)
    results = hybrid_search("Python编程")
    assert len(results) > 0
    assert any("Python" in r[0].page_content for r in results)
    _reset()


def test_hybrid_search_empty_store():
    _reset()
    try:
        hybrid_search("test")
        assert False
    except ValueError:
        pass
