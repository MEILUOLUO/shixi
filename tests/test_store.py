import chromadb
from langchain_core.documents import Document
from config import CHROMA_PERSIST_DIR
from indexing.store import add_to_store, get_chroma, get_store_size

COLLECTION_NAME = "rag_docs"


def _reset_chroma():
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass


def test_add_and_retrieve():
    _reset_chroma()
    docs = [Document(page_content="Python是一种编程语言", metadata={"source": "test.txt", "page": 1})]
    count = add_to_store(docs)
    assert count == 1


def test_get_chroma_raises_when_empty():
    _reset_chroma()
    try:
        get_chroma()
        assert False, "Should have raised"
    except ValueError:
        pass


def test_get_store_size():
    _reset_chroma()
    docs = [
        Document(page_content="Hello", metadata={"source": "a.txt", "page": 1}),
        Document(page_content="World", metadata={"source": "a.txt", "page": 1}),
    ]
    add_to_store(docs)
    assert get_store_size() == 2
    _reset_chroma()
