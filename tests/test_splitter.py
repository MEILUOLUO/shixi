from langchain_core.documents import Document
from indexing.splitter import split_documents


def test_split_documents():
    docs = [Document(page_content="Hello world. " * 200, metadata={"source": "test.txt"})]
    chunks = split_documents(docs)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.page_content) <= 500
    for c in chunks:
        assert c.metadata["source"] == "test.txt"
