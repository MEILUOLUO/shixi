from indexing.embedder import embed_documents, check_ollama


def test_check_ollama():
    # This test requires Ollama running
    assert check_ollama() is True


def test_embed_documents():
    texts = ["你好世界", "这是一段测试文本"]
    vectors = embed_documents(texts)
    assert len(vectors) == 2
    assert len(vectors[0]) == 1024  # BGE-M3 dimension
