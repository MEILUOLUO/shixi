from langchain_core.documents import Document
from generation.generator import generate_answer, _build_context


def test_build_context():
    docs = [
        Document(page_content="内容A", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="内容B", metadata={"source": "b.pdf", "page": 3}),
    ]
    ctx = _build_context(docs)
    assert "a.pdf" in ctx
    assert "b.pdf" in ctx
    assert "内容A" in ctx
    assert "内容B" in ctx


def test_generate_answer_no_context():
    answer = generate_answer("测试问题", [], [])
    assert "未找到相关信息" in answer
