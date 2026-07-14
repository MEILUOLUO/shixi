import jieba
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from indexing.store import get_chroma
from config import SEMANTIC_TOP_K, HYBRID_TOP_K, SEMANTIC_WEIGHT, KEYWORD_WEIGHT


def _tokenize(text: str) -> list[str]:
    return list(jieba.cut(text))


def hybrid_search(query: str) -> list:
    """Semantic + keyword hybrid search. Returns top HYBRID_TOP_K (doc, score) tuples."""
    store = get_chroma()

    # Semantic search
    semantic_results = store.similarity_search_with_relevance_scores(query, k=SEMANTIC_TOP_K)

    # Build BM25 over all docs
    all_data = store.get()
    all_texts = all_data["documents"]
    all_metadatas = all_data["metadatas"]
    if not all_texts:
        raise ValueError("向量库为空，请先上传文档")

    tokenized = [_tokenize(t) for t in all_texts]
    bm25 = BM25Okapi(tokenized)
    kw_scores = bm25.get_scores(_tokenize(query))
    max_kw = max(kw_scores) if max(kw_scores) > 0 else 1
    kw_scores = [s / max_kw for s in kw_scores]

    # Fuse: match semantic results to keyword scores by text content
    seen = set()
    fused = []
    for doc, sem_score in semantic_results:
        text = doc.page_content
        seen.add(text)
        kw_s = 0.0
        for i, t in enumerate(all_texts):
            if t == text:
                kw_s = kw_scores[i]
                break
        combined = SEMANTIC_WEIGHT * sem_score + KEYWORD_WEIGHT * kw_s
        fused.append((doc, combined))

    # Add keyword-only top results not already in semantic results
    for i, text in enumerate(all_texts):
        if text not in seen and kw_scores[i] > 0.5:
            doc = Document(page_content=text, metadata=all_metadatas[i] or {})
            fused.append((doc, kw_scores[i]))

    fused.sort(key=lambda x: x[1], reverse=True)
    return fused[:HYBRID_TOP_K]
