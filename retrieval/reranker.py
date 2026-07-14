from openai import OpenAI
from langchain_core.documents import Document
from config import LLM_API_KEY, LLM_BASE_URL, RERANK_TOP_K

_client = None


def _get_client():
    global _client
    if _client is None:
        from config import check_api_key
        check_api_key()
        _client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    return _client


def rerank(query: str, candidates: list) -> list:
    """Rerank candidates using DeepSeek. Returns top RERANK_TOP_K documents."""
    if len(candidates) <= RERANK_TOP_K:
        return [c[0] for c in candidates]

    doc_texts = "\n---\n".join(
        f"[{i}] {doc.page_content[:200]}"
        for i, (doc, _) in enumerate(candidates)
    )
    prompt = (
        f"请根据用户问题，对以下文档片段按相关性从高到低排序，"
        f"返回最相关的 {RERANK_TOP_K} 个片段的编号(用逗号分隔，如: 3,0,5,1,2):\n\n"
        f"问题: {query}\n\n文档片段:\n{doc_texts}"
    )
    resp = _get_client().chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=50,
    )
    content = resp.choices[0].message.content.strip()
    indices = []
    for token in content.replace("，", ",").split(","):
        try:
            idx = int(token.strip())
            if 0 <= idx < len(candidates):
                indices.append(idx)
        except ValueError:
            continue
    if not indices:
        return [c[0] for c in candidates[:RERANK_TOP_K]]
    return [candidates[i][0] for i in indices[:RERANK_TOP_K]]
