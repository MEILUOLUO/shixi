from openai import OpenAI
from langchain_core.documents import Document
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, SYSTEM_PROMPT, MAX_HISTORY_ROUNDS

_client = None


def _get_client():
    global _client
    if _client is None:
        from config import check_api_key
        check_api_key()
        _client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    return _client


def _build_context(docs: list[Document]) -> str:
    """Build context string from documents with source tags."""
    parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "")
        label = f"{src} 第{page}页" if page else src
        parts.append(f"[参考{i} — {label}]\n{doc.page_content}")
    return "\n\n".join(parts)


def _build_messages(query: str, context_docs: list[Document], history: list[dict]) -> list[dict]:
    """Build message list for LLM call."""
    context = _build_context(context_docs)
    system = SYSTEM_PROMPT.format(context=context)
    messages = [{"role": "system", "content": system}]
    recent = history[-(MAX_HISTORY_ROUNDS * 2):]
    for msg in recent:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})
    return messages


def generate_answer(query: str, context_docs: list[Document], history: list[dict]) -> str:
    """Generate answer from context docs + chat history. Returns answer string."""
    if not context_docs:
        return "当前文档中未找到相关信息。"

    messages = _build_messages(query, context_docs, history)
    resp = _get_client().chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=1024,
    )
    return resp.choices[0].message.content


def generate_answer_stream(query: str, context_docs: list[Document], history: list[dict]):
    """Stream answer tokens from context docs + chat history. Yields text chunks."""
    if not context_docs:
        yield "当前文档中未找到相关信息。"
        return

    messages = _build_messages(query, context_docs, history)
    stream = _get_client().chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=1024,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
