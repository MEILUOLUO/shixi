import streamlit as st
from retrieval.retriever import hybrid_search
from retrieval.reranker import rerank
from generation.generator import generate_answer_stream
from indexing.store import get_store_size


@st.cache_data(ttl=10)
def _cached_store_size():
    return get_store_size()


def render_chat_page():
    st.title("💬 智能问答")

    if _cached_store_size() == 0:
        st.warning("⚠️ 向量库为空，请先在「文档管理」页面上传文档并构建索引")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("输入你的问题..."):
        if not prompt.strip():
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("检索中..."):
                try:
                    candidates = hybrid_search(prompt)
                except ValueError:
                    st.error("向量库为空，请先上传文档")
                    return

            if not candidates:
                st.info("当前文档中未找到相关信息。")
                st.session_state.messages.append(
                    {"role": "assistant", "content": "当前文档中未找到相关信息。"}
                )
                return

            with st.spinner("重排序中..."):
                top_docs = rerank(prompt, candidates)

            # 展示检索到的片段
            with st.expander("🔍 检索到的片段", expanded=False):
                for i, doc in enumerate(top_docs, 1):
                    src = doc.metadata.get("source", "未知")
                    page = doc.metadata.get("page", "")
                    label = f"{src} 第{page}页" if page else src
                    st.caption(f"📄 片段 {i} — {label}")
                    st.text(doc.page_content)
                    if i < len(top_docs):
                        st.divider()

            stream = generate_answer_stream(prompt, top_docs, st.session_state.messages[:-1])
            answer = st.write_stream(stream)
            st.session_state.messages.append({"role": "assistant", "content": answer})
