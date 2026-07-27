import os
import streamlit as st
from pathlib import Path
from config import UPLOAD_DIR
from indexing.loader import load_documents, get_indexed_files
from indexing.splitter import split_documents
from indexing.store import add_to_store, get_all_chunks, get_store_size

os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_FILE_SIZE_MB = 50


@st.cache_data(ttl=10)
def _cached_store_size():
    return get_store_size()


@st.cache_data(ttl=10)
def _cached_indexed_files():
    return get_indexed_files()


def render_upload_page():
    st.title("📁 文档管理")

    # Show indexed documents
    indexed = _cached_indexed_files()
    if indexed:
        st.subheader(f"已索引文档 ({len(indexed)})")
        for item in indexed:
            st.caption(f"📄 {item['filename']} — {item['indexed_at']}")
    else:
        st.caption("暂无已索引文档")

    st.metric("总文本块", _cached_store_size())

    chunks = get_all_chunks()
    if chunks and st.button("🔍 查看所有片段", use_container_width=True):
        for i, chunk in enumerate(chunks, 1):
            label = f"📄 {chunk['source']}"
            if chunk["page"]:
                label += f" 第{chunk['page']}页"
            with st.expander(f"片段 {i} — {label}"):
                st.text(chunk["content"])

    st.divider()

    # Check duplicates before upload
    existing_names = {item["filename"] for item in indexed}
    uploaded = st.file_uploader(
        "上传 PDF 或 Word 文件",
        type=["pdf", "docx", "doc"],
        accept_multiple_files=True,
    )

    if uploaded:
        new_files = []
        for file in uploaded:
            if file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                st.error(f"❌ {file.name} 超过 {MAX_FILE_SIZE_MB}MB 限制")
                continue
            if file.name in existing_names:
                st.warning(f"⏭️ {file.name} 已索引，跳过")
                continue
            save_path = Path(UPLOAD_DIR) / file.name
            with open(save_path, "wb") as f:
                f.write(file.getbuffer())
            st.info(f"已保存: {file.name}")
            new_files.append(file)

        if new_files and st.button("🔨 构建索引", use_container_width=True):
            filepaths = [str(Path(UPLOAD_DIR) / f.name) for f in new_files]
            with st.spinner("正在解析文档..."):
                docs = load_documents(filepaths)
            if not docs:
                st.warning("没有新文档需要索引（可能已存在或格式不支持）")
            else:
                with st.spinner(f"正在分割文本 ({len(docs)} 页)..."):
                    chunks = split_documents(docs)
                with st.spinner(f"正在向量化并入库 ({len(chunks)} 块)..."):
                    count = add_to_store(chunks)
                st.success(f"✅ 索引完成！共 {count} 个文本块")
                st.rerun()
