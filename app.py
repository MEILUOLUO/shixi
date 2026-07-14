import streamlit as st

st.set_page_config(page_title="RAG 智能文档查询", page_icon="📚", layout="wide")

page = st.sidebar.radio("导航", ["📁 文档管理", "💬 智能问答"])

if page == "📁 文档管理":
    from ui.upload_page import render_upload_page
    render_upload_page()
else:
    from ui.chat_page import render_chat_page
    render_chat_page()
