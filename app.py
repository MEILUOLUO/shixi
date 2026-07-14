import streamlit as st

st.set_page_config(page_title="RAG 智能文档查询", page_icon="📚", layout="wide")

# Import both pages upfront so Python caches modules — smooth switching
from ui.upload_page import render_upload_page
from ui.chat_page import render_chat_page

page = st.sidebar.radio("导航", ["📁 文档管理", "💬 智能问答"])

if page == "📁 文档管理":
    render_upload_page()
else:
    render_chat_page()
