import os

# ─── Paths ───
CHROMA_PERSIST_DIR = "data/chroma_db"
UPLOAD_DIR = "data/uploaded"

# ─── Models ───
EMBEDDING_MODEL = "bge-m3:latest"
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "deepseek-v4-pro"
LLM_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")


def check_api_key():
    """Raise if DEEPSEEK_API_KEY is not set."""
    if not LLM_API_KEY:
        raise RuntimeError(
            "未设置 DEEPSEEK_API_KEY 环境变量。\n"
            "请在终端执行: set DEEPSEEK_API_KEY=sk-xxx\n"
            "然后重新运行 streamlit run app.py"
        )
LLM_BASE_URL = "https://api.deepseek.com"

# ─── Text Split ───
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

# ─── Retrieval ───
SEMANTIC_TOP_K = 9
HYBRID_TOP_K = 15
RERANK_TOP_K = 5
SEMANTIC_WEIGHT = 0.6
KEYWORD_WEIGHT = 0.4

# ─── Chat ───
MAX_HISTORY_ROUNDS = 5

SYSTEM_PROMPT = """你是一个基于文档知识的智能助手。请根据以下参考资料回答用户问题。

规则：
1. 如果参考资料中包含答案，基于资料回答，并在末尾列出引用来源（文件名 + 页码）。
2. 如果参考资料不包含答案，请如实告知"当前文档中未找到相关信息"，不要编造。
3. 回答简洁，优先使用中文。

参考资料：
{context}"""
