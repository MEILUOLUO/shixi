# 📚 RAG 智能文档查询

基于 RAG（Retrieval-Augmented Generation）的智能文档问答系统。上传 PDF / Word 文档后，使用自然语言提问，系统自动检索相关片段并由大模型生成回答。

## ✨ 功能

- **文档管理** — 上传 PDF / Word，自动解析、分块、向量化入库；MD5 去重，避免重复索引
- **混合检索** — 语义检索（BGE-M3 向量）+ BM25 关键词检索（jieba 分词），结果加权融合
- **DeepSeek 重排序** — 对候选片段按相关性重新排序，提升召回精度
- **流式生成** — 结合检索结果实时流式输出答案，附带引用来源
- **对话记忆** — 保留最近 5 轮对话历史，支持多轮追问

## 🏗️ 架构

```
用户提问 → 混合检索（语义 + BM25） → DeepSeek 重排序 → LLM 生成回答 → 流式输出
```

```
app.py                  # Streamlit 入口
├── ui/
│   ├── upload_page.py  # 文档管理页
│   └── chat_page.py    # 智能问答页
├── indexing/
│   ├── loader.py       # 文档加载（PDF / Word）
│   ├── splitter.py     # 文本分块
│   ├── embedder.py     # Ollama BGE-M3 向量化
│   └── store.py        # ChromaDB 读写
├── retrieval/
│   ├── retriever.py    # 混合检索
│   └── reranker.py     # 重排序
├── generation/
│   └── generator.py    # LLM 答案生成（流式）
├── utils/
│   └── hash_utils.py   # MD5 文件去重
├── config.py           # 全局配置
└── tests/              # 单元测试
```

## 🚀 快速开始

### 环境要求

- Python 3.10+
- [Ollama](https://ollama.com)（本地运行嵌入模型）

### 1. 安装依赖

```bash
pip install streamlit langchain langchain-chroma langchain-community langchain-text-splitters chromadb openai jieba rank-bm25 requests pymupdf docx2txt
```

### 2. 拉取嵌入模型

```bash
ollama pull bge-m3:latest
```

### 3. 设置 API Key

```bash
# Windows
set DEEPSEEK_API_KEY=sk-xxx

# macOS / Linux
export DEEPSEEK_API_KEY=sk-xxx
```

### 4. 启动

```bash
streamlit run app.py
```

浏览器打开 http://localhost:8501，在「文档管理」页上传文档并构建索引，然后切换到「智能问答」页开始提问。

## ⚙️ 配置

编辑 [config.py](config.py) 可调整参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `EMBEDDING_MODEL` | `bge-m3:latest` | Ollama 嵌入模型 |
| `LLM_MODEL` | `deepseek-v4-pro` | 对话生成模型 |
| `CHUNK_SIZE` | 400 | 文本分块大小 |
| `CHUNK_OVERLAP` | 50 | 分块重叠长度 |
| `SEMANTIC_TOP_K` | 9 | 语义检索召回数 |
| `HYBRID_TOP_K` | 15 | 混合检索返回数 |
| `RERANK_TOP_K` | 5 | 重排序后保留数 |
| `MAX_HISTORY_ROUNDS` | 5 | 对话历史轮数 |
