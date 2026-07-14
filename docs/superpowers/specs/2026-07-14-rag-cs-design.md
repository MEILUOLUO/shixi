# RAG 智能文档查询系统 — 设计文档

**日期**: 2026-07-14
**状态**: 待 review

---

## 1. 概述

基于 RAG（检索增强生成）的智能文档查询系统，支持上传 PDF/Word 文档，构建本地向量索引，通过自然语言提问获取带原文引用的答案。

**使用场景**: 个人/小团队文档查询
**部署方式**: 单机，Streamlit 本地启动
**运行环境**: conda 环境 `rag`（`C:\Users\lianxiang\.conda\envs\rag`）
**编码原则**: 代码简洁明了，不过度抽象

---

## 2. 技术选型

| 组件 | 选型 | 说明 |
|------|------|------|
| UI 框架 | Streamlit | 单机 Web 界面，两页切换 |
| 文档加载 | LangChain Loader (PyMuPDF + python-docx) | PDF/Word → Document 对象 |
| 文本分割 | RecursiveCharacterTextSplitter | chunk_size=500, overlap=50 |
| 嵌入模型 | Ollama bge-m3:latest | 本地运行，无需 API 费用 |
| 向量库 | Chroma | 本地持久化到 data/chroma_db/ |
| 关键字检索 | BM25 / jieba | 与语义检索加权混合 |
| Rerank | DeepSeek API | 重排候选文本块 |
| LLM 生成 | DeepSeek API (deepseek-chat) | 结合上下文生成回答 |

---

## 3. 项目结构

```
rag-cs/
├── app.py                    # Streamlit 入口，侧边栏切换页面
├── config.py                 # 所有配置集中管理，API Key 从环境变量读取
├── indexing/                 # 索引构建阶段
│   ├── __init__.py
│   ├── loader.py             # 文档加载 + MD5 查重
│   ├── splitter.py           # 文本分割
│   ├── embedder.py           # Ollama BGE-M3 向量化（含连接预检）
│   └── store.py              # Chroma 向量入库（含幂等检查）
├── retrieval/                # 查询推理阶段
│   ├── __init__.py
│   ├── retriever.py          # 语义 + 关键字混合检索
│   └── reranker.py           # DeepSeek Rerank 重排
├── generation/               # LLM 生成
│   ├── __init__.py
│   └── generator.py          # DeepSeek API 调用 + Prompt 模板
├── ui/                       # Streamlit 页面（纯渲染，无业务逻辑）
│   ├── __init__.py
│   ├── upload_page.py        # 文档上传 & 索引管理
│   └── chat_page.py          # 对话查询
├── utils/
│   ├── __init__.py
│   └── hash_utils.py         # MD5 计算
├── tests/
│   ├── test_loader.py
│   ├── test_splitter.py
│   ├── test_embedder.py
│   ├── test_retriever.py
│   ├── test_reranker.py
│   └── test_generator.py
├── data/                     # 运行时数据（gitignore）
│   ├── chroma_db/
│   └── uploaded/
├── requirements.txt
└── README.md
```

---

## 4. 数据流

### 4.1 索引构建（离线触发）

```
PDF/Word 上传
    │
    ▼ loader.py: 解析文件 → 计算 MD5 → 查重 → List[Document]
    │
    ▼ splitter.py: RecursiveCharacterTextSplitter → 带元数据的 Chunk
    │
    ▼ embedder.py: Ollama bge-m3 批量向量化 → List[List[float]]
    │
    ▼ store.py: Chroma.add_documents() → 持久化
```

### 4.2 查询生成（每次提问实时执行）

```
用户问题
    │
    ▼ retriever.py: 语义检索(K=10) + 关键字检索 → 加权融合(0.7/0.3) → Top-15
    │
    ▼ reranker.py: DeepSeek Rerank 重排 → Top-5 最终块
    │
    ▼ generator.py: 拼接 Prompt(System + context + 对话历史 + 问题) → DeepSeek → 答案+引用
```

### 4.3 对话历史

- 存储在 `st.session_state.messages`，刷新即清空
- 每次生成携带最近 5 轮对话历史
- 不做持久化

---

## 5. 配置设计

所有配置集中在 `config.py`，模块从中读取，不硬编码：

- **模型**: EMBEDDING_MODEL, LLM_MODEL, OLLAMA_BASE_URL, LLM_BASE_URL
- **分割**: CHUNK_SIZE=500, CHUNK_OVERLAP=50
- **检索**: SEMANTIC_TOP_K=10, HYBRID_TOP_K=15, RERANK_TOP_K=5
- **权重**: SEMANTIC_WEIGHT=0.7, KEYWORD_WEIGHT=0.3
- **对话**: MAX_HISTORY_ROUNDS=5
- **路径**: CHROMA_PERSIST_DIR, UPLOAD_DIR
- **安全**: API Key 从 `os.environ` 读取，不在代码中写死

---

## 6. Prompt 模板

```
System:
你是一个基于文档知识的智能助手。请根据以下参考资料回答用户问题。

规则：
1. 如果参考资料中包含答案，基于资料回答，并在末尾列出引用来源（文件名 + 页码）。
2. 如果参考资料不包含答案，请如实告知"当前文档中未找到相关信息"，不要编造。
3. 回答简洁，优先使用中文。

参考资料：
{context}

用户问题：{question}
```

---

## 7. 异常处理

| 环节 | 问题 | 处理 |
|------|------|------|
| 文档加载 | 文件损坏/格式不支持 | 捕获异常，提示具体文件名和原因，跳过继续 |
| MD5 查重 | 文件已索引 | 提示"该文件已索引，跳过" |
| 嵌入向量化 | Ollama 未启动/超时 | 预检连接，不可用时 UI 顶部红色提示 |
| 向量入库 | 写入失败 | 捕获异常，回滚本批次 |
| 检索 | Chroma 为空 | 提示"请先上传文档构建索引" |
| 检索 | 检索结果为空 | 直接返回"未找到相关信息"，不调 LLM |
| 生成 | API Key 无效/额度不足 | 捕获 HTTP 错误，显示可读信息 |

### 边界防护

- **超大文件**: 单文件 > 50MB 前端拒绝
- **空查询**: 提交前校验空白输入
- **对话历史**: 超过 5 轮截断
- **重复入库**: (文件名, chunk_id) 幂等检查

---

## 8. 测试策略

个人项目，测关键路径，不做 CI：

| 模块 | 类型 | 验证内容 |
|------|------|----------|
| loader | 单元 | 正常 PDF + 损坏文件，验证异常捕获 |
| splitter | 单元 | 验证 chunk 大小和 overlap |
| embedder | 集成 | 调用 Ollama，验证向量维度 |
| retriever | 集成 | 已知文本入库后查询，验证有结果 |
| reranker | 接口 | 验证排序合理性 |
| generator | 接口 | mock context，验证回答含引用 |
| 端到端 | 手动 | 上传 → 提问 → 检查引用溯源 |

运行方式: `pytest tests/`

---

## 9. 不做的

- 不接入外部搜索引擎（仅本地文档）
- 不支持多用户登录/权限
- 不做对话历史持久化
- 不做 GPU 加速 / 分布式
- 不对接 Slack/钉钉/飞书等 IM
