# RAG 智能文档查询

基于 RAG 架构的本地智能文档问答系统。

## 快速开始

1. 激活 conda 环境: `conda activate rag`
2. 安装依赖: `pip install -r requirements.txt`
3. 设置 API Key: `set DEEPSEEK_API_KEY=sk-xxx` (Windows) 或 `export DEEPSEEK_API_KEY=sk-xxx`
4. 启动 Ollama 并拉取模型: `ollama pull bge-m3:latest`
5. 运行: `streamlit run app.py`

## 功能

- 上传 PDF/Word 文档，自动解析、分割、向量化存入 Chroma
- 自然语言提问，混合检索（语义 + 关键字）+ DeepSeek Rerank + LLM 生成
- 答案附带原文引用溯源

## 项目结构

| 目录 | 职责 |
|------|------|
| `indexing/` | 文档加载、分割、向量化、入库 |
| `retrieval/` | 混合检索、Rerank 重排 |
| `generation/` | Prompt 模板、DeepSeek 生成 |
| `ui/` | Streamlit 页面 |

## 运行测试

```bash
pytest tests/ -v
```
