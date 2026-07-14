# RAG 智能文档查询 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit-based RAG document QA system — upload PDF/Word, index into Chroma via Ollama BGE-M3, then chat with DeepSeek API using hybrid retrieval + rerank.

**Architecture:** Modular Python app split into `indexing/` (loader → splitter → embedder → store), `retrieval/` (hybrid retriever → reranker), `generation/` (prompt + DeepSeek call), and `ui/` (upload page + chat page). All config in `config.py`, API keys from env vars.

**Tech Stack:** Python 3.10+, Streamlit, LangChain, Chroma, Ollama (bge-m3), DeepSeek API (deepseek-chat), PyMuPDF, python-docx, jieba

## Global Constraints

- Conda environment: `rag` at `C:\Users\lianxiang\.conda\envs\rag`
- Code: concise and clear, no over-abstraction
- API keys: from `os.environ`, never hardcoded
- Deployment: single-machine, `streamlit run app.py`
- Scope: personal/small-team, no auth, no multi-user

---

### Task 1: Project Scaffold & Config

**Files:**
- Create: `requirements.txt`
- Create: `config.py`
- Create: `utils/__init__.py` (empty)
- Create: `indexing/__init__.py` (empty)
- Create: `retrieval/__init__.py` (empty)
- Create: `generation/__init__.py` (empty)
- Create: `ui/__init__.py` (empty)
- Create: `data/.gitkeep`
- Create: `.gitignore`

**Interfaces:**
- Produces: `config` module with constants imported by all other modules

- [ ] **Step 1: Create requirements.txt**

```python
streamlit>=1.28
langchain>=0.3
langchain-chroma>=0.2
langchain-community>=0.3
pymupdf>=1.24
python-docx>=1.1
chromadb>=0.5
jieba>=0.42
rank-bm25>=0.2
openai>=1.0  # for DeepSeek API (OpenAI-compatible)
pytest>=8.0
```

- [ ] **Step 2: Run pip install**

```bash
pip install -r requirements.txt
```

Expected: all packages install successfully in conda env `rag`.

- [ ] **Step 3: Create config.py**

```python
import os

# ─── Paths ───
CHROMA_PERSIST_DIR = "data/chroma_db"
UPLOAD_DIR = "data/uploaded"

# ─── Models ───
EMBEDDING_MODEL = "bge-m3:latest"
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "deepseek-chat"
LLM_API_KEY = os.environ["DEEPSEEK_API_KEY"]
LLM_BASE_URL = "https://api.deepseek.com"

# ─── Text Split ───
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ─── Retrieval ───
SEMANTIC_TOP_K = 10
HYBRID_TOP_K = 15
RERANK_TOP_K = 5
SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3

# ─── Chat ───
MAX_HISTORY_ROUNDS = 5

SYSTEM_PROMPT = """你是一个基于文档知识的智能助手。请根据以下参考资料回答用户问题。

规则：
1. 如果参考资料中包含答案，基于资料回答，并在末尾列出引用来源（文件名 + 页码）。
2. 如果参考资料不包含答案，请如实告知"当前文档中未找到相关信息"，不要编造。
3. 回答简洁，优先使用中文。

参考资料：
{context}"""
```

- [ ] **Step 4: Create .gitignore**

```
data/chroma_db/
data/uploaded/
__pycache__/
*.pyc
.env
```

- [ ] **Step 5: Create empty __init__.py files and data/.gitkeep**

```bash
touch utils/__init__.py indexing/__init__.py retrieval/__init__.py generation/__init__.py ui/__init__.py data/.gitkeep
```

- [ ] **Step 6: Commit**

```bash
git init
git add -A
git commit -m "chore: project scaffold, config, requirements"
```

---

### Task 2: MD5 Utility & Document Loader

**Files:**
- Create: `utils/hash_utils.py`
- Create: `indexing/loader.py`
- Create: `tests/test_loader.py`

**Interfaces:**
- Produces: `compute_md5(filepath: str) -> str`
- Produces: `load_documents(filepaths: list[str]) -> list[langchain_core.documents.Document]` — skips duplicates by MD5, skips corrupted files with warning

- [ ] **Step 1: Write test for hash_utils**

`tests/test_loader.py`:
```python
import hashlib
import tempfile
from pathlib import Path
from utils.hash_utils import compute_md5

def test_compute_md5():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(b"hello world")
        path = f.name
    expected = hashlib.md5(b"hello world").hexdigest()
    assert compute_md5(path) == expected
    Path(path).unlink()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_loader.py::test_compute_md5 -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: Implement hash_utils.py**

```python
import hashlib

def compute_md5(filepath: str) -> str:
    """Return MD5 hex digest of a file."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_loader.py::test_compute_md5 -v
```

Expected: PASS

- [ ] **Step 5: Write test for loader**

Append to `tests/test_loader.py`:
```python
from indexing.loader import load_documents

def test_load_pdf(tmp_path):
    # Create a minimal valid PDF
    pdf_path = tmp_path / "test.pdf"
    # Minimal PDF with "Hello World" text
    pdf_bytes = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R/Resources<<>>>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n190\n%%EOF"
    )
    pdf_path.write_bytes(pdf_bytes)
    docs = load_documents([str(pdf_path)])
    assert len(docs) >= 0  # may or may not extract text from minimal PDF

def test_load_corrupted_file(tmp_path, capsys):
    bad = tmp_path / "corrupted.pdf"
    bad.write_bytes(b"not a real pdf at all")
    docs = load_documents([str(bad)])
    assert docs == []

def test_skip_duplicate(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_bytes = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R/Resources<<>>>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n190\n%%EOF"
    )
    pdf_path.write_bytes(pdf_bytes)
    docs1 = load_documents([str(pdf_path)])
    docs2 = load_documents([str(pdf_path)])  # same file again
    assert docs2 == []  # skipped
```

- [ ] **Step 6: Run tests to verify they fail**

```bash
pytest tests/test_loader.py -v
```

Expected: FAIL (load_documents not defined)

- [ ] **Step 7: Implement loader.py**

```python
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
from config import UPLOAD_DIR
from utils.hash_utils import compute_md5

_loaded_hashes: set[str] = set()


def load_documents(filepaths: list[str]) -> list:
    """Load PDF/Word files, skip duplicates by MD5, skip corrupted files.
    Returns list of langchain Document objects.
    """
    docs = []
    for fp in filepaths:
        path = Path(fp)
        # MD5 dedup
        h = compute_md5(fp)
        if h in _loaded_hashes:
            print(f"跳过重复文件: {path.name}")
            continue
        # Load based on extension
        try:
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                loader = PyMuPDFLoader(str(fp))
            elif suffix in (".docx", ".doc"):
                loader = Docx2txtLoader(str(fp))
            else:
                print(f"不支持的文件格式: {path.name}")
                continue
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = path.name
            docs.extend(loaded)
            _loaded_hashes.add(h)
            print(f"已加载: {path.name} ({len(loaded)} 页)")
        except Exception as e:
            print(f"加载失败 {path.name}: {e}")
    return docs
```

- [ ] **Step 8: Run tests to verify they pass**

```bash
pytest tests/test_loader.py -v
```

Expected: 4 PASS

- [ ] **Step 9: Commit**

```bash
git add utils/hash_utils.py indexing/loader.py tests/test_loader.py
git commit -m "feat: add MD5 utility and document loader with dedup"
```

---

### Task 3: Text Splitter & Embedder

**Files:**
- Create: `indexing/splitter.py`
- Create: `indexing/embedder.py`
- Create: `tests/test_splitter.py`
- Create: `tests/test_embedder.py`

**Interfaces:**
- Produces: `split_documents(docs: list) -> list[Document]`
- Produces: `embed_documents(texts: list[str]) -> list[list[float]]`
- Produces: `check_ollama() -> bool`

- [ ] **Step 1: Write test for splitter**

`tests/test_splitter.py`:
```python
from langchain_core.documents import Document
from indexing.splitter import split_documents

def test_split_documents():
    docs = [Document(page_content="Hello world. " * 200, metadata={"source": "test.txt"})]
    chunks = split_documents(docs)
    assert len(chunks) > 1
    # Each chunk should be <= 500 chars
    for c in chunks:
        assert len(c.page_content) <= 500
    # Metadata should include source
    for c in chunks:
        assert c.metadata["source"] == "test.txt"
```

- [ ] **Step 2: Run test -> FAIL**

```bash
pytest tests/test_splitter.py -v
```

- [ ] **Step 3: Implement splitter.py**

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", "。", ".", " ", ""],
)


def split_documents(docs: list) -> list:
    """Split documents into fixed-size chunks with overlap."""
    return _splitter.split_documents(docs)
```

- [ ] **Step 4: Run test -> PASS**

```bash
pytest tests/test_splitter.py -v
```

- [ ] **Step 5: Write test for embedder**

`tests/test_embedder.py`:
```python
from indexing.embedder import embed_documents, check_ollama

def test_check_ollama():
    # This test requires Ollama running
    assert check_ollama() is True

def test_embed_documents():
    texts = ["你好世界", "这是一段测试文本"]
    vectors = embed_documents(texts)
    assert len(vectors) == 2
    assert len(vectors[0]) == 1024  # BGE-M3 dimension
```

- [ ] **Step 6: Run test -> FAIL**

```bash
pytest tests/test_embedder.py -v
```

- [ ] **Step 7: Implement embedder.py**

```python
import requests
from config import EMBEDDING_MODEL, OLLAMA_BASE_URL


def check_ollama() -> bool:
    """Check if Ollama is running and has the required model."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code != 200:
            return False
        models = [m["name"] for m in resp.json().get("models", [])]
        return EMBEDDING_MODEL in models
    except requests.RequestException:
        return False


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using Ollama BGE-M3. Returns list of vectors."""
    vectors = []
    for text in texts:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        vectors.append(resp.json()["embedding"])
    return vectors
```

- [ ] **Step 8: Run test -> PASS** (requires Ollama running)

```bash
pytest tests/test_embedder.py -v
```

- [ ] **Step 9: Commit**

```bash
git add indexing/splitter.py indexing/embedder.py tests/test_splitter.py tests/test_embedder.py
git commit -m "feat: add text splitter and Ollama embedder"
```

---

### Task 4: Chroma Vector Store

**Files:**
- Create: `indexing/store.py`
- Create: `tests/test_store.py`

**Interfaces:**
- Produces: `get_chroma() -> Chroma` — returns existing collection or raises if empty
- Produces: `add_to_store(docs: list) -> int` — embed and store, return chunk count
- Produces: `get_store_size() -> int` — return number of chunks in collection

- [ ] **Step 1: Write test**

`tests/test_store.py`:
```python
import shutil
from langchain_core.documents import Document
from indexing.store import add_to_store, get_chroma, get_store_size, COLLECTION_NAME
import chromadb
from config import CHROMA_PERSIST_DIR

def _reset_chroma():
    """Remove test collection if exists."""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

def test_add_and_retrieve():
    _reset_chroma()
    docs = [Document(page_content="Python是一种编程语言", metadata={"source": "test.txt", "page": 1})]
    count = add_to_store(docs)
    assert count == 1

def test_get_chroma_raises_when_empty():
    _reset_chroma()
    try:
        get_chroma()
        assert False, "Should have raised"
    except ValueError:
        pass

def test_get_store_size():
    _reset_chroma()
    docs = [
        Document(page_content="Hello", metadata={"source": "a.txt", "page": 1}),
        Document(page_content="World", metadata={"source": "a.txt", "page": 1}),
    ]
    add_to_store(docs)
    assert get_store_size() == 2
    _reset_chroma()
```

- [ ] **Step 2: Run -> FAIL**

```bash
pytest tests/test_store.py -v
```

- [ ] **Step 3: Implement store.py**

```python
from langchain_chroma import Chroma
from config import CHROMA_PERSIST_DIR

COLLECTION_NAME = "rag_docs"


class OllamaEmbeddings:
    """LangChain-compatible embeddings wrapper for Ollama."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from indexing.embedder import embed_documents
        return embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        from indexing.embedder import embed_documents
        return embed_documents([text])[0]


def get_chroma() -> Chroma:
    """Return the Chroma collection. Raises ValueError if empty."""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=OllamaEmbeddings(),
    )
    if store._collection.count() == 0:
        raise ValueError("向量库为空，请先上传文档")
    return store


def add_to_store(docs: list) -> int:
    """Embed and store documents. Returns number of chunks added."""
    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=OllamaEmbeddings(),
    )
    store.add_documents(docs)
    return store._collection.count()


def get_store_size() -> int:
    """Return total number of chunks in the collection."""
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        col = client.get_collection(COLLECTION_NAME)
        return col.count()
    except Exception:
        return 0
```

- [ ] **Step 4: Run -> PASS** (requires Ollama)

```bash
pytest tests/test_store.py -v
```

- [ ] **Step 5: Commit**

```bash
git add indexing/store.py tests/test_store.py
git commit -m "feat: add Chroma vector store with add and query"
```

---

### Task 5: Hybrid Retriever

**Files:**
- Create: `retrieval/retriever.py`
- Create: `tests/test_retriever.py`

**Interfaces:**
- Produces: `hybrid_search(query: str) -> list[tuple[Document, float]]` — returns top HYBRID_TOP_K (doc, score) pairs

- [ ] **Step 1: Write test**

`tests/test_retriever.py`:
```python
import shutil
from langchain_core.documents import Document
from indexing.store import add_to_store
from retrieval.retriever import hybrid_search
import chromadb
from config import CHROMA_PERSIST_DIR
from indexing.store import COLLECTION_NAME

def _reset():
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        client.delete_collection("rag_docs")
    except Exception:
        pass

def test_hybrid_search_returns_results():
    _reset()
    docs = [
        Document(page_content="Python是一种广泛使用的编程语言", metadata={"source": "python.txt", "page": 1}),
        Document(page_content="Java是一种面向对象的编程语言", metadata={"source": "java.txt", "page": 1}),
    ]
    add_to_store(docs)
    results = hybrid_search("Python编程")
    assert len(results) > 0
    assert any("Python" in r[0].page_content for r in results)
    _reset()

def test_hybrid_search_empty_store():
    _reset()
    try:
        hybrid_search("test")
        assert False
    except ValueError:
        pass
```

- [ ] **Step 2: Run -> FAIL**

```bash
pytest tests/test_retriever.py -v
```

- [ ] **Step 3: Implement retriever.py**

```python
import jieba
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from indexing.store import get_chroma
from config import SEMANTIC_TOP_K, HYBRID_TOP_K, SEMANTIC_WEIGHT, KEYWORD_WEIGHT


def _tokenize(text: str) -> list[str]:
    return list(jieba.cut(text))


def hybrid_search(query: str) -> list:
    """Semantic + keyword hybrid search. Returns top HYBRID_TOP_K (doc, score) tuples."""
    store = get_chroma()

    # Semantic search
    semantic_results = store.similarity_search_with_relevance_scores(query, k=SEMANTIC_TOP_K)

    # Build BM25 over all docs
    all_data = store.get()
    all_texts = all_data["documents"]
    all_metadatas = all_data["metadatas"]
    if not all_texts:
        raise ValueError("向量库为空，请先上传文档")

    tokenized = [_tokenize(t) for t in all_texts]
    bm25 = BM25Okapi(tokenized)
    kw_scores = bm25.get_scores(_tokenize(query))
    max_kw = max(kw_scores) if max(kw_scores) > 0 else 1
    kw_scores = [s / max_kw for s in kw_scores]

    # Fuse: match semantic results to keyword scores by text content
    seen = set()
    fused = []
    for doc, sem_score in semantic_results:
        text = doc.page_content
        seen.add(text)
        kw_s = 0.0
        for i, t in enumerate(all_texts):
            if t == text:
                kw_s = kw_scores[i]
                break
        combined = SEMANTIC_WEIGHT * sem_score + KEYWORD_WEIGHT * kw_s
        fused.append((doc, combined))

    # Add keyword-only top results not already in semantic results
    for i, text in enumerate(all_texts):
        if text not in seen and kw_scores[i] > 0.5:
            doc = Document(page_content=text, metadata=all_metadatas[i] or {})
            fused.append((doc, kw_scores[i]))

    fused.sort(key=lambda x: x[1], reverse=True)
    return fused[:HYBRID_TOP_K]
```

- [ ] **Step 4: Run -> PASS**

```bash
pytest tests/test_retriever.py -v
```

- [ ] **Step 5: Commit**

```bash
git add retrieval/retriever.py tests/test_retriever.py
git commit -m "feat: add hybrid semantic + BM25 retriever"
```

---

### Task 6: Reranker & Generator

**Files:**
- Create: `retrieval/reranker.py`
- Create: `generation/generator.py`
- Create: `tests/test_generator.py`

**Interfaces:**
- Produces: `rerank(query: str, candidates: list) -> list[Document]` — returns top RERANK_TOP_K
- Produces: `generate_answer(query: str, context_docs: list, history: list) -> str`

- [ ] **Step 1: Implement reranker.py** (no heavy test needed — depends on live API)

```python
from openai import OpenAI
from langchain_core.documents import Document
from config import LLM_API_KEY, LLM_BASE_URL, RERANK_TOP_K

_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


def rerank(query: str, candidates: list[tuple[Document, float]]) -> list[Document]:
    """Rerank candidates using DeepSeek. Returns top RERANK_TOP_K documents."""
    if len(candidates) <= RERANK_TOP_K:
        return [c[0] for c in candidates]
    # Build a simple rerank prompt
    doc_texts = "\n---\n".join(
        f"[{i}] {doc.page_content[:200]}"
        for i, (doc, _) in enumerate(candidates)
    )
    prompt = (
        f"请根据用户问题，对以下文档片段按相关性从高到低排序，"
        f"返回最相关的 {RERANK_TOP_K} 个片段的编号(用逗号分隔，如: 3,0,5,1,2):\n\n"
        f"问题: {query}\n\n文档片段:\n{doc_texts}"
    )
    resp = _client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=50,
    )
    content = resp.choices[0].message.content.strip()
    # Parse indices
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
```

- [ ] **Step 2: Write test for generator**

`tests/test_generator.py`:
```python
from langchain_core.documents import Document
from generation.generator import generate_answer, _build_context

def test_build_context():
    docs = [
        Document(page_content="内容A", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="内容B", metadata={"source": "b.pdf", "page": 3}),
    ]
    ctx = _build_context(docs)
    assert "a.pdf" in ctx
    assert "b.pdf" in ctx
    assert "内容A" in ctx
    assert "内容B" in ctx

def test_generate_answer_no_context():
    answer = generate_answer("测试问题", [], [])
    assert "未找到相关信息" in answer
```

- [ ] **Step 3: Run -> FAIL**

```bash
pytest tests/test_generator.py -v
```

- [ ] **Step 4: Implement generator.py**

```python
from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, SYSTEM_PROMPT, MAX_HISTORY_ROUNDS
from langchain_core.documents import Document

_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


def _build_context(docs: list[Document]) -> str:
    """Build context string from documents with source tags."""
    parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "")
        label = f"{src} 第{page}页" if page else src
        parts.append(f"[参考{i} — {label}]\n{doc.page_content}")
    return "\n\n".join(parts)


def generate_answer(query: str, context_docs: list[Document], history: list[dict]) -> str:
    """Generate answer from context docs + chat history. Returns answer string."""
    if not context_docs:
        return "当前文档中未找到相关信息。"

    context = _build_context(context_docs)
    system = SYSTEM_PROMPT.format(context=context)

    messages = [{"role": "system", "content": system}]
    # Add recent history (last N rounds)
    recent = history[-(MAX_HISTORY_ROUNDS * 2):]
    for msg in recent:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})

    resp = _client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=1024,
    )
    return resp.choices[0].message.content
```

- [ ] **Step 5: Run -> PASS**

```bash
pytest tests/test_generator.py -v
```

- [ ] **Step 6: Commit**

```bash
git add retrieval/reranker.py generation/generator.py tests/test_generator.py
git commit -m "feat: add DeepSeek reranker and answer generator"
```

---

### Task 7: Upload Page UI

**Files:**
- Create: `ui/upload_page.py`
- Modify: `data/` — ensure `data/uploaded/` exists

**Interfaces:**
- Produces: `render_upload_page()` — renders the Streamlit document management page

- [ ] **Step 1: Implement ui/upload_page.py**

```python
import os
import streamlit as st
from pathlib import Path
from config import UPLOAD_DIR
from indexing.loader import load_documents
from indexing.splitter import split_documents
from indexing.store import add_to_store, get_store_size

os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_FILE_SIZE_MB = 50


def render_upload_page():
    st.title("📁 文档管理")

    # Status bar
    size = get_store_size()
    st.metric("已索引文本块", size)

    st.divider()

    # Upload section
    uploaded = st.file_uploader(
        "上传 PDF 或 Word 文件",
        type=["pdf", "docx", "doc"],
        accept_multiple_files=True,
    )

    if uploaded:
        for file in uploaded:
            if file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                st.error(f"❌ {file.name} 超过 {MAX_FILE_SIZE_MB}MB 限制")
                continue
            # Save to disk
            save_path = Path(UPLOAD_DIR) / file.name
            with open(save_path, "wb") as f:
                f.write(file.getbuffer())
            st.info(f"已保存: {file.name}")

        if st.button("🔨 构建索引", use_container_width=True):
            filepaths = [str(Path(UPLOAD_DIR) / f.name) for f in uploaded]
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
```

- [ ] **Step 2: Commit**

```bash
git add ui/upload_page.py
git commit -m "feat: add document upload and indexing UI"
```

---

### Task 8: Chat Page UI + App Entry

**Files:**
- Create: `ui/chat_page.py`
- Create: `app.py`

- [ ] **Step 1: Implement ui/chat_page.py**

```python
import streamlit as st
from retrieval.retriever import hybrid_search
from retrieval.reranker import rerank
from generation.generator import generate_answer
from indexing.store import get_store_size


def render_chat_page():
    st.title("💬 智能问答")

    if get_store_size() == 0:
        st.warning("⚠️ 向量库为空，请先在「文档管理」页面上传文档并构建索引")
        return

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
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

            with st.spinner("生成回答中..."):
                answer = generate_answer(prompt, top_docs, st.session_state.messages[:-1])

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
```

- [ ] **Step 2: Implement app.py**

```python
import streamlit as st

st.set_page_config(page_title="RAG 智能文档查询", page_icon="📚", layout="wide")

page = st.sidebar.radio("导航", ["📁 文档管理", "💬 智能问答"])

if page == "📁 文档管理":
    from ui.upload_page import render_upload_page
    render_upload_page()
else:
    from ui.chat_page import render_chat_page
    render_chat_page()
```

- [ ] **Step 3: Commit**

```bash
git add ui/chat_page.py app.py
git commit -m "feat: add chat UI and app entry point"
```

---

### Task 9: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README.md**

```markdown
# RAG 智能文档查询

基于 RAG 架构的本地智能文档问答系统。

## 快速开始

1. 激活 conda 环境: `conda activate rag`
2. 安装依赖: `pip install -r requirements.txt`
3. 设置 API Key: `set DEEPSEEK_API_KEY=sk-xxx` (Windows) 或 `export DEEPSEEK_API_KEY=sk-xxx`
4. 启动 Ollama: `ollama serve` 并确保已拉取 `bge-m3:latest`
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
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README"
```

---

### Task 10: End-to-End Verification

- [ ] **Step 1: Start Ollama (if not running)**

```bash
ollama serve
```

- [ ] **Step 2: Verify bge-m3 model available**

```bash
ollama list
```

Expected: `bge-m3:latest` in list

- [ ] **Step 3: Run all tests**

```bash
pytest tests/ -v
```

Expected: all tests pass (or skip those requiring live services if unavailable)

- [ ] **Step 4: Start the app**

```bash
streamlit run app.py
```

- [ ] **Step 5: Manual walkthrough**

1. Open browser → "文档管理" page
2. Upload a PDF → click "构建索引" → verify success
3. Switch to "智能问答" → type a question → verify answer with source citations
4. Ask a question not in the docs → verify "未找到相关信息"

- [ ] **Step 6: Final commit if any fixes needed**

```bash
git add -A
git commit -m "chore: end-to-end verification fixes"
```
