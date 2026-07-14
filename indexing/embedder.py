import requests
from config import EMBEDDING_MODEL, OLLAMA_BASE_URL


def check_ollama() -> bool:
    """检查 Ollama 是否运行且已拉取所需模型。"""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code != 200:
            return False
        models = [m["name"] for m in resp.json().get("models", [])]
        return EMBEDDING_MODEL in models
    except requests.RequestException:
        return False


def embed_documents(texts: list[str]) -> list[list[float]]:
    """使用 Ollama BGE-M3 将文本列表向量化，返回向量列表。"""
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
