import json
from datetime import datetime
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
from utils.hash_utils import compute_md5

INDEXED_JSON = "data/indexed.json"


def _load_indexed() -> dict:
    """加载已索引记录：{md5: {filename, indexed_at}}。"""
    try:
        with open(INDEXED_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_indexed(records: dict):
    with open(INDEXED_JSON, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def get_indexed_files() -> list[dict]:
    """返回已索引文件列表，按时间倒序排列。"""
    records = _load_indexed()
    items = [
        {"md5": md5, "filename": v["filename"], "indexed_at": v["indexed_at"]}
        for md5, v in records.items()
    ]
    items.sort(key=lambda x: x["indexed_at"], reverse=True)
    return items


def load_documents(filepaths: list[str]) -> list:
    """加载 PDF/Word 文件，按 MD5 跳过重复文件，跳过损坏文件。"""
    records = _load_indexed()
    docs = []
    for fp in filepaths:
        path = Path(fp)
        h = compute_md5(fp)
        if h in records:
            print(f"跳过重复文件: {path.name}")
            continue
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
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            records[h] = {"filename": path.name, "indexed_at": now}
            _save_indexed(records)
            print(f"已加载: {path.name} ({len(loaded)} 页)")
        except Exception as e:
            print(f"加载失败 {path.name}: {e}")
    return docs
