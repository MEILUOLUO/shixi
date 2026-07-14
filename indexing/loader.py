from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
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
