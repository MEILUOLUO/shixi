import hashlib

def compute_md5(filepath: str) -> str:
    """返回文件的 MD5 十六进制摘要。"""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
