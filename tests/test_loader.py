import hashlib
import tempfile
from pathlib import Path
from utils.hash_utils import compute_md5
from indexing.loader import load_documents


def test_compute_md5():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(b"hello world")
        path = f.name
    expected = hashlib.md5(b"hello world").hexdigest()
    assert compute_md5(path) == expected
    Path(path).unlink()


def test_load_corrupted_file(tmp_path):
    bad = tmp_path / "corrupted.pdf"
    bad.write_bytes(b"not a real pdf at all")
    docs = load_documents([str(bad)])
    assert docs == []


def test_skip_duplicate(tmp_path):
    txt = tmp_path / "test.txt"
    txt.write_text("hello world", encoding="utf-8")
    docs1 = load_documents([str(txt)])
    docs2 = load_documents([str(txt)])
    assert docs2 == []  # skipped by MD5 dedup
