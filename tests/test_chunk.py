from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from rag import chunk_text


def test_chunk_empty() -> None:
    assert chunk_text("", 100, 10) == []


def test_chunk_overlap() -> None:
    text = "a" * 120
    chunks = chunk_text(text, size=50, overlap=10)
    assert len(chunks) >= 2
    assert all(len(c) <= 50 for c in chunks)
