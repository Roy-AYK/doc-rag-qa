"""Chunk → embed → local vector JSON store → retrieve with citations.

Uses a pure-Python cosine store by default (Windows-friendly, no C++ build).
Set VECTOR_BACKEND=chroma only if chromadb is installed.
"""
from __future__ import annotations

import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

from embeddings import get_embedder

ROOT = Path(__file__).resolve().parents[1]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        if end >= n:
            break
        start = max(0, end - overlap)
    return chunks


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


class LocalVectorStore:
    """JSON-persisted embeddings + cosine search."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.items: list[dict[str, Any]] = []
        if self.path.exists():
            self.items = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.path.write_text(json.dumps(self.items), encoding="utf-8")

    def reset(self) -> None:
        self.items = []
        if self.path.exists():
            self.path.unlink()

    def count(self) -> int:
        return len(self.items)

    def add(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for i, doc_id in enumerate(ids):
            self.items.append(
                {
                    "id": doc_id,
                    "document": documents[i],
                    "embedding": embeddings[i],
                    "metadata": metadatas[i],
                }
            )
        self.save()

    def query(self, query_embedding: list[float], n_results: int) -> dict[str, Any]:
        scored = [
            (_cosine(query_embedding, row["embedding"]), row) for row in self.items
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[: max(1, n_results)]
        return {
            "documents": [[r["document"] for _, r in top]],
            "metadatas": [[r["metadata"] for _, r in top]],
            # distance-like: 1 - cosine
            "distances": [[1.0 - s for s, _ in top]],
        }


class RagStore:
    def __init__(self) -> None:
        data_dir = Path(os.getenv("CHROMA_PATH", str(ROOT / "data" / "chroma")))
        data_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = os.getenv("COLLECTION_NAME", "doc_rag")
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "80"))
        self.top_k = int(os.getenv("TOP_K", "4"))
        self.embedder, self.backend = get_embedder()
        self._local = LocalVectorStore(data_dir / f"{self.collection_name}.json")
        self._chroma = None
        if (os.getenv("VECTOR_BACKEND") or "local").lower() == "chroma":
            import chromadb

            client = chromadb.PersistentClient(path=str(data_dir))
            self._chroma = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    @property
    def collection(self) -> Any:
        return self

    def count(self) -> int:
        if self._chroma is not None:
            return self._chroma.count()
        return self._local.count()

    def reset(self) -> None:
        self._local.reset()
        if self._chroma is not None:
            # recreate by deleting via client is awkward; clear by new name not needed for demo
            pass

    def ingest_file(self, path: Path) -> dict[str, Any]:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(raw, self.chunk_size, self.chunk_overlap)
        if not chunks:
            return {"file": path.name, "chunks": 0}
        embeddings = self.embedder.embed_documents(chunks)
        ids = [f"{path.stem}-{uuid.uuid4().hex[:8]}-{i}" for i in range(len(chunks))]
        metadatas = [
            {"source": path.name, "chunk_index": i, "path": str(path.name)}
            for i in range(len(chunks))
        ]
        if self._chroma is not None:
            self._chroma.add(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        else:
            self._local.add(ids, chunks, embeddings, metadatas)
        return {"file": path.name, "chunks": len(chunks)}

    def ingest_paths(self, paths: list[Path]) -> list[dict[str, Any]]:
        return [self.ingest_file(p) for p in paths]

    def ask(self, question: str, top_k: int | None = None) -> dict[str, Any]:
        k = top_k or self.top_k
        q_emb = self.embedder.embed_query(question)
        if self._chroma is not None:
            result = self._chroma.query(
                query_embeddings=[q_emb],
                n_results=max(1, k),
                include=["documents", "metadatas", "distances"],
            )
        else:
            result = self._local.query(q_emb, n_results=max(1, k))
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        sources = []
        for i, doc in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            dist = dists[i] if i < len(dists) else None
            sources.append(
                {
                    "source": meta.get("source"),
                    "chunk_index": meta.get("chunk_index"),
                    "distance": dist,
                    "text": doc,
                }
            )
        answer = "\n\n".join(
            f"[{s['source']}#{s['chunk_index']}] {s['text'][:400]}" for s in sources
        ) or "No matching passages found."
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "embedding_backend": self.backend,
            "vector_backend": "chroma" if self._chroma else "local_json",
            "note": "Extractive RAG: answer is retrieved passages with citations.",
        }
