"""doc-rag-qa API: ingest + ask with citations."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import RagStore, ROOT

load_dotenv(ROOT / ".env")

SAMPLES = ROOT / "samples"
app = FastAPI(title="doc-rag-qa", version="1.0.0")
store = RagStore()


class AskBody(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = None


class IngestBody(BaseModel):
    reset: bool = False
    files: list[str] | None = None  # relative to samples/ ; default = all .md/.txt


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "embedding_backend": store.backend,
        "collection": store.collection_name,
        "count": store.collection.count(),
    }


@app.post("/ingest")
def ingest(body: IngestBody) -> dict:
    if body.reset:
        store.reset()
    if body.files:
        paths = [SAMPLES / f for f in body.files]
    else:
        paths = sorted(
            p
            for p in SAMPLES.iterdir()
            if p.is_file() and p.suffix.lower() in {".md", ".txt"}
        )
    missing = [str(p.name) for p in paths if not p.exists()]
    if missing:
        raise HTTPException(400, f"Missing sample files: {missing}")
    if not paths:
        raise HTTPException(400, "No sample files to ingest")
    results = store.ingest_paths(paths)
    return {
        "ingested": results,
        "total_chunks": sum(r["chunks"] for r in results),
        "collection_count": store.collection.count(),
        "embedding_backend": store.backend,
    }


@app.post("/ask")
def ask(body: AskBody) -> dict:
    if store.collection.count() == 0:
        raise HTTPException(400, "Empty index — POST /ingest first")
    return store.ask(body.question, top_k=body.top_k)


@app.get("/")
def root() -> dict:
    return {
        "service": "doc-rag-qa",
        "endpoints": ["/health", "POST /ingest", "POST /ask"],
        "docs": "/docs",
    }
