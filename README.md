# doc-rag-qa

> **已合併：** 呢個 repo 已併入 [Roy-AYK/document-ai-platform](https://github.com/Roy-AYK/document-ai-platform)。請用新 repo 做 RAG ingest／ask、evals 同 HITL pipeline。

面試用 **RAG** mini-project：文件 ingest → chunk → embed → Chroma → `ask` 回傳答案＋**來源引用**＋小型 eval。

## Pipeline

```mermaid
flowchart LR
  Samples[samples_md] --> Chunk[chunk_text]
  Chunk --> Embed[embeddings]
  Embed --> Store[(local_JSON_or_Chroma)]
  Question[question] --> EmbedQ[embed_query]
  EmbedQ --> Store
  Store --> Sources[cited_passages]
```

預設 **local JSON + cosine**（Windows 免編譯）。可選 `VECTOR_BACKEND=chroma`（需自行安裝 chromadb）。

## Quick start

```bash
cd doc-rag-qa
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# EMBEDDING_BACKEND=hash  # 預設離線可跑

cd app
uvicorn main:app --reload --port 8001
```

```bash
# ingest all samples
curl -X POST http://127.0.0.1:8001/ingest -H "content-type: application/json" -d "{\"reset\":true}"

# ask
curl -X POST http://127.0.0.1:8001/ask -H "content-type: application/json" -d "{\"question\":\"How many days for returns?\"}"
```

Evals（唔使起 server）：

```bash
python scripts/run_evals.py
```

## Embeddings

| `EMBEDDING_BACKEND` | 說明 |
|---------------------|------|
| `hash`（預設） | 離線 hash embedding，方便 demo／CI |
| `openai` | 需 `OPENAI_API_KEY` |
| `sentence` | 需自行 `pip install sentence-transformers` |

## 局限（面試要講）

- 預設答案係 **extractive**（拼接 retrieved passages），唔係 LLM 生成；可再加 LLM 做 generative QA。  
- Hash embedding 比真正 semantic model 弱；正式作品可切 `sentence`／`openai`。  
- 幻覺風險：generative 模式要 eval（faithfulness）；而家用 keyword eval 驗證 retrieval。

## 面試一句

> I built end-to-end RAG with chunking, embeddings, a vector store, citation-backed answers, and a small keyword eval set—same evaluation discipline as FormX ground-truth cleaning.
