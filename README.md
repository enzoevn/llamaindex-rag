# LlamaIndex RAG

RAG API using LlamaIndex with Ollama and Qdrant.

## Features

- Dense search (semantic embeddings via Ollama)
- BM25 search (keyword matching)
- ColBERT search (late interaction)
- Hybrid search (dense + BM25)
- Reranking (hybrid + cross-encoder)
- Parallel evaluation with LLM scoring

## Setup

```bash
# Copy environment file
cp .env.example .env
# Edit .env with your configuration

# Install dependencies
uv sync

# Run server
uv run uvicorn app.main:app --reload --port 8001
```

## Endpoints

- `POST /documents` - Index a document
- `GET /documents` - List documents
- `POST /chat/dense` - Dense search
- `POST /chat/bm25` - BM25 search
- `POST /chat/colbert` - ColBERT search
- `POST /chat/hybrid` - Hybrid search
- `POST /chat/rerank` - Hybrid + reranking
- `POST /chat/parallel` - Parallel evaluation (rerank)
- `POST /chat/parallel-colbert` - Parallel evaluation (ColBERT)
