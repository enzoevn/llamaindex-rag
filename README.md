# LlamaIndex RAG

RAG API using LlamaIndex with Ollama and Qdrant, featuring multiple retrieval strategies from simple to advanced.

## RAG Methods Overview

This project implements 8 different RAG approaches, ranging from simple single-method retrieval to advanced hybrid systems with parallel evaluation.

### Single-Method Retrieval (Naive RAG)

| Method | Search Type | Description | Use Case |
|--------|------------|-------------|----------|
| **Dense** | Vector (embeddings) | Classic RAG: semantic search → context → LLM | General semantic understanding |
| **BM25** | Lexical (keyword) | Traditional keyword matching (TF-IDF based) | Exact term matching, known vocabulary |
| **ColBERT** | Multi-vector (token-level) | Late interaction embeddings | Fine-grained semantic matching |

### Hybrid & Advanced Methods

| Method | Search Methods | Additional Techniques | Description |
|--------|---------------|----------------------|-------------|
| **Hybrid** | Dense + BM25 | Result fusion | Combines semantic + lexical, merges unique chunks |
| **Rerank** | Dense + BM25 | Fusion + Reranking | Hybrid + cross-encoder reordering for best results |
| **Parallel** | Dense + BM25 | Fusion + Rerank + LLM scoring | Evaluates each chunk in parallel with LLM, selects best answer |
| **Parallel ColBERT** | ColBERT | LLM scoring | ColBERT retrieval + parallel LLM evaluation |
| **Parallel Synthesis** | Dense + BM25 | Fusion + Rerank + LLM scoring + Synthesis | Filters candidates by score, synthesizes a unified answer from all |

### Pipeline Complexity

```
Simple:    Dense/BM25/ColBERT → single search → top-k → LLM

Hybrid:    Dense + BM25 → merge results → top-k → LLM

Rerank:    Dense + BM25 → merge → rerank → top-k → LLM

Parallel:  Dense + BM25 → merge → rerank → parallel LLM eval → best answer
```

### When to Use Each Method

- **Dense**: Starting point, good general performance
- **BM25**: When queries contain specific terms or domain vocabulary
- **ColBERT**: When fine-grained semantic matching is important
- **Hybrid**: Better recall by combining semantic + lexical
- **Rerank**: When precision matters more than speed
- **Parallel**: Maximum quality, evaluate multiple answers in parallel
- **Parallel ColBERT**: When ColBERT retrieval + quality evaluation is needed
- **Parallel Synthesis**: Best for complex queries needing information from multiple chunks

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

## Evaluation with RAGAS

This project includes RAGAS evaluation for comparing RAG methods using standard metrics:
- **Faithfulness**: Is the answer faithful to the retrieved context?
- **Answer Relevancy**: Is the answer relevant to the question?
- **Context Precision**: Are the retrieved contexts precise?
- **Context Recall**: Were all necessary contexts retrieved?

### Quick Start - Automated Pipeline

**Step 1: Index documents** (one-time setup)
```bash
./index.sh test    # 5 documents for quick testing
# or
./index.sh eval    # 2000 documents for full evaluation
```

**Step 2: Run evaluation**
```bash
# Single experiment
./eval.sh dense    # or bm25, hybrid, rerank

# All experiments
./eval.sh all
```

**Step 3: Compare results**
```bash
python utils/compare_results.py
```

### Evaluation Methods

#### 1. Interactive Notebook (Manual Exploration)
```bash
jupyter notebook eval_rag.ipynb
```
Perfect for exploring metrics, debugging, and understanding RAGAS behavior.

#### 2. Automated Pipeline (Production Ready)
```bash
# Using helper script (recommended)
./eval.sh dense

# Or directly
cd evaluation
python run_ragas_eval.py configs/dense.json
```
Complete automated pipeline with:
- ✅ JSON-based configuration
- ✅ Automatic server verification
- ✅ Skip indexing (uses pre-indexed collections)
- ✅ Parallel query execution (auto-scaled)
- ✅ RAG querying and evaluation
- ✅ Progress logging with detailed output
- ✅ Auto-generated result files: `eval_{method}_{samples}samples_{timestamp}.json`

**Example Configuration** (`evaluation/configs/dense.json`):
```json
{
  "rag_base_url": "http://localhost:8001",
  "search_endpoint": "dense",
  "dataset_name": "msmarco",
  "num_samples": 1000,
  "qdrant_collection": "rag-llamaindex",
  "skip_indexing": true,
  "query_parallel_workers": 5,
  "ollama_base_url": "http://vllm:8080/v1",
  "llm_model": "Qwen/Qwen3.5-397B-A17B-FP8",
  "embedding_model": "Qwen/Qwen3-Embedding-8B",
  "vllm_embedding_url": "http://embed:8000/v1",
  "top_k": 5
}
```

**Available Configurations**:
- `evaluation/configs/dense.json` - Dense retrieval
- `evaluation/configs/bm25.json` - BM25 lexical search
- `evaluation/configs/colbert.json` - ColBERT multi-vector search
- `evaluation/configs/hybrid.json` - Hybrid Dense+BM25
- `evaluation/configs/rerank.json` - Reranked hybrid search
- `evaluation/configs/parallel.json` - Parallel LLM evaluation (rerank-based)
- `evaluation/configs/parallel-colbert.json` - Parallel LLM evaluation (ColBERT-based)
- `evaluation/configs/parallel-synthesis.json` - Parallel synthesis with all candidates
- `evaluation/configs/parallel-synthesis-prompt.json` - Parallel synthesis with custom prompts (v2)

#### 3. Batch Experiments (Compare All Methods)
```bash
# Using helper script
./eval.sh all

# Or directly
cd evaluation
./run_all_experiments.sh
```
Runs all configured experiments sequentially.

#### 4. Results Comparison
```bash
python utils/compare_results.py
```
Generates comparative analysis:
- Metrics table by search method
- Best method per metric
- Overall ranking
- Saves CSV summary

### Supported Datasets
- **MS MARCO**: Large-scale Q&A dataset
- **SQuAD v2**: Reading comprehension dataset
- **Natural Questions**: Google search questions
- **TriviaQA**: Trivia questions with evidence

### Results Format

Results are saved to `results/` with filename format:
```
eval_{search_endpoint}_{num_samples}samples_{timestamp}.json
```

Example: `eval_dense_10samples_20260204_143052.json`

Each result file contains:
```json
{
  "experiment": {
    "name": "RAG Evaluation - dense",
    "timestamp": "2026-02-04T14:30:52",
    "config": { ... }
  },
  "metrics": {
    "faithfulness": 0.8523,
    "answer_relevancy": 0.7891,
    "context_precision": 0.8234,
    "context_recall": 0.7654
  },
  "per_sample": [ ... ]
}
```

For detailed documentation, see [evaluation/README.md](evaluation/README.md).

## API Endpoints

### Document Management
- `POST /documents` - Index a document
  ```json
  {
    "title": "Document title",
    "content": "Document content",
    "metadata": {}
  }
  ```
- `GET /documents` - List all indexed documents

### RAG Query Endpoints

#### Simple Methods
- `POST /chat/dense` - Dense vector search
- `POST /chat/bm25` - BM25 lexical search
- `POST /chat/colbert` - ColBERT multi-vector search
  ```json
  {
    "question": "Your question",
    "top_k": 10
  }
  ```

#### Hybrid Methods
- `POST /chat/hybrid` - Dense + BM25 hybrid search
  ```json
  {
    "question": "Your question",
    "top_k": 10
  }
  ```

- `POST /chat/rerank` - Hybrid search with reranking
  ```json
  {
    "question": "Your question",
    "top_k": 10,
    "final_k": 5
  }
  ```

#### Advanced Methods
- `POST /chat/parallel` - Parallel LLM evaluation (rerank-based)
  ```json
  {
    "question": "Your question",
    "top_k": 10,
    "final_k": 5,
    "num_chunks": 3,
    "min_score": 0.0,
    "prompt_profile": null
  }
  ```

- `POST /chat/parallel-colbert` - Parallel LLM evaluation (ColBERT-based)
  ```json
  {
    "question": "Your question",
    "num_chunks": 3
  }
  ```

- `POST /chat/parallel-synthesis` - Parallel evaluation + synthesis of all passing candidates
  ```json
  {
    "question": "Your question",
    "top_k": 10,
    "final_k": 5,
    "num_chunks": 3,
    "min_score": 5.0,
    "prompt_profile": "v2"
  }
  ```

## Technology Stack

- **Framework**: FastAPI
- **RAG Library**: LlamaIndex
- **Vector DB**: Qdrant (with hybrid search support)
- **LLM**: vLLM (local inference)
- **Embeddings**:
  - Dense: vLLM embeddings
  - Sparse: BM25 (built-in)
  - Multi-vector: ColBERT
- **Reranking**: vLLM reranker service
- **Evaluation**: RAGAS with standard QA datasets

## Project Structure

```
llamaindex-rag/
├── app/                        # FastAPI application
│   ├── services/
│   │   ├── rag.py             # RAG methods implementation
│   │   └── index.py           # Index and search services
│   ├── routers/               # API endpoints
│   └── schemas/               # Data models
│
├── utils/                      # Utility scripts
│   ├── check_system.py        # System verification
│   ├── check_qdrant.py        # Qdrant info
│   ├── clear_qdrant.py        # Clear collections
│   └── compare_results.py     # Compare experiments
│
├── indexing/                   # Document indexing
│   ├── index_documents.py     # Parallel indexing script
│   └── configs/
│       ├── test.json          # 5 docs (testing)
│       └── eval.json          # 2000 docs (evaluation)
│
├── evaluation/                 # RAGAS evaluation
│   ├── run_ragas_eval.py      # Main evaluation script
│   ├── run_all_experiments.sh # Batch runner
│   └── configs/
│       ├── dense.json                    # Dense retrieval
│       ├── bm25.json                     # BM25 search
│       ├── colbert.json                  # ColBERT search
│       ├── hybrid.json                   # Hybrid approach
│       ├── rerank.json                   # Reranked hybrid
│       ├── parallel.json                 # Parallel LLM eval
│       ├── parallel-colbert.json         # Parallel ColBERT
│       ├── parallel-synthesis.json       # Parallel synthesis
│       └── parallel-synthesis-prompt.json # Synthesis with custom prompts
│
├── tests/                      # Test files
├── index.sh                    # 🔧 Indexing helper
├── eval.sh                     # 🔧 Evaluation helper
├── eval_rag.ipynb             # Interactive notebook
├── QUICKSTART_EVAL.md         # Quick start guide
└── results/                   # Auto-generated results
```

## Architecture

```
┌─────────────┐
│   FastAPI   │ ← REST API
└──────┬──────┘
       │
┌──────▼──────────────────────────────────────┐
│            RAG Service Layer                │
│  ┌────────┐ ┌─────────┐ ┌────────────────┐ │
│  │ Dense  │ │  BM25   │ │    ColBERT     │ │
│  └────┬───┘ └────┬────┘ └────────┬───────┘ │
│       └──────────┼───────────────┘         │
│                  │                          │
│         ┌────────▼────────┐                │
│         │  Hybrid/Rerank  │                │
│         └────────┬────────┘                │
│                  │                          │
│         ┌────────▼────────┐                │
│         │ Parallel Eval   │                │
│         └─────────────────┘                │
└──────────────────┬──────────────────────────┘
                   │
       ┌───────────┼───────────┐
       │           │           │
┌──────▼──────┐ ┌──▼──────┐ ┌─▼────────┐
│   Qdrant    │ │ Ollama  │ │ LlamaIdx │
│  (Vector DB)│ │  (LLM)  │ │(RAG Lib) │
└─────────────┘ └─────────┘ └──────────┘
```
