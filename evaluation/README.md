# Pipeline de Evaluación RAGAS

Script automatizado para ejecutar evaluaciones completas del sistema RAG usando métricas RAGAS.

## Características

- ✅ Configuración completa via JSON
- ✅ Soporte para múltiples métodos de búsqueda (dense, bm25, colbert, hybrid, rerank, parallel, parallel-colbert, parallel-synthesis)
- ✅ Múltiples datasets académicos (MS MARCO, SQuAD, Natural Questions, TriviaQA)
- ✅ **Checkpoints automáticos** - guarda respuestas RAG para reanudar si RAGAS falla
- ✅ **Usa vLLM** para evaluación
- ✅ Paralelización configurable de queries
- ✅ Métricas de latencia (p50, p95, p99)
- ✅ Guardado automático de resultados con timestamp

## Estructura

```
evaluation/
├── run_ragas_eval.py              # Script principal de evaluación
├── run_all_experiments.sh         # Ejecuta todos los experimentos
├── compare_results.py             # Comparación de resultados
└── configs/
    ├── dense.json                 # Dense retrieval
    ├── bm25.json                  # BM25 lexical search
    ├── colbert.json               # ColBERT multi-vector search
    ├── hybrid.json                # Hybrid dense + BM25
    ├── rerank.json                # Reranked hybrid
    ├── parallel.json              # Parallel LLM evaluation
    ├── parallel-colbert.json      # Parallel ColBERT evaluation
    ├── parallel-synthesis.json    # Parallel synthesis
    └── parallel-synthesis-prompt.json  # Synthesis with custom prompts (v2)
```

## Instalación

Las dependencias ya están en el proyecto:

```bash
uv sync
```

## Uso Básico

### Opción 1: Script helper desde la raíz (Recomendado)

```bash
# Evaluar con config predefinido
./eval.sh dense

# Evaluar con config custom
./eval.sh configs/my_experiment.json

# Reanudar desde checkpoint (si RAGAS falló)
./eval.sh dense checkpoint_dense_100samples_20260205_143052.json

# Ejecutar todos los experimentos
./eval.sh all
```

### Opción 2: Python directo

```bash
cd evaluation
python run_ragas_eval.py configs/dense.json
```

## Configuración

### Ejemplo Completo

**`evaluation/configs/dense.json`:**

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
  "max_tokens": 2048,

  "top_k": 5,
  "timeout": 600,
  "max_retries": 5,
  "ragas_max_workers": 36,

  "results_dir": "results",
  "save_per_sample": true
}
```

### Parámetros

#### RAG Configuration
- `rag_base_url`: URL del servidor RAG (default: `http://localhost:8001`)
- `search_endpoint`: Método de búsqueda a evaluar
  - Opciones: `dense`, `bm25`, `colbert`, `hybrid`, `rerank`, `parallel`, `parallel-colbert`, `parallel-synthesis`, `parallel-synthesis-prompt`
- `top_k`: Número de documentos a recuperar (default: `5`)
- `num_chunks`: Número de chunks a evaluar en paralelo, solo para métodos `parallel*` (default: `3`)
- `min_score`: Puntuación mínima LLM para filtrar candidatos, solo para `parallel-synthesis*` (default: `0.0`)
- `prompt_profile`: Perfil de prompts a cargar desde `app/prompts/<profile>/`, solo para `parallel-synthesis-prompt` (default: `null`)

#### Dataset Configuration
- `dataset_name`: Dataset académico a usar
  - Opciones: `msmarco`, `squad`, `natural_questions`, `trivia_qa`
- `num_samples`: Número de muestras a evaluar
- `qdrant_collection`: Colección pre-indexada (opcional)
- `skip_indexing`: Si `true`, usa colección existente sin re-indexar

#### RAGAS Configuration (vLLM)
- `ollama_base_url`: URL de vLLM para LLM (default: `http://vllm:8080/v1`)
- `llm_model`: Modelo LLM para evaluación (default: `Qwen/Qwen3.5-397B-A17B-FP8`)
- `embedding_model`: Modelo de embeddings (default: `Qwen/Qwen3-Embedding-8B`)
- `vllm_embedding_url`: URL separada para embeddings (opcional, default: usa `ollama_base_url`)
- `max_tokens`: Máximo de tokens por respuesta (default: `2048`)
- `timeout`: Timeout en segundos por métrica (default: `600`)
- `max_retries`: Reintentos en caso de error (default: `5`)
- `ragas_max_workers`: Workers paralelos para evaluación RAGAS (default: `36`)

#### Performance Settings
- `query_parallel_workers`: Queries RAG en paralelo (default: auto-calculado)
  - Recomendado: 5-10 para evitar saturar vLLM

#### Checkpoint Settings
- `save_checkpoint`: Si `true`, guarda checkpoint después de queries RAG (default: `true`)
- `load_from_checkpoint`: Ruta a checkpoint para reanudar evaluación (opcional)

#### Output Settings
- `results_dir`: Directorio para guardar resultados (default: `results`)
- `save_per_sample`: Guardar resultados detallados por muestra (default: `true`)

## Flujo de Trabajo con Checkpoints

### 1. Primera Ejecución (Genera Checkpoint)

```bash
./eval.sh dense
```

**Salida:**
```
✓ Recolectadas 100 respuestas
  Latencia promedio: 8234ms

📁 GUARDANDO CHECKPOINT DE RESPUESTAS RAG
✓ Checkpoint guardado: results/checkpoint_dense_100samples_20260205_143052.json

⚡ EVALUACIÓN CON RAGAS
# Si falla aquí, tienes el checkpoint guardado...
```

### 2. Reanudar desde Checkpoint (Si RAGAS Falla)

```bash
# Script helper (más fácil)
./eval.sh dense checkpoint_dense_100samples_20260205_143052.json
```

## Flujo Recomendado: Pre-Indexar, Luego Evaluar

### Paso 1: Indexar Documentos UNA Vez

```bash
./index.sh eval   # 2000 documentos
```

### Paso 2: Evaluar Múltiples Métodos (Sin Re-Indexar)

```bash
./eval.sh dense
./eval.sh bm25
./eval.sh hybrid
./eval.sh rerank
./eval.sh parallel
./eval.sh parallel-synthesis
```

## Resultados

### Archivos Generados

**Checkpoint (temporal):**
```
results/checkpoint_dense_100samples_20260205_143052.json
```

**Resultados finales:**
```
results/eval_dense_100samples_20260205_143052.json
```

### Formato de Resultados

```json
{
  "experiment": {
    "name": "RAG Evaluation - dense",
    "timestamp": "2026-02-05T14:30:52",
    "config": { ... }
  },
  "metrics": {
    "quality": {
      "faithfulness": 0.8523,
      "answer_relevancy": 0.7891,
      "context_precision": 0.8234,
      "context_recall": 0.7654
    },
    "performance": {
      "avg_ms": 8234,
      "min_ms": 2234,
      "max_ms": 15432,
      "p50_ms": 7890,
      "p95_ms": 12345,
      "p99_ms": 14567
    }
  },
  "per_sample": [ ... ]
}
```

## Comparar Resultados

```bash
# Tabla comparativa en consola (default)
./compare.sh

# Exportar a Markdown
./compare.sh markdown > comparison.md

# Exportar a JSON
./compare.sh json > comparison.json
```

## Métricas RAGAS

- **Faithfulness** (0-1): ¿La respuesta es fiel al contexto recuperado?
- **Answer Relevancy** (0-1): ¿La respuesta es relevante a la pregunta?
- **Context Precision** (0-1): ¿Los contextos recuperados son precisos?
- **Context Recall** (0-1): ¿Se recuperaron todos los contextos necesarios?

## Troubleshooting

### Error: Connection error (RAGAS)

**Solución 1**: Reducir workers paralelos
```json
{ "query_parallel_workers": 5 }
```

**Solución 2**: Verificar vLLM
```bash
curl http://vllm:8080/v1/models
curl http://embed:8000/v1/models
```

**Solución 3**: Usar checkpoint guardado
```bash
./eval.sh dense checkpoint_dense_100samples_20260205_143052.json
```

### Latencias Muy Altas (>60s)

Reducir `query_parallel_workers` a 3-5.

### Servidor RAG no disponible

```bash
docker-compose up rag-python-dev
```

## Ver también

- [QUICKSTART_EVAL.md](../QUICKSTART_EVAL.md) - Guía de inicio rápido
- [indexing/README.md](../indexing/README.md) - Indexación de documentos
