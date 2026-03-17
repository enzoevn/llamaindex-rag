# Quickstart: Evaluación RAG

Guía rápida para evaluar tu sistema RAG con RAGAS.

## Prerequisitos

```bash
# 1. Servicios corriendo
docker-compose up -d

# 2. Entorno activado
uv sync
```

## 3 Pasos para Evaluar

### Paso 1: Indexar Documentos (Una Vez)

```bash
python indexing/index_documents.py indexing/configs/eval.json
```

Esto crea una colección `rag-eval-2000docs` con 2000 documentos de MS MARCO.

### Paso 2: Evaluar un Método

```bash
./eval.sh dense
```

### Paso 3: Ver Resultados

```bash
cat results/eval_dense_*.json | jq '.metrics'
```

## Evaluar Múltiples Métodos

```bash
for method in dense bm25 hybrid rerank; do
  ./eval.sh $method
done

# Comparar todos los resultados
./compare.sh
```

## Configuración Rápida

Edita `evaluation/configs/dense.json`:

```json
{
  "num_samples": 10,                    // Número de queries a evaluar
  "query_parallel_workers": 5,          // Queries en paralelo
  "qdrant_collection": "rag-eval-2000docs",
  "skip_indexing": true                 // Usa colección pre-indexada
}
```

## Si RAGAS Falla

Las respuestas del RAG se guardan automáticamente. Para reanudar:

```bash
# 1. Primera ejecución (falla en RAGAS)
./eval.sh dense
# Output: checkpoint_dense_100samples_20260205_143052.json

# 2. Reanudar desde checkpoint
./eval.sh dense checkpoint_dense_100samples_20260205_143052.json
```

## Entender los Resultados

```json
{
  "metrics": {
    "quality": {
      "faithfulness": 0.85,        // ¿Responde basándose en el contexto?
      "answer_relevancy": 0.79,    // ¿Responde la pregunta?
      "context_precision": 0.82,   // ¿Contextos relevantes?
      "context_recall": 0.77       // ¿Recuperó todos los contextos?
    },
    "performance": {
      "avg_ms": 8234,              // Latencia promedio
      "p95_ms": 12345              // 95% de queries < este tiempo
    }
  }
}
```

## Troubleshooting

**Error: Connection error**
```bash
# Reducir workers en config
"query_parallel_workers": 5
```

**Latencias muy altas (>60s)**
```bash
# Menos queries en paralelo
"query_parallel_workers": 3
```

**Servidor RAG no disponible**
```bash
docker-compose up rag-python-dev
```

## Flujo Completo

```bash
# 1. Indexar documentos (una vez)
python indexing/index_documents.py indexing/configs/eval.json

# 2. Evaluar dense
./eval.sh dense

# 3. Evaluar otros métodos (usa mismos docs)
./eval.sh bm25
./eval.sh hybrid
./eval.sh rerank

# 4. Comparar resultados
./compare.sh
```

## Comparar Evaluaciones

Después de evaluar múltiples métodos, compara los resultados:

```bash
# Tabla comparativa en consola
./compare.sh

# Exportar a Markdown
./compare.sh markdown > comparison.md

# Exportar a JSON
./compare.sh json > comparison.json
```

La tabla muestra:
- **Métricas de calidad**: faithfulness, answer_relevancy, context_precision, context_recall
- **Métricas de rendimiento**: latencias promedio, p50, p95, p99
- **Mejores resultados** por métrica

## Configs Recomendados

**Evaluación rápida (10 queries):**
```json
{
  "num_samples": 10,
  "query_parallel_workers": 5
}
```

**Evaluación estándar (100 queries):**
```json
{
  "num_samples": 100,
  "query_parallel_workers": 8
}
```

**Evaluación completa (1000 queries):**
```json
{
  "num_samples": 1000,
  "query_parallel_workers": 10
}
```

## Más Información

- [evaluation/README.md](evaluation/README.md) - Documentación completa de evaluación
- [indexing/README.md](indexing/README.md) - Indexación de documentos
