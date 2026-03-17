# Indexación de Documentos

Scripts para indexar documentos en Qdrant UNA sola vez y reutilizarlos en todos los experimentos.

## Estructura

```
indexing/
├── index_documents.py    # Script principal de indexación
└── configs/
    ├── test.json        # 5 documentos para pruebas rápidas
    └── eval.json        # 2000 documentos para evaluación completa
```

## Uso

### Opción 1: Script helper desde la raíz (Recomendado)

```bash
# Colección de prueba (5 docs)
./index.sh test

# Colección de evaluación (2000 docs)
./index.sh eval

# Config personalizado
./index.sh indexing/configs/my_config.json
```

### Opción 2: Python directo

```bash
cd indexing
python index_documents.py configs/test.json
python index_documents.py configs/eval.json
```

## Configuración

### Parámetros disponibles

- `collection_name`: Nombre de la colección en Qdrant
- `dataset_name`: Dataset a usar (`msmarco`, `squad`, `natural_questions`, `trivia_qa`)
- `num_samples`: Número de documentos a indexar
- `rag_base_url`: URL del servidor RAG (default: `http://localhost:8001`)
- `clear_existing`: Limpiar colección existente antes de indexar (default: `false`)
- `parallel_workers`: Workers para indexación paralela (default: `10`)
- `seed`: Seed para muestreo reproducible (default: `42`)

### Ejemplo de config personalizado

```json
{
  "collection_name": "rag-custom-500docs",
  "dataset_name": "msmarco",
  "num_samples": 500,
  "rag_base_url": "http://localhost:8001",
  "clear_existing": true,
  "parallel_workers": 20
}
```

## Colecciones Recomendadas

| Colección | Docs | Propósito | Tiempo aprox. |
|-----------|------|-----------|---------------|
| `rag-test-5docs` | 5 | Pruebas rápidas | ~30 segundos |
| `rag-eval-100docs` | 100 | Evaluación estándar | ~6 minutos |
| `rag-eval-2000docs` | 2000 | Evaluación completa | ~2 horas |

## Usar Colección Pre-indexada en Evaluación

En tus configs de `evaluation/configs/`:

```json
{
  "qdrant_collection": "rag-llamaindex",
  "skip_indexing": true,
  ...
}
```

## Comandos Útiles

```bash
# Ver colecciones disponibles en Qdrant
python utils/check_qdrant.py

# Verificar duplicados
python utils/check_duplicates.py

# Limpiar colección (con confirmación)
python utils/clear_qdrant.py

# Limpiar colección específica sin confirmación
python utils/clear_qdrant.py rag-test-5docs --force

# Listar colecciones
python utils/clear_qdrant.py --list
```

## Datasets Soportados

- `msmarco` - MS MARCO v2.1 (Q&A con pasajes)
- `squad` - SQuAD v2 (Reading comprehension)
- `natural_questions` - Google Natural Questions
- `trivia_qa` - Trivia QA

## Flujo Completo

```bash
# 1. Indexar colección de test (una vez)
./index.sh test

# 2. Evaluar múltiples métodos (sin re-indexar)
./eval.sh dense
./eval.sh bm25
./eval.sh hybrid
./eval.sh rerank

# 3. Comparar resultados
./compare.sh

# 4. Para evaluación completa, indexar colección grande
./index.sh eval

# 5. Actualizar qdrant_collection en evaluation/configs/ y re-evaluar
./eval.sh all
```

## Solución de Problemas

### La colección no existe

```
Error: Colección 'rag-llamaindex' no encontrada
```

Indexar primero:
```bash
./index.sh test
```

### Documentos duplicados

```bash
python utils/check_duplicates.py

# Limpiar y re-indexar
python utils/clear_qdrant.py rag-test-5docs --force
./index.sh test
```

## Ver también

- [evaluation/README.md](../evaluation/README.md) - Documentación de evaluación RAGAS
- [QUICKSTART_EVAL.md](../QUICKSTART_EVAL.md) - Guía de inicio rápido
