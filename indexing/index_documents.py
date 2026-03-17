#!/usr/bin/env python3
"""
Script para indexar documentos en Qdrant UNA sola vez
Crea colecciones específicas (test, eval, etc.) que pueden reutilizarse
"""

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
from datasets import load_dataset
from dotenv import load_dotenv

# Cargar variables de entorno
env_file = Path(__file__).parent / ".env.local"
if env_file.exists():
    load_dotenv(env_file)
else:
    load_dotenv()


@dataclass
class IndexConfig:
    """Configuración para indexación"""
    collection_name: str  # Nombre de la colección en Qdrant
    dataset_name: str  # msmarco, squad, natural_questions, trivia_qa
    num_samples: int  # Número de muestras a indexar
    rag_base_url: str = "http://localhost:8001"
    clear_existing: bool = False  # Limpiar colección existente
    parallel_workers: int = 10  # Número de documentos a indexar en paralelo
    seed: int = 42  # Seed para muestreo aleatorio reproducible


async def clear_collection(collection_name: str):
    """Limpia una colección de Qdrant"""
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = os.getenv("QDRANT_PORT", "6333")
    qdrant_url = f"http://{qdrant_host}:{qdrant_port}"

    print(f"🗑️  Limpiando colección '{collection_name}'...")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{qdrant_url}/collections/{collection_name}")

            if response.status_code == 404:
                print(f"   ℹ️  Colección no existe (será creada)")
                return

            delete_response = await client.delete(f"{qdrant_url}/collections/{collection_name}")

            if delete_response.status_code in [200, 204]:
                print(f"   ✓ Colección limpiada")
            else:
                print(f"   ⚠️  Error limpiando: {delete_response.status_code}")
    except Exception as e:
        print(f"   ⚠️  Error: {e}")


async def set_collection_env(collection_name: str):
    """Configura temporalmente la variable de entorno de la colección"""
    os.environ["QDRANT_COLLECTION"] = collection_name
    print(f"📦 Usando colección: {collection_name}")


def load_dataset_samples(dataset_name: str, num_samples: int, seed: int = 42) -> list[dict]:
    """Carga muestras aleatorias del dataset (reproducible con seed)"""
    print(f"📥 Cargando dataset '{dataset_name}' ({num_samples} muestras, seed={seed})...")

    items = []

    if dataset_name == "msmarco":
        dataset = load_dataset("microsoft/ms_marco", "v2.1", split="validation")
        dataset = dataset.shuffle(seed=seed).select(range(min(num_samples * 3, len(dataset))))

        for item in dataset:
            passages = item.get('passages', {})
            passage_text = passages.get('passage_text', [])
            if passage_text and item['query'] and item['answers']:
                answer = item['answers'][0] if item['answers'] else ""
                if answer and answer != "No Answer Present.":
                    items.append({
                        'id': len(items),
                        'question': item['query'],
                        'ground_truth': answer,
                        'contexts': [p for p in passage_text if p]
                    })
                if len(items) >= num_samples:
                    break

    elif dataset_name == "squad":
        dataset = load_dataset("rajpurkar/squad_v2", split="validation")
        dataset = dataset.shuffle(seed=seed).select(range(min(num_samples, len(dataset))))

        for item in dataset:
            if item['answers']['text']:
                items.append({
                    'id': len(items),
                    'question': item['question'],
                    'ground_truth': item['answers']['text'][0],
                    'contexts': [item['context']]
                })

    elif dataset_name == "natural_questions":
        dataset = load_dataset("google-research-datasets/natural_questions", split="validation")
        dataset = dataset.shuffle(seed=seed).select(range(min(num_samples * 3, len(dataset))))

        for item in dataset:
            annotations = item.get('annotations', {})
            short_answers = annotations.get('short_answers', [])
            if short_answers and short_answers[0]:
                answer_start = short_answers[0]['start_byte']
                answer_end = short_answers[0]['end_byte']
                text = item['document']['text']
                answer = text[answer_start:answer_end]

                if answer:
                    items.append({
                        'id': len(items),
                        'question': item['question']['text'],
                        'ground_truth': answer,
                        'contexts': [text[:2000]]  # Primeros 2000 caracteres como contexto
                    })
                if len(items) >= num_samples:
                    break

    elif dataset_name == "trivia_qa":
        dataset = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        dataset = dataset.shuffle(seed=seed).select(range(min(num_samples * 2, len(dataset))))

        for item in dataset:
            answer = item['answer']['value']
            if answer:
                items.append({
                    'id': len(items),
                    'question': item['question'],
                    'ground_truth': answer,
                    'contexts': []  # TriviaQA sin contextos en esta versión
                })
            if len(items) >= num_samples:
                break

    else:
        raise ValueError(f"Dataset desconocido: {dataset_name}")

    print(f"✓ Cargadas {len(items)} muestras válidas")
    return items


async def index_documents_to_rag(items: list[dict], rag_base_url: str, parallel_workers: int = 10):
    """Indexa documentos en el RAG en paralelo"""
    print(f"\n📤 Indexando {len(items)} documentos en RAG...")
    print(f"⚡ Paralelismo: {parallel_workers} workers concurrentes")

    # Contadores thread-safe
    indexed = 0
    failed = 0
    lock = asyncio.Lock()

    # Semáforo para limitar concurrencia
    semaphore = asyncio.Semaphore(parallel_workers)

    # Determinar frecuencia de logging
    log_frequency = 50 if len(items) > 100 else 10

    async def index_single_passage(item_id: int, passage_idx: int, passage: str, client: httpx.AsyncClient):
        """Indexa un solo pasaje con control de concurrencia y reintentos"""
        nonlocal indexed, failed

        async with semaphore:
            title = f"context_{item_id}_p{passage_idx}"

            # Reintentos para errores transitorios
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = await client.post(
                        f"{rag_base_url}/documents",
                        json={"title": title, "content": passage},
                        timeout=180.0  # 3 minutos
                    )
                    response.raise_for_status()
                    result = response.json()

                    async with lock:
                        indexed += 1
                        if indexed % log_frequency == 0 or indexed <= 5:
                            percentage = (indexed / total_passages) * 100
                            print(f"  [{indexed}/{total_passages}] ({percentage:.1f}%) {title}: {result['chunk_count']} chunks")

                    # Éxito, salir del loop de reintentos
                    break

                except (httpx.ReadTimeout, httpx.ConnectTimeout) as e:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    else:
                        async with lock:
                            failed += 1
                            print(f"  ✗ Timeout indexando {title} después de {max_retries} intentos")
                        break

                except httpx.HTTPStatusError as e:
                    if e.response.status_code >= 500 and attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    else:
                        async with lock:
                            failed += 1
                            print(f"  ✗ HTTP {e.response.status_code} indexando {title}")
                        break

                except Exception as e:
                    async with lock:
                        failed += 1
                        print(f"  ✗ Error indexando {title}: {type(e).__name__} - {str(e)}")
                    break

    # Contar total de pasajes
    total_passages = sum(len(item['contexts']) for item in items if item['contexts'])

    print(f"📄 Total pasajes a indexar: {total_passages} ({len(items)} documentos)")

    # Cliente HTTP con límites altos para paralelismo
    async with httpx.AsyncClient(
        timeout=300.0,
        limits=httpx.Limits(
            max_connections=parallel_workers * 2,
            max_keepalive_connections=parallel_workers
        )
    ) as client:
        # Crear una tarea por cada pasaje individual
        tasks = []
        for item in items:
            if not item['contexts']:
                continue
            for p_idx, passage in enumerate(item['contexts']):
                if passage.strip():
                    tasks.append(index_single_passage(item['id'], p_idx, passage, client))

        # Ejecutar todas en paralelo
        await asyncio.gather(*tasks)

    print(f"\n✓ Indexación completada:")
    print(f"   Exitosos: {indexed}")
    print(f"   Fallidos:  {failed}")
    print(f"   Total:     {total_passages}")


async def index_collection(config: IndexConfig):
    """Indexa una colección completa"""
    print("=" * 80)
    print(f"  INDEXACIÓN: {config.collection_name}")
    print("=" * 80)
    print(f"Dataset:    {config.dataset_name}")
    print(f"Muestras:   {config.num_samples}")
    print(f"Seed:       {config.seed}")
    print(f"RAG URL:    {config.rag_base_url}")
    print()

    # Configurar la colección en el entorno
    await set_collection_env(config.collection_name)

    # Limpiar si está configurado
    if config.clear_existing:
        await clear_collection(config.collection_name)
        print()

    # Cargar dataset
    items = load_dataset_samples(config.dataset_name, config.num_samples, config.seed)

    # Indexar documentos en paralelo
    await index_documents_to_rag(items, config.rag_base_url, config.parallel_workers)

    print()
    print("=" * 80)
    print(f"✅ Colección '{config.collection_name}' lista para usar")
    print("=" * 80)


async def main():
    """Función principal"""

    if len(sys.argv) < 2:
        print("""
INDEXACIÓN DE DOCUMENTOS PARA EVALUACIÓN RAG

Uso: python index_documents.py <config.json>

Ejemplo de config.json:
{
  "collection_name": "rag-test-5docs",
  "dataset_name": "msmarco",
  "num_samples": 5,
  "rag_base_url": "http://localhost:8001",
  "clear_existing": true
}

Colecciones sugeridas:
  - rag-test-5docs     : 5 documentos para pruebas rápidas
  - rag-eval-50docs    : 50 documentos para evaluación rápida
  - rag-eval-100docs   : 100 documentos para evaluación estándar
  - rag-eval-1000docs  : 1000 documentos para evaluación completa

Después de indexar, usa el nombre de colección en los experimentos:
{
  "qdrant_collection": "rag-test-5docs",
  "skip_indexing": true,
  ...
}
        """)
        sys.exit(1)

    config_file = sys.argv[1]

    # Cargar configuración
    with open(config_file, 'r') as f:
        config_data = json.load(f)

    config = IndexConfig(**config_data)

    # Ejecutar indexación
    await index_collection(config)


if __name__ == "__main__":
    asyncio.run(main())
