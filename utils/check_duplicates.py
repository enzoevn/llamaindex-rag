#!/usr/bin/env python3
"""
Script para verificar documentos duplicados en Qdrant
"""

import asyncio
import os
from collections import Counter, defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Cargar variables de entorno
env_file = Path(__file__).parent / ".env.local"
if env_file.exists():
    load_dotenv(env_file)
else:
    load_dotenv()


async def check_duplicates():
    """Verifica si hay documentos duplicados en Qdrant"""

    # Configuración
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = os.getenv("QDRANT_PORT", "6333")
    collection_name = os.getenv("QDRANT_COLLECTION", "rag-llamaindex")
    qdrant_url = f"http://{qdrant_host}:{qdrant_port}"

    print("=" * 70)
    print("  ANÁLISIS DE DUPLICADOS EN QDRANT")
    print("=" * 70)
    print(f"🔗 Colección: {collection_name}")
    print(f"🔗 URL: {qdrant_url}")
    print()

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            # Obtener todos los puntos usando scroll
            all_points = []
            offset = None

            print("📥 Descargando puntos...")
            while True:
                payload = {
                    "limit": 100,
                    "with_payload": True,
                    "with_vector": False,  # No necesitamos vectores, solo metadata
                }
                if offset:
                    payload["offset"] = offset

                response = await client.post(
                    f"{qdrant_url}/collections/{collection_name}/points/scroll",
                    json=payload
                )

                if response.status_code != 200:
                    print(f"❌ Error: {response.status_code}")
                    return

                data = response.json()
                result = data.get("result", {})
                points = result.get("points", [])

                if not points:
                    break

                all_points.extend(points)
                offset = result.get("next_page_offset")

                if not offset:
                    break

                print(f"   Descargados: {len(all_points)} puntos...")

            print(f"✅ Total descargado: {len(all_points)} puntos")
            print()

            # Analizar duplicados por diferentes criterios
            print("=" * 70)
            print("  ANÁLISIS DE DUPLICADOS")
            print("=" * 70)
            print()

            # 1. Por IDs de puntos (no debería haber duplicados aquí)
            point_ids = [p["id"] for p in all_points]
            duplicate_ids = [id for id, count in Counter(point_ids).items() if count > 1]

            if duplicate_ids:
                print(f"⚠️  IDs de puntos duplicados: {len(duplicate_ids)}")
                for id in duplicate_ids[:5]:
                    print(f"   - ID: {id}")
            else:
                print("✅ No hay IDs de puntos duplicados")

            print()

            # 2. Por document_id en metadata
            doc_ids = []
            doc_titles = []
            content_hashes = []

            for point in all_points:
                payload = point.get("payload", {})

                # Document ID
                doc_id = payload.get("document_id") or payload.get("doc_id")
                if doc_id:
                    doc_ids.append(doc_id)

                # Document title
                doc_title = payload.get("document_title") or payload.get("title")
                if doc_title:
                    doc_titles.append(doc_title)

                # Content hash (primeros 100 caracteres del contenido)
                content = payload.get("text") or payload.get("content", "")
                if content:
                    content_hash = content[:100]
                    content_hashes.append(content_hash)

            # Análisis de document_ids
            if doc_ids:
                doc_id_counts = Counter(doc_ids)
                total_unique_docs = len(doc_id_counts)
                total_chunks = sum(doc_id_counts.values())

                print(f"📚 Documentos únicos (por document_id): {total_unique_docs}")
                print(f"📄 Total de chunks: {total_chunks}")
                print(f"📊 Promedio de chunks por documento: {total_chunks / total_unique_docs:.1f}")
                print()

                # Mostrar top documentos por número de chunks
                print("🔝 Top 10 documentos con más chunks:")
                for doc_id, count in doc_id_counts.most_common(10):
                    # Buscar el título
                    title = "N/A"
                    for point in all_points:
                        payload = point.get("payload", {})
                        if payload.get("document_id") == doc_id or payload.get("doc_id") == doc_id:
                            title = payload.get("document_title") or payload.get("title", "N/A")
                            break

                    print(f"   {count:3d} chunks - {doc_id[:50]}")
                    if title != "N/A":
                        print(f"        └─ {title[:60]}")
            else:
                print("⚠️  No se encontraron document_ids en los metadatos")

            print()

            # Análisis de títulos duplicados
            if doc_titles:
                title_counts = Counter(doc_titles)
                duplicate_titles = {title: count for title, count in title_counts.items() if count > 1}

                if duplicate_titles:
                    print(f"⚠️  Títulos de documentos duplicados: {len(duplicate_titles)}")
                    for title, count in list(duplicate_titles.items())[:5]:
                        print(f"   {count}x - {title[:60]}")
                else:
                    print("✅ No hay títulos de documentos duplicados")

            print()

            # Análisis de contenido similar
            if content_hashes:
                content_counts = Counter(content_hashes)
                duplicate_content = {hash: count for hash, count in content_counts.items() if count > 1}

                if duplicate_content:
                    print(f"⚠️  Contenidos potencialmente duplicados: {len(duplicate_content)}")
                    print(f"   (comparando primeros 100 caracteres)")
                    total_duplicate_chunks = sum(duplicate_content.values())
                    print(f"   Total de chunks afectados: {total_duplicate_chunks}")
                else:
                    print("✅ No hay contenidos duplicados detectados")

            print()
            print("=" * 70)
            print("✅ Análisis completado")
            print("=" * 70)

    except httpx.ConnectError:
        print(f"❌ Error: No se puede conectar a Qdrant en {qdrant_url}")
        print("   💡 Verifica que Qdrant esté corriendo")
    except Exception as e:
        print(f"❌ Error inesperado: {e}")
        import traceback
        traceback.print_exc()


async def main():
    await check_duplicates()


if __name__ == "__main__":
    asyncio.run(main())
