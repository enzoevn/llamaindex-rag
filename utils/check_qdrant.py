#!/usr/bin/env python3
"""
Script para consultar información de Qdrant: colecciones y documentos
"""

import asyncio
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Cargar variables de entorno desde .env.local (para ejecución local)
env_file = Path(__file__).parent / ".env.local"
if env_file.exists():
    load_dotenv(env_file)
else:
    # Fallback a .env si no existe .env.local
    load_dotenv()


async def get_qdrant_info():
    """Consulta información de Qdrant"""

    # Obtener configuración desde variables de entorno
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = os.getenv("QDRANT_PORT", "6333")
    qdrant_url = f"http://{qdrant_host}:{qdrant_port}"

    print("=" * 60)
    print("  INFORMACIÓN DE QDRANT")
    print("=" * 60)
    print(f"🔗 Conectando a: {qdrant_url}")
    print()

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Obtener lista de colecciones
            print("📦 Consultando colecciones...")
            response = await client.get(f"{qdrant_url}/collections")

            if response.status_code != 200:
                print(f"❌ Error: {response.status_code}")
                return

            data = response.json()
            collections = data.get("result", {}).get("collections", [])

            print(f"\n✅ Total de colecciones: {len(collections)}")
            print()

            if not collections:
                print("   No hay colecciones creadas aún.")
                return

            # Obtener información detallada de cada colección
            total_points = 0
            for collection_info in collections:
                collection_name = collection_info.get("name")
                print(f"📂 Colección: {collection_name}")

                # Obtener detalles de la colección
                detail_response = await client.get(
                    f"{qdrant_url}/collections/{collection_name}"
                )

                if detail_response.status_code == 200:
                    detail_data = detail_response.json()
                    result = detail_data.get("result", {})

                    points_count = result.get("points_count", 0)
                    vectors_count = result.get("vectors_count", 0)
                    indexed_vectors = result.get("indexed_vectors_count", 0)

                    print(f"   📊 Puntos (documentos): {points_count:,}")
                    print(f"   🔢 Vectores totales: {vectors_count:,}")
                    print(f"   🔍 Vectores indexados: {indexed_vectors:,}")

                    # Información de configuración
                    config = result.get("config", {})
                    vector_config = config.get("params", {}).get("vectors", {})

                    if isinstance(vector_config, dict):
                        # Vector único
                        if "size" in vector_config:
                            size = vector_config.get("size", 0)
                            distance = vector_config.get("distance", "Unknown")
                            print(f"   📏 Dimensión: {size}")
                            print(f"   📐 Distancia: {distance}")
                    else:
                        # Múltiples vectores (named vectors)
                        print(f"   🎯 Configuración multi-vector:")
                        for vec_name, vec_config in vector_config.items():
                            size = vec_config.get("size", 0)
                            distance = vec_config.get("distance", "Unknown")
                            print(f"      - {vec_name}: dim={size}, dist={distance}")

                    total_points += points_count
                    print()
                else:
                    print(f"   ❌ Error obteniendo detalles: {detail_response.status_code}")
                    print()

            print("=" * 60)
            print(f"📊 TOTAL DE DOCUMENTOS EN QDRANT: {total_points:,}")
            print("=" * 60)

    except httpx.ConnectError:
        print("❌ Error: No se puede conectar a Qdrant")
        print(f"   Verifica que Qdrant esté corriendo en {qdrant_url}")
        print("   💡 Si usas Docker: docker compose up -d qdrant")
    except Exception as e:
        print(f"❌ Error inesperado: {e}")


async def main():
    await get_qdrant_info()


if __name__ == "__main__":
    asyncio.run(main())
