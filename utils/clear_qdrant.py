#!/usr/bin/env python3
"""
Script para limpiar colecciones de Qdrant
"""

import asyncio
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Cargar variables de entorno
env_file = Path(__file__).parent / ".env.local"
if env_file.exists():
    load_dotenv(env_file)
else:
    load_dotenv()


async def clear_collection(collection_name: str = None, confirm: bool = True):
    """Elimina una colección de Qdrant"""

    # Configuración
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = os.getenv("QDRANT_PORT", "6333")
    qdrant_url = f"http://{qdrant_host}:{qdrant_port}"

    if collection_name is None:
        collection_name = os.getenv("QDRANT_COLLECTION", "rag-llamaindex")

    print("=" * 70)
    print("  LIMPIAR COLECCIÓN DE QDRANT")
    print("=" * 70)
    print(f"🔗 URL: {qdrant_url}")
    print(f"📦 Colección: {collection_name}")
    print()

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Verificar que la colección existe
            response = await client.get(f"{qdrant_url}/collections/{collection_name}")

            if response.status_code == 404:
                print(f"ℹ️  La colección '{collection_name}' no existe. No hay nada que eliminar.")
                return

            if response.status_code != 200:
                print(f"❌ Error consultando colección: {response.status_code}")
                return

            # Obtener info de la colección
            data = response.json()
            points_count = data.get("result", {}).get("points_count", 0)

            print(f"📊 La colección contiene {points_count:,} documentos")
            print()

            # Confirmación
            if confirm:
                print("⚠️  ADVERTENCIA: Esta acción eliminará TODOS los documentos de la colección")
                response_text = input("¿Estás seguro? Escribe 'SI' para confirmar: ")

                if response_text.strip().upper() != "SI":
                    print("❌ Operación cancelada")
                    return
                print()

            # Eliminar la colección
            print(f"🗑️  Eliminando colección '{collection_name}'...")
            delete_response = await client.delete(
                f"{qdrant_url}/collections/{collection_name}"
            )

            if delete_response.status_code in [200, 204]:
                print(f"✅ Colección '{collection_name}' eliminada exitosamente")
                print()
                print("💡 La colección se recreará automáticamente en la próxima indexación")
            else:
                print(f"❌ Error eliminando colección: {delete_response.status_code}")
                print(delete_response.text)

    except httpx.ConnectError:
        print(f"❌ Error: No se puede conectar a Qdrant en {qdrant_url}")
        print("   💡 Verifica que Qdrant esté corriendo")
    except Exception as e:
        print(f"❌ Error inesperado: {e}")


async def list_collections():
    """Lista todas las colecciones"""

    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = os.getenv("QDRANT_PORT", "6333")
    qdrant_url = f"http://{qdrant_host}:{qdrant_port}"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{qdrant_url}/collections")

            if response.status_code != 200:
                print(f"❌ Error: {response.status_code}")
                return

            data = response.json()
            collections = data.get("result", {}).get("collections", [])

            print("\n📦 Colecciones disponibles:")
            if not collections:
                print("   (ninguna)")
            else:
                for col in collections:
                    print(f"   - {col['name']}")
            print()

    except Exception as e:
        print(f"❌ Error: {e}")


async def main():
    """Función principal"""

    # Argumentos de línea de comandos
    if len(sys.argv) > 1:
        if sys.argv[1] == "--list":
            await list_collections()
            return
        elif sys.argv[1] == "--force":
            # Sin confirmación
            await clear_collection(confirm=False)
            return
        else:
            # Nombre de colección específico
            await clear_collection(collection_name=sys.argv[1])
            return

    # Por defecto: limpiar la colección configurada
    await clear_collection()


if __name__ == "__main__":
    print()
    print("USO:")
    print("  python clear_qdrant.py              # Eliminar colección por defecto (con confirmación)")
    print("  python clear_qdrant.py --force      # Eliminar sin confirmación")
    print("  python clear_qdrant.py --list       # Listar colecciones")
    print("  python clear_qdrant.py <nombre>     # Eliminar colección específica")
    print()

    asyncio.run(main())
