#!/usr/bin/env python3
"""
Script de verificación del sistema antes de ejecutar evaluaciones RAGAS
"""

import asyncio
import os
import sys
from pathlib import Path

import httpx


def print_status(check_name: str, passed: bool, message: str = ""):
    """Imprime el estado de una verificación"""
    status = "✅" if passed else "❌"
    print(f"{status} {check_name}")
    if message:
        print(f"   {message}")


async def check_rag_server(base_url: str = "http://localhost:8001") -> bool:
    """Verifica que el servidor RAG esté corriendo"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{base_url}/health", timeout=5.0)
            if response.status_code == 200:
                print_status("Servidor RAG", True, f"Disponible en {base_url}")
                return True
            else:
                print_status("Servidor RAG", False, f"Código de respuesta: {response.status_code}")
                return False
    except Exception as e:
        print_status("Servidor RAG", False, f"No disponible: {e}")
        print(f"   💡 Ejecuta: uv run uvicorn app.main:app --port 8001")
        return False


async def check_vllm_embed(base_url: str = "http://embed:8000") -> bool:
    """Verifica que el servicio de embeddings esté disponible"""
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            # Probar endpoint de embeddings con una petición simple
            response = await client.post(
                f"{base_url}/v1/embeddings",
                json={
                    "model": "Qwen/Qwen3-Embedding-8B",
                    "input": "test connection"
                }
            )
            if response.status_code == 200:
                data = response.json()
                # Verificar que devuelve embeddings
                if "data" in data and len(data["data"]) > 0:
                    print_status("Embedding Server", True, "Disponible y respondiendo")
                    return True
                else:
                    print_status("Embedding Server", False, "Respuesta inesperada")
                    return False
            else:
                print_status("Embedding Server", False, f"Código de respuesta: {response.status_code}")
                return False
    except Exception as e:
        print_status("Embedding Server", False, f"No disponible: {e}")
        print(f"   💡 Verifica que el contenedor vllm-embed esté corriendo: docker ps | grep vllm-embed")
        return False


async def check_vllm(base_url: str = "http://vllm:8080") -> bool:
    """Verifica que vLLM esté disponible"""
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            # vLLM usa API compatible con OpenAI
            response = await client.get(f"{base_url}/v1/models")
            if response.status_code == 200:
                data = response.json()
                models = data.get('data', [])
                print_status("vLLM Server", True, f"Disponible con {len(models)} modelo(s)")
                return True
            else:
                print_status("vLLM Server", False, f"Código de respuesta: {response.status_code}")
                return False
    except Exception as e:
        print_status("vLLM Server", False, f"No disponible: {e}")
        print(f"   💡 Verifica que el contenedor vLLM esté corriendo: docker ps | grep vllm")
        return False


async def check_vllm_models(base_url: str = "http://vllm:8080") -> bool:
    """Verifica los modelos cargados en vLLM"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{base_url}/v1/models", timeout=10.0)
            if response.status_code != 200:
                print_status("Modelos vLLM", False, "No se pudo obtener lista de modelos")
                return False

            data = response.json()
            models = data.get('data', [])

            if not models:
                print_status("Modelos vLLM", False, "No hay modelos cargados")
                return False

            for model in models:
                model_id = model.get('id', 'unknown')
                print_status(f"  Modelo {model_id}", True, "Cargado y listo")

            return True
    except Exception as e:
        print_status("Modelos vLLM", False, f"Error verificando: {e}")
        return False


async def check_reranker(base_url: str = "http://reranker:8000") -> bool:
    """Verifica que el Reranker esté disponible"""
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            # Probar endpoint de reranking con una petición simple
            response = await client.post(
                f"{base_url}/v1/rerank",
                json={
                    "model": "Qwen/Qwen3-Reranker-8B",
                    "query": "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a query, retrieve relevant passages that answer the query\n<Query>: test connection\n",
                    "documents": ["<Document>: test document<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"],
                    "top_n": 1,
                    "return_documents": False
                }
            )
            if response.status_code == 200:
                data = response.json()
                # Verificar que devuelve resultados
                if "results" in data:
                    print_status("Reranker Server", True, "Disponible y respondiendo")
                    return True
                else:
                    print_status("Reranker Server", False, "Respuesta inesperada")
                    return False
            else:
                print_status("Reranker Server", False, f"Código de respuesta: {response.status_code}")
                return False
    except Exception as e:
        print_status("Reranker Server", False, f"No disponible: {e}")
        print(f"   💡 Verifica que el contenedor reranker esté corriendo: docker ps | grep reranker")
        return False


def check_config_files() -> bool:
    """Verifica que existan archivos de configuración"""
    configs = [
        "evaluation/configs/dense.json",
        "evaluation/configs/bm25.json",
        "evaluation/configs/hybrid.json",
        "evaluation/configs/rerank.json",
    ]

    all_exist = True
    for config in configs:
        path = Path(config)
        config_name = path.name  # Solo el nombre del archivo para mostrar
        if path.exists():
            print_status(f"  {config_name}", True)
        else:
            print_status(f"  {config_name}", False, "No encontrado")
            all_exist = False

    return all_exist


def check_results_directory() -> bool:
    """Verifica o crea el directorio de resultados"""
    results_dir = Path("results")
    if results_dir.exists():
        print_status("Directorio results/", True, "Existe")
        return True
    else:
        try:
            results_dir.mkdir(exist_ok=True)
            print_status("Directorio results/", True, "Creado")
            return True
        except Exception as e:
            print_status("Directorio results/", False, f"Error creando: {e}")
            return False


def check_dependencies() -> bool:
    """Verifica que las dependencias estén instaladas"""
    required_packages = {
        "httpx": "httpx",
        "pandas": "pandas",
        "datasets": "datasets",
        "ragas": "ragas",
        "openai": "openai",
        "llama_index": "llama_index",
    }

    all_installed = True
    for display_name, import_name in required_packages.items():
        try:
            __import__(import_name.replace("-", "_"))
            print_status(f"  {display_name}", True)
        except ImportError:
            print_status(f"  {display_name}", False, "No instalado")
            all_installed = False

    if not all_installed:
        print("   💡 Ejecuta: uv sync")

    return all_installed


async def main():
    """Ejecuta todas las verificaciones"""
    print("=" * 80)
    print("  VERIFICACIÓN DEL SISTEMA RAGAS")
    print("=" * 80)
    print()

    # Obtener URLs de las variables de entorno o usar valores por defecto
    # Usar nombres de servicios Docker por defecto (funcionan dentro y fuera del contenedor con port mapping)
    vllm_main_url = os.getenv("VLLM_MAIN_URL", "http://vllm:8080/v1").removesuffix("/v1")
    reranker_url = os.getenv("RERANKER_URL", "http://reranker:8000/v1").removesuffix("/v1")
    embed_url = os.getenv("EMBED_URL", "http://embed:8000/v1").removesuffix("/v1")
    rag_url = os.getenv("RAG_BASE_URL", "http://rag-python-dev:8001")

    print(f"📡 URLs de servicios:")
    print(f"   RAG Server: {rag_url}")
    print(f"   vLLM Main: {vllm_main_url}")
    print(f"   Reranker: {reranker_url}")
    print(f"   Embeddings: {embed_url}")
    print()

    checks = []

    # 1. Verificar dependencias
    print("[1] Dependencias Python:")
    checks.append(check_dependencies())
    print()

    # 2. Verificar archivos de configuración
    print("[2] Archivos de configuración:")
    checks.append(check_config_files())
    print()

    # 3. Verificar directorio de resultados
    print("[3] Directorio de resultados:")
    checks.append(check_results_directory())
    print()

    # 4. Verificar servidor RAG
    print("[4] Servidor RAG:")
    checks.append(await check_rag_server(rag_url))
    print()

    # 5. Verificar vLLM Main (Generación)
    print("[5] Servidor vLLM Main:")
    vllm_ok = await check_vllm(vllm_main_url)
    checks.append(vllm_ok)
    print()

    # 6. Verificar modelos vLLM
    if vllm_ok:
        print("[6] Modelos vLLM Main:")
        checks.append(await check_vllm_models(vllm_main_url))
        print()

    # 7. Verificar Embeddings
    print("[7] Servidor Embeddings:")
    checks.append(await check_vllm_embed(embed_url))
    print()

    # 8. Verificar Reranker
    print("[8] Servidor Reranker:")
    reranker_ok = await check_reranker(reranker_url)
    checks.append(reranker_ok)
    print()

    # Resumen
    print("=" * 80)
    print("  RESUMEN")
    print("=" * 80)
    passed = sum(checks)
    total = len(checks)

    print(f"Verificaciones pasadas: {passed}/{total}")
    print()

    if all(checks):
        print("✅ ¡Sistema listo para ejecutar evaluaciones!")
        print()
        print("Comandos sugeridos:")
        print("  python run_ragas_eval.py experiment_config.json")
        print("  ./run_all_experiments.sh")
        return 0
    else:
        print("❌ Hay problemas que resolver antes de ejecutar evaluaciones")
        print()
        print("Por favor revisa los errores arriba y sigue las sugerencias 💡")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
