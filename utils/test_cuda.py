#!/usr/bin/env python3
"""
Script para verificar que ColBERT y Reranker usen GPU correctamente
"""
import sys
import time

def check_cuda_available():
    """Verifica si CUDA está disponible"""
    print("=" * 80)
    print("1. VERIFICACIÓN DE CUDA")
    print("=" * 80)

    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        print(f"✓ ONNX Runtime providers disponibles: {providers}")

        if "CUDAExecutionProvider" in providers:
            print("✓ CUDAExecutionProvider disponible")
            return True
        else:
            print("✗ CUDAExecutionProvider NO disponible")
            print("  Fastembed usa ONNX Runtime, necesitas instalar onnxruntime-gpu")
            return False
    except ImportError:
        print("✗ onnxruntime no instalado")
        return False


def test_colbert_cuda():
    """Prueba ColBERT con CUDA"""
    print("\n" + "=" * 80)
    print("2. TEST ColBERT CON CUDA")
    print("=" * 80)

    from fastembed import LateInteractionTextEmbedding

    print("Cargando modelo ColBERT con cuda=True...")
    start = time.time()

    try:
        model = LateInteractionTextEmbedding(
            model_name="answerdotai/answerai-colbert-small-v1",
            cuda=True,
            device_ids=[0, 1, 2, 3]
        )
        load_time = time.time() - start
        print(f"✓ Modelo cargado en {load_time:.2f}s")

        # Test de embedding
        print("\nGenerando embeddings de prueba...")
        texts = [
            "What is machine learning?",
            "How does deep learning work?",
            "Explain neural networks"
        ]

        start = time.time()
        embeddings = list(model.embed(texts))
        embed_time = time.time() - start

        print(f"✓ Embeddings generados en {embed_time:.3f}s")
        print(f"  Forma del embedding: {embeddings[0].shape}")
        print(f"  Velocidad: {len(texts) / embed_time:.1f} textos/seg")

        return True

    except Exception as e:
        print(f"✗ Error al cargar ColBERT con CUDA: {e}")
        return False


def test_colbert_cpu_comparison():
    """Compara velocidad CPU vs GPU"""
    print("\n" + "=" * 80)
    print("3. COMPARACIÓN CPU vs GPU")
    print("=" * 80)

    from fastembed import LateInteractionTextEmbedding

    texts = ["Test text"] * 10

    # Test CPU
    print("\nTest con CPU (cuda=False)...")
    try:
        model_cpu = LateInteractionTextEmbedding(
            model_name="answerdotai/answerai-colbert-small-v1",
            cuda=False
        )
        start = time.time()
        list(model_cpu.embed(texts))
        cpu_time = time.time() - start
        print(f"  CPU time: {cpu_time:.3f}s")
    except Exception as e:
        print(f"  Error: {e}")
        cpu_time = None

    # Test GPU
    print("\nTest con GPU (cuda=True)...")
    try:
        model_gpu = LateInteractionTextEmbedding(
            model_name="answerdotai/answerai-colbert-small-v1",
            cuda=True,
            device_ids=[0, 1, 2, 3]
        )
        start = time.time()
        list(model_gpu.embed(texts))
        gpu_time = time.time() - start
        print(f"  GPU time: {gpu_time:.3f}s")

        if cpu_time:
            speedup = cpu_time / gpu_time
            print(f"\n✓ Speedup GPU vs CPU: {speedup:.1f}x más rápido")
    except Exception as e:
        print(f"  Error: {e}")


def test_reranker_cuda():
    """Prueba Reranker con CUDA"""
    print("\n" + "=" * 80)
    print("4. TEST RERANKER CON CUDA")
    print("=" * 80)

    from fastembed.rerank.cross_encoder import TextCrossEncoder

    print("Cargando modelo Reranker con cuda=True...")
    start = time.time()

    try:
        reranker = TextCrossEncoder(
            model_name="jinaai/jina-reranker-v2-base-multilingual",
            cuda=True,
            device_ids=[0, 1, 2, 3]
        )
        load_time = time.time() - start
        print(f"✓ Modelo cargado en {load_time:.2f}s")

        # Test de reranking
        print("\nReranking de prueba...")
        query = "What is machine learning?"
        documents = [
            "Machine learning is a subset of AI",
            "Deep learning uses neural networks",
            "Python is a programming language",
            "Neural networks have layers"
        ]

        start = time.time()
        scores = list(reranker.rerank(query, documents))
        rerank_time = time.time() - start

        print(f"✓ Reranking completado en {rerank_time:.3f}s")
        print(f"  Scores: {[f'{s:.3f}' for s in scores[:3]]}")
        print(f"  Velocidad: {len(documents) / rerank_time:.1f} docs/seg")

        return True

    except Exception as e:
        print(f"✗ Error al cargar Reranker con CUDA: {e}")
        return False


def monitor_gpu_instructions():
    """Muestra instrucciones para monitorear GPU"""
    print("\n" + "=" * 80)
    print("5. MONITOREO DE GPU EN TIEMPO REAL")
    print("=" * 80)
    print("\nPara monitorear el uso de GPU durante las evaluaciones, ejecuta:")
    print("\n  watch -n 1 nvidia-smi")
    print("\nO para ver solo las GPUs con procesos activos:")
    print("\n  watch -n 1 'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv'")


def main():
    print("\n🔍 VERIFICACIÓN DE CUDA PARA FASTEMBED\n")

    # 1. Verificar CUDA
    cuda_available = check_cuda_available()

    if not cuda_available:
        print("\n" + "=" * 80)
        print("⚠️  SOLUCIÓN")
        print("=" * 80)
        print("\nPara habilitar GPU en fastembed, instala onnxruntime-gpu:")
        print("\n  pip install onnxruntime-gpu")
        print("\nO con uv:")
        print("\n  uv pip install onnxruntime-gpu")
        print("\nAsegúrate de que CUDA esté instalado en tu sistema.")
        sys.exit(1)

    # 2. Test ColBERT
    colbert_ok = test_colbert_cuda()

    # 3. Comparación CPU vs GPU
    test_colbert_cpu_comparison()

    # 4. Test Reranker
    reranker_ok = test_reranker_cuda()

    # 5. Instrucciones de monitoreo
    monitor_gpu_instructions()

    # Resumen
    print("\n" + "=" * 80)
    print("📊 RESUMEN")
    print("=" * 80)

    if colbert_ok and reranker_ok:
        print("\n✓ Todo funcionando correctamente con GPU")
        print("✓ ColBERT: OK")
        print("✓ Reranker: OK")
        print("\nPuedes ejecutar tus evaluaciones con confianza.")
    else:
        print("\n✗ Hay problemas con la configuración GPU")
        if not colbert_ok:
            print("✗ ColBERT: FALLO")
        if not reranker_ok:
            print("✗ Reranker: FALLO")


if __name__ == "__main__":
    main()
