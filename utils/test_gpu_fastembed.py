#!/usr/bin/env python3
"""
Script para verificar que fastembed esté usando GPU correctamente
"""
import os
import time
import subprocess

# Configurar cache
cache_dir = os.getenv("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")


def check_gpu_availability():
    """Verifica que las GPUs estén disponibles"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=5)
        print("🔍 GPUs disponibles:")
        print(result.stdout)
        return result.returncode == 0
    except Exception as e:
        print(f"❌ Error verificando GPUs: {e}")
        return False


def test_onnxruntime_providers():
    """Verifica qué providers tiene disponible ONNX Runtime"""
    try:
        import onnxruntime as ort
        print("\n🔍 ONNX Runtime providers disponibles:")
        providers = ort.get_available_providers()
        for provider in providers:
            print(f"  ✓ {provider}")

        if "CUDAExecutionProvider" in providers:
            print("\n✅ CUDAExecutionProvider está disponible!")

            # Verificar versión de onnxruntime
            print(f"\n📊 ONNX Runtime Info:")
            print(f"  Versión: {ort.__version__}")

            # Verificar info de CUDA si está disponible
            try:
                import torch
                if torch.cuda.is_available():
                    print(f"  CUDA disponible en PyTorch: ✓")
                    print(f"  CUDA version: {torch.version.cuda}")
                    print(f"  Dispositivos: {torch.cuda.device_count()}")
            except ImportError:
                print(f"  PyTorch no instalado (opcional)")
        else:
            print("\n⚠️  CUDAExecutionProvider NO está disponible")
            print("   Asegúrate de tener instalado onnxruntime-gpu y las librerías CUDA/cuDNN")

        return "CUDAExecutionProvider" in providers
    except Exception as e:
        print(f"❌ Error verificando ONNX Runtime: {e}")
        return False


def test_sparse_embeddings():
    """Test BM25 embeddings"""
    print("\n" + "="*80)
    print("🧪 Test 1: BM25 Sparse Embeddings")
    print("="*80)

    try:
        from fastembed import SparseTextEmbedding

        print("Inicializando modelo BM25...")
        model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            cache_dir=cache_dir,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )

        print(f"✓ Modelo BM25 cargado correctamente")

        # Test de embeddings
        texts = ["Hello world"] * 100
        start = time.time()
        embeddings = list(model.embed(texts))
        elapsed = time.time() - start

        print(f"✓ Embeddings generados: {len(embeddings)} textos en {elapsed:.3f}s")
        print(f"  Throughput: {len(texts)/elapsed:.1f} textos/seg")

        return True
    except Exception as e:
        print(f"❌ Error en BM25: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_colbert_embeddings():
    """Test ColBERT embeddings"""
    print("\n" + "="*80)
    print("🧪 Test 2: ColBERT Late Interaction Embeddings")
    print("="*80)

    try:
        from fastembed import LateInteractionTextEmbedding

        print("Inicializando modelo ColBERT...")
        print("(Esto puede tardar si necesita descargar el modelo)")

        # Nota: usar 'providers' en vez de 'cuda=True' para tener control explícito
        # 'device_ids' solo funciona cuando cuda=True, no con providers
        model = LateInteractionTextEmbedding(
            model_name="answerdotai/answerai-colbert-small-v1",
            cache_dir=cache_dir,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )

        print(f"✓ Modelo ColBERT cargado correctamente")

        # Test de embeddings
        texts = ["Hello world", "Machine learning with GPU"]
        print(f"\nGenerando embeddings para {len(texts)} textos...")

        start = time.time()
        embeddings = list(model.embed(texts))
        elapsed = time.time() - start

        print(f"✓ Embeddings generados: {len(embeddings)} textos en {elapsed:.3f}s")
        print(f"  Shape del primer embedding: {embeddings[0].shape}")
        print(f"  Throughput: {len(texts)/elapsed:.1f} textos/seg")

        # Verificar GPU usage durante batch más grande
        print("\n📊 Test con batch más grande para ver uso de GPU...")
        texts_large = ["Sample text for GPU testing"] * 50

        print("⏱️  Ejecutando... (monitorea nvidia-smi en otra terminal)")
        start = time.time()
        embeddings_large = list(model.embed(texts_large))
        elapsed = time.time() - start

        print(f"✓ Batch grande completado: {len(embeddings_large)} en {elapsed:.3f}s")
        print(f"  Throughput: {len(texts_large)/elapsed:.1f} textos/seg")

        return True
    except Exception as e:
        print(f"❌ Error en ColBERT: {e}")
        import traceback
        traceback.print_exc()
        return False


def monitor_gpu_during_test():
    """Instrucciones para monitorear GPU"""
    print("\n" + "="*80)
    print("💡 Para monitorear el uso de GPU en tiempo real:")
    print("="*80)
    print("Abre otra terminal y ejecuta:")
    print("  watch -n 0.5 nvidia-smi")
    print("\nO para logs continuos:")
    print("  nvidia-smi dmon -s u")
    print("="*80)


def main():
    import sys
    auto_run = "--auto" in sys.argv or "-y" in sys.argv

    print("🚀 Verificación de GPU en FastEmbed")
    print("="*80)

    # 1. Verificar GPUs
    if not check_gpu_availability():
        print("\n❌ No se detectaron GPUs. Verifica tu instalación de NVIDIA drivers.")
        return

    # 2. Verificar ONNX Runtime
    has_cuda = test_onnxruntime_providers()

    if not has_cuda:
        print("\n⚠️  CUDA no disponible en ONNX Runtime.")
        print("   Instala: pip install onnxruntime-gpu")
        print("   O usa: pip install fastembed-gpu (incluye onnxruntime-gpu)")
        return

    # 3. Instrucciones de monitoreo
    monitor_gpu_during_test()

    if not auto_run:
        try:
            input("\n⏸️  Presiona Enter cuando estés listo para ejecutar los tests...")
        except EOFError:
            print("\n⏩ Modo no-interactivo detectado, continuando automáticamente...")

    # 4. Test BM25
    test_sparse_embeddings()

    # 5. Test ColBERT
    test_colbert_embeddings()

    print("\n" + "="*80)
    print("✅ Tests completados!")
    print("="*80)
    print("\n💡 Revisa la salida de nvidia-smi para confirmar que hubo actividad GPU")
    print("   Si ves 'CUDAExecutionProvider' en los providers, está usando GPU correctamente")


if __name__ == "__main__":
    main()
