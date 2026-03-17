#!/bin/bash
# Script para ejecutar múltiples experimentos RAGAS de forma secuencial

set -e

echo "=================================================="
echo "  Ejecutando Suite de Experimentos RAGAS"
echo "=================================================="
echo ""

# Asegurarse de que el servidor RAG esté corriendo
echo "Verificando servidor RAG..."
if ! curl -s http://localhost:8001/health > /dev/null 2>&1; then
    echo "❌ Error: Servidor RAG no está corriendo en http://localhost:8001"
    echo "   Por favor ejecuta: uv run uvicorn app.main:app --port 8001"
    exit 1
fi
echo "✅ Servidor RAG disponible"
echo ""

# Lista de experimentos a ejecutar
EXPERIMENTS=(
    "configs/dense.json"
    "configs/bm25.json"
    "configs/colbert.json"
    "configs/hybrid.json"
    "configs/rerank.json"
    "configs/parallel.json"
    "configs/parallel-colbert.json"
)

# Contador de éxitos y fallos
SUCCESS=0
FAILED=0
FAILED_EXPERIMENTS=()

# Ejecutar cada experimento
for config in "${EXPERIMENTS[@]}"; do
    if [ -f "$config" ]; then
        echo "=================================================="
        echo "  Ejecutando: $config"
        echo "=================================================="
        echo ""

        if python run_ragas_eval.py "$config"; then
            echo ""
            echo "✅ Experimento completado: $config"
            ((SUCCESS++))
        else
            echo ""
            echo "❌ Experimento fallido: $config"
            ((FAILED++))
            FAILED_EXPERIMENTS+=("$config")
        fi
        echo ""
        echo "Esperando 5 segundos antes del siguiente experimento..."
        sleep 5
    else
        echo "⚠️  Configuración no encontrada: $config (saltando)"
        echo ""
    fi
done

# Resumen final
echo "=================================================="
echo "  RESUMEN DE EXPERIMENTOS"
echo "=================================================="
echo "Total ejecutados: $((SUCCESS + FAILED))"
echo "Exitosos:        $SUCCESS"
echo "Fallidos:        $FAILED"

if [ $FAILED -gt 0 ]; then
    echo ""
    echo "Experimentos fallidos:"
    for exp in "${FAILED_EXPERIMENTS[@]}"; do
        echo "  - $exp"
    done
fi

echo ""
echo "Resultados guardados en: results/"
ls -lth results/ | head -n 10

echo ""
echo "✅ Suite de experimentos completada"
