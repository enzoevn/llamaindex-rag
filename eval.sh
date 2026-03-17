#!/bin/bash
# Helper script para evaluación desde la raíz del proyecto

cd "$(dirname "$0")/evaluation" || exit 1

if [ $# -eq 0 ]; then
    echo "Uso: ./eval.sh <config|all> [checkpoint_file]"
    echo ""
    echo "Configs disponibles:"
    echo "  dense               - Dense retrieval"
    echo "  bm25                - BM25 lexical search"
    echo "  colbert             - ColBERT retrieval"
    echo "  hybrid              - Hybrid dense + BM25"
    echo "  rerank              - Reranked hybrid"
    echo "  parallel            - Parallel retrieval"
    echo "  parallel-colbert    - Parallel ColBERT retrieval"
    echo "  parallel-synthesis  - Parallel synthesis with all candidates"
    echo "  parallel-synthesis-prompt - Parallel synthesis with custom prompts (v2)"
    echo "  all                 - Ejecutar todos los experimentos"
    echo ""
    echo "Ejemplos:"
    echo "  ./eval.sh dense"
    echo "  ./eval.sh dense checkpoint_dense_100samples_20260205_123456.json"
    echo "  ./eval.sh configs/dense.json"
    exit 1
fi

if [ "$1" == "all" ]; then
    echo "Ejecutando todos los experimentos..."
    ./run_all_experiments.sh
else
    CONFIG="$1"
    if [ "$CONFIG" != "dense" ] && [ "$CONFIG" != "bm25" ] && [ "$CONFIG" != "colbert" ] && \
       [ "$CONFIG" != "hybrid" ] && [ "$CONFIG" != "rerank" ] && \
       [ "$CONFIG" != "parallel" ] && [ "$CONFIG" != "parallel-colbert" ] && \
       [ "$CONFIG" != "parallel-synthesis" ] && [ "$CONFIG" != "parallel-synthesis-prompt" ]; then
        CONFIG_FILE="$1"
    else
        CONFIG_FILE="configs/${CONFIG}.json"
    fi

    # Si se proporciona un checkpoint, crear config temporal con checkpoint
    if [ -n "$2" ]; then
        CHECKPOINT_FILE="$2"
        echo "Evaluando desde checkpoint: $CHECKPOINT_FILE"

        # Crear config temporal con checkpoint usando Python
        TEMP_CONFIG=$(mktemp --suffix=.json)
        python3 -c "
import json
import sys

with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)

config['load_from_checkpoint'] = '$CHECKPOINT_FILE'
config['save_checkpoint'] = False

with open('$TEMP_CONFIG', 'w') as f:
    json.dump(config, f, indent=2)
"

        if [ $? -ne 0 ]; then
            echo "Error: No se pudo crear la configuración temporal"
            rm -f "$TEMP_CONFIG"
            exit 1
        fi

        echo "Usando configuración: $CONFIG_FILE (con checkpoint)"
        python run_ragas_eval.py "$TEMP_CONFIG"

        # Limpiar
        rm "$TEMP_CONFIG"
    else
        echo "Evaluando con configuración: $CONFIG_FILE"
        python run_ragas_eval.py "$CONFIG_FILE"
    fi
fi
