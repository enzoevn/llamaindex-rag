#!/bin/bash
# Helper script para indexación desde la raíz del proyecto

cd "$(dirname "$0")/indexing" || exit 1

if [ $# -eq 0 ]; then
    echo "Uso: ./index.sh <config>"
    echo ""
    echo "Configs disponibles:"
    echo "  test   - Indexar 5 documentos para pruebas"
    echo "  eval   - Indexar 2000 documentos para evaluación"
    echo ""
    echo "Ejemplo: ./index.sh test"
    exit 1
fi

CONFIG="$1"
if [ "$CONFIG" != "test" ] && [ "$CONFIG" != "eval" ]; then
    CONFIG_FILE="$1"
else
    CONFIG_FILE="configs/${CONFIG}.json"
fi

echo "Indexando con configuración: $CONFIG_FILE"
python index_documents.py "$CONFIG_FILE"
