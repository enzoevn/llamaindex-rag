#!/bin/bash
# Helper script para comparar resultados de evaluación

cd "$(dirname "$0")/evaluation" || exit 1

if [ "$1" == "--help" ] || [ "$1" == "-h" ]; then
    echo "Uso: ./compare.sh [formato]"
    echo ""
    echo "Formatos disponibles:"
    echo "  table     - Tabla en consola (default)"
    echo "  markdown  - Formato Markdown"
    echo "  json      - Formato JSON"
    echo ""
    echo "Ejemplos:"
    echo "  ./compare.sh"
    echo "  ./compare.sh markdown > comparison.md"
    echo "  ./compare.sh json > comparison.json"
    exit 0
fi

FORMAT="${1:-table}"

python compare_results.py results --format "$FORMAT"
