#!/usr/bin/env python3
"""
Script para comparar múltiples resultados de evaluación RAGAS
Genera tabla de comparación y análisis estadístico
"""

import json
import sys
from pathlib import Path
from typing import Any
import pandas as pd


def load_result_file(filepath: Path) -> dict[str, Any]:
    """Carga un archivo de resultados de evaluación"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_score(metrics_dict: dict, key: str) -> float:
    """Extrae score de una métrica, soportando tanto float como objeto {"score": ...}"""
    val = metrics_dict.get(key, 0)
    if isinstance(val, dict):
        return val.get("score", 0)
    return val or 0


def extract_metrics(result: dict) -> dict[str, Any]:
    """Extrae métricas clave de un resultado"""
    experiment = result.get("experiment", {})
    config = experiment.get("config", {})
    metrics = result.get("metrics", {})
    quality = metrics.get("quality", {})
    performance = metrics.get("performance", {})

    return {
        "method": config.get("search_endpoint", "unknown"),
        "dataset": config.get("dataset_name", "unknown"),
        "samples": config.get("num_samples", 0),
        "top_k": config.get("top_k", 0),
        "timestamp": experiment.get("timestamp", ""),
        # Métricas de calidad (soporta tanto float directo como objeto {"score": ...})
        "faithfulness": _get_score(quality, "faithfulness"),
        "answer_relevancy": _get_score(quality, "answer_relevancy"),
        "context_precision": _get_score(quality, "context_precision"),
        "context_recall": _get_score(quality, "context_recall"),
        # Métricas de rendimiento
        "avg_ms": performance.get("avg_ms", 0),
        "p50_ms": performance.get("p50_ms", 0),
        "p95_ms": performance.get("p95_ms", 0),
        "p99_ms": performance.get("p99_ms", 0),
    }


def compare_results(results_dir: Path, output_format: str = "table") -> None:
    """
    Compara todos los resultados de evaluación en el directorio

    Args:
        results_dir: Directorio con archivos eval_*.json
        output_format: 'table', 'markdown', o 'json'
    """
    # Buscar todos los archivos de resultados (excluir checkpoints)
    result_files = sorted(results_dir.glob("eval_*.json"))

    if not result_files:
        print(f"❌ No se encontraron archivos de evaluación en {results_dir}")
        print("   Ejecuta ./eval.sh <method> primero")
        return

    print(f"📊 Comparando {len(result_files)} evaluaciones...\n")

    # Extraer métricas de todos los archivos
    all_metrics = []
    for filepath in result_files:
        try:
            result = load_result_file(filepath)
            metrics = extract_metrics(result)
            metrics["file"] = filepath.name
            all_metrics.append(metrics)
        except Exception as e:
            print(f"⚠️  Error cargando {filepath.name}: {e}")

    if not all_metrics:
        print("❌ No se pudieron cargar métricas")
        return

    # Crear DataFrame
    df = pd.DataFrame(all_metrics)

    # Ordenar por método
    df = df.sort_values(by=["method", "timestamp"])

    if output_format == "json":
        # Output JSON
        print(json.dumps(all_metrics, indent=2, ensure_ascii=False))

    elif output_format == "markdown":
        # Output Markdown
        print_markdown_comparison(df)

    else:
        # Output tabla (default)
        print_table_comparison(df)


def print_table_comparison(df: pd.DataFrame) -> None:
    """Imprime comparación en formato tabla"""
    print("=" * 120)
    print("COMPARACIÓN DE EVALUACIONES RAGAS")
    print("=" * 120)

    # Tabla de calidad
    print("\n📈 MÉTRICAS DE CALIDAD")
    print("-" * 120)
    quality_df = df[["method", "samples", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]]
    quality_df = quality_df.round(4)
    print(quality_df.to_string(index=False))

    # Tabla de rendimiento
    print("\n⚡ MÉTRICAS DE RENDIMIENTO (ms)")
    print("-" * 120)
    perf_df = df[["method", "samples", "avg_ms", "p50_ms", "p95_ms", "p99_ms"]]
    perf_df = perf_df.round(0)
    print(perf_df.to_string(index=False))

    # Resumen estadístico
    print("\n📊 RESUMEN ESTADÍSTICO")
    print("-" * 120)

    # Agrupar por método (si hay múltiples ejecuciones del mismo método)
    grouped = df.groupby("method")

    print("\nPromedio por método:")
    summary = grouped[["faithfulness", "answer_relevancy", "context_precision", "context_recall", "avg_ms"]].mean()
    summary = summary.round(4)
    print(summary)

    # Mejor en cada métrica
    print("\n🏆 MEJORES RESULTADOS")
    print("-" * 120)

    best_metrics = {
        "Faithfulness": ("faithfulness", df.loc[df["faithfulness"].idxmax()], df["faithfulness"].max(), False),
        "Answer Relevancy": ("answer_relevancy", df.loc[df["answer_relevancy"].idxmax()], df["answer_relevancy"].max(), False),
        "Context Precision": ("context_precision", df.loc[df["context_precision"].idxmax()], df["context_precision"].max(), False),
        "Context Recall": ("context_recall", df.loc[df["context_recall"].idxmax()], df["context_recall"].max(), False),
        "Latencia (menor)": ("avg_ms", df.loc[df["avg_ms"].idxmin()], df["avg_ms"].min(), True),
    }

    for metric_name, (col_name, row, value, is_ms) in best_metrics.items():
        if is_ms:
            print(f"  {metric_name:20s}: {row['method']:15s} = {value:.0f}ms")
        else:
            print(f"  {metric_name:20s}: {row['method']:15s} = {value:.4f}")

    print("\n" + "=" * 120)


def print_markdown_comparison(df: pd.DataFrame) -> None:
    """Imprime comparación en formato Markdown"""
    print("# Comparación de Evaluaciones RAGAS\n")

    print("## Métricas de Calidad\n")
    quality_df = df[["method", "samples", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]]
    print(quality_df.to_markdown(index=False))

    print("\n## Métricas de Rendimiento (ms)\n")
    perf_df = df[["method", "samples", "avg_ms", "p50_ms", "p95_ms", "p99_ms"]]
    print(perf_df.to_markdown(index=False))

    print("\n## Mejores Resultados\n")
    print(f"- **Faithfulness**: {df.loc[df['faithfulness'].idxmax(), 'method']} ({df['faithfulness'].max():.4f})")
    print(f"- **Answer Relevancy**: {df.loc[df['answer_relevancy'].idxmax(), 'method']} ({df['answer_relevancy'].max():.4f})")
    print(f"- **Context Precision**: {df.loc[df['context_precision'].idxmax(), 'method']} ({df['context_precision'].max():.4f})")
    print(f"- **Context Recall**: {df.loc[df['context_recall'].idxmax(), 'method']} ({df['context_recall'].max():.4f})")
    print(f"- **Menor Latencia**: {df.loc[df['avg_ms'].idxmin(), 'method']} ({df['avg_ms'].min():.0f}ms)")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Compara resultados de evaluación RAGAS")
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="results",
        help="Directorio con archivos de resultados (default: results)"
    )
    parser.add_argument(
        "--format",
        choices=["table", "markdown", "json"],
        default="table",
        help="Formato de salida (default: table)"
    )

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"❌ Directorio no existe: {results_dir}")
        sys.exit(1)

    compare_results(results_dir, args.format)


if __name__ == "__main__":
    main()
