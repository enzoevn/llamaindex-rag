#!/usr/bin/env python3
"""
Script para comparar resultados de múltiples experimentos RAGAS
"""

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def load_experiment_result(file_path: Path) -> dict[str, Any]:
    """Carga un archivo de resultados de experimento"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_metrics(result: dict) -> dict:
    """Extrae métricas principales de un resultado"""
    # Handle both old format (metrics directly) and new format (metrics.quality)
    metrics = result['metrics']
    if 'quality' in metrics:
        quality_metrics = metrics['quality']
    else:
        quality_metrics = metrics

    return {
        'experiment': result['experiment']['name'],
        'search_method': result['experiment']['config']['search_endpoint'],
        'dataset': result['experiment']['config']['dataset_name'],
        'num_samples': result['experiment']['config']['num_samples'],
        'timestamp': result['experiment']['timestamp'],
        'faithfulness': quality_metrics['faithfulness'],
        'answer_relevancy': quality_metrics['answer_relevancy'],
        'context_precision': quality_metrics['context_precision'],
        'context_recall': quality_metrics['context_recall'],
    }


def compare_experiments(results_dir: str = "results"):
    """Compara todos los experimentos en el directorio de resultados"""
    results_path = Path(results_dir)

    if not results_path.exists():
        print(f"Error: Directorio no encontrado: {results_dir}")
        sys.exit(1)

    # Encontrar todos los archivos JSON
    json_files = list(results_path.glob("eval_*.json"))

    if not json_files:
        print(f"No se encontraron archivos de resultados en: {results_dir}")
        sys.exit(1)

    print(f"Encontrados {len(json_files)} archivos de resultados\n")

    # Cargar y extraer métricas
    all_metrics = []
    for file_path in sorted(json_files, key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            result = load_experiment_result(file_path)
            metrics = extract_metrics(result)
            metrics['file'] = file_path.name
            all_metrics.append(metrics)
        except Exception as e:
            print(f"Error procesando {file_path.name}: {e}")

    if not all_metrics:
        print("No se pudieron cargar métricas de ningún archivo")
        sys.exit(1)

    # Crear DataFrame
    df = pd.DataFrame(all_metrics)

    # Ordenar por search_method y timestamp
    df = df.sort_values(['search_method', 'timestamp'], ascending=[True, False])

    print("=" * 100)
    print("COMPARACIÓN DE EXPERIMENTOS")
    print("=" * 100)
    print()

    # Tabla resumen
    summary_columns = [
        'search_method', 'num_samples',
        'faithfulness', 'answer_relevancy',
        'context_precision', 'context_recall'
    ]

    print("Métricas por Método de Búsqueda:")
    print("-" * 100)

    summary_df = df[summary_columns].copy()

    # Formatear métricas a 4 decimales
    for col in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']:
        summary_df[col] = summary_df[col].apply(lambda x: f"{x:.4f}")

    print(summary_df.to_string(index=False))
    print()

    # Mejor método por cada métrica
    print("=" * 100)
    print("MEJORES MÉTODOS POR MÉTRICA")
    print("=" * 100)
    print()

    metrics_to_compare = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']

    for metric in metrics_to_compare:
        # Convertir de nuevo a float para comparar
        numeric_values = df[summary_columns].copy()
        for col in metrics_to_compare:
            numeric_values[col] = pd.to_numeric(df[col])

        best_idx = numeric_values[metric].idxmax()
        best_row = df.loc[best_idx]

        print(f"{metric.replace('_', ' ').title():20s}: {best_row['search_method']:15s} ({float(best_row[metric]):.4f})")

    # Promedio general
    print()
    print("=" * 100)
    print("PROMEDIO GENERAL POR MÉTODO")
    print("=" * 100)
    print()

    numeric_df = df.copy()
    for col in metrics_to_compare:
        numeric_df[col] = pd.to_numeric(numeric_df[col])

    avg_by_method = numeric_df.groupby('search_method')[metrics_to_compare].mean()
    avg_by_method['overall_avg'] = avg_by_method.mean(axis=1)
    avg_by_method = avg_by_method.sort_values('overall_avg', ascending=False)

    print(avg_by_method.to_string(float_format=lambda x: f"{x:.4f}"))
    print()

    # Ranking
    print("=" * 100)
    print("RANKING DE MÉTODOS (por promedio general)")
    print("=" * 100)
    print()

    for i, (method, row) in enumerate(avg_by_method.iterrows(), 1):
        print(f"{i}. {method:15s} - Promedio: {row['overall_avg']:.4f}")

    print()
    print(f"Total de experimentos comparados: {len(df)}")
    print()

    # Guardar comparación
    output_file = Path(results_dir) / "comparison_summary.csv"
    df.to_csv(output_file, index=False)
    print(f"✓ Comparación guardada en: {output_file}")


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    compare_experiments(results_dir)


if __name__ == "__main__":
    main()
