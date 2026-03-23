#!/usr/bin/env python3
"""
Script para generar tabla de latencia por etapa del pipeline RAG.
Lee checkpoints y calcula avg/median/p95/p99 por cada etapa instrumentada.

Uso:
    python stage_latency.py checkpoint1.json checkpoint2.json ...
    python stage_latency.py results/checkpoint_*.json
    python stage_latency.py results/checkpoint_*.json --format markdown
"""

import json
import statistics
import sys
from pathlib import Path


def percentile(data: list[float], p: float) -> float:
    """Calcula percentil p (0-100) de una lista."""
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[f]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


def load_checkpoint(filepath: Path) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_stage_latencies(checkpoint: dict) -> dict:
    """Extrae latencias por etapa de un checkpoint."""
    config = checkpoint.get("config", {})
    method = config.get("search_endpoint", "unknown")
    responses = checkpoint.get("rag_responses", [])

    stage_data: dict[str, list[float]] = {}
    valid = 0

    for r in responses:
        metrics = r.get("metrics")
        if not metrics:
            continue
        valid += 1
        for key, value in metrics.items():
            if key not in stage_data:
                stage_data[key] = []
            stage_data[key].append(value)

    return {
        "method": method,
        "samples": valid,
        "total_responses": len(responses),
        "stages": stage_data,
    }


def format_table(results: list[dict]) -> str:
    """Genera tabla en formato consola."""
    lines = []
    lines.append("=" * 100)
    lines.append("LATENCIA POR ETAPA DEL PIPELINE (ms)")
    lines.append("=" * 100)

    for r in results:
        method = r["method"]
        samples = r["samples"]
        total = r["total_responses"]

        lines.append(f"\n{'─' * 100}")
        lines.append(f"  {method.upper()} ({samples}/{total} samples con métricas)")
        lines.append(f"{'─' * 100}")
        lines.append(
            f"  {'Etapa':<25s} {'Avg':>10s} {'Median':>10s} {'P95':>10s} {'P99':>10s}"
        )
        lines.append(f"  {'─' * 65}")

        for stage in sorted(r["stages"].keys()):
            vals = r["stages"][stage]
            if not vals:
                continue
            avg = statistics.mean(vals)
            med = statistics.median(vals)
            p95 = percentile(vals, 95)
            p99 = percentile(vals, 99)
            lines.append(
                f"  {stage:<25s} {avg:>10.1f} {med:>10.1f} {p95:>10.1f} {p99:>10.1f}"
            )

    lines.append(f"\n{'=' * 100}")
    return "\n".join(lines)


def format_markdown(results: list[dict]) -> str:
    """Genera tabla en formato Markdown."""
    lines = []
    lines.append("# Latencia por Etapa del Pipeline (ms)\n")

    for r in results:
        method = r["method"]
        samples = r["samples"]
        total = r["total_responses"]

        lines.append(f"## {method} ({samples}/{total} samples)\n")
        lines.append("| Etapa | Avg | Median | P95 | P99 |")
        lines.append("|-------|----:|-------:|----:|----:|")

        for stage in sorted(r["stages"].keys()):
            vals = r["stages"][stage]
            if not vals:
                continue
            avg = statistics.mean(vals)
            med = statistics.median(vals)
            p95 = percentile(vals, 95)
            p99 = percentile(vals, 99)
            lines.append(
                f"| {stage} | {avg:.1f} | {med:.1f} | {p95:.1f} | {p99:.1f} |"
            )

        lines.append("")

    return "\n".join(lines)


def format_csv(results: list[dict]) -> str:
    """Genera salida en formato CSV."""
    lines = []
    lines.append("method,stage,avg_ms,median_ms,p95_ms,p99_ms,samples")

    for r in results:
        for stage in sorted(r["stages"].keys()):
            vals = r["stages"][stage]
            if not vals:
                continue
            avg = statistics.mean(vals)
            med = statistics.median(vals)
            p95 = percentile(vals, 95)
            p99 = percentile(vals, 99)
            lines.append(
                f"{r['method']},{stage},{avg:.1f},{med:.1f},{p95:.1f},{p99:.1f},{r['samples']}"
            )

    return "\n".join(lines)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Genera tabla de latencia por etapa del pipeline RAG"
    )
    parser.add_argument(
        "checkpoints",
        nargs="+",
        help="Archivos checkpoint_*.json a analizar",
    )
    parser.add_argument(
        "--format",
        choices=["table", "markdown", "csv"],
        default="table",
        help="Formato de salida (default: table)",
    )

    args = parser.parse_args()

    results = []
    for filepath in args.checkpoints:
        path = Path(filepath)
        if not path.exists():
            print(f"⚠️  No existe: {path}", file=sys.stderr)
            continue
        try:
            checkpoint = load_checkpoint(path)
            r = extract_stage_latencies(checkpoint)
            if r["samples"] == 0:
                print(
                    f"⚠️  {path.name}: {r['method']} - sin métricas por etapa ({r['total_responses']} responses)",
                    file=sys.stderr,
                )
            else:
                results.append(r)
        except Exception as e:
            print(f"⚠️  Error cargando {path.name}: {e}", file=sys.stderr)

    if not results:
        print("❌ No se encontraron checkpoints con métricas por etapa", file=sys.stderr)
        sys.exit(1)

    if args.format == "markdown":
        print(format_markdown(results))
    elif args.format == "csv":
        print(format_csv(results))
    else:
        print(format_table(results))


if __name__ == "__main__":
    main()
