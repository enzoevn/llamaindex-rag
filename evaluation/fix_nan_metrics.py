#!/usr/bin/env python3
"""
Script para re-evaluar samples con NaN en métricas RAGAS
y actualizar el JSON de resultados original.
"""

import asyncio
import json
import sys
from pathlib import Path

import httpx
from datasets import load_dataset
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


def load_results(results_file: str) -> dict:
    """Carga el archivo de resultados"""
    with open(results_file, 'r') as f:
        content = f.read()
        # Replace NaN with null for proper JSON parsing
        content = content.replace(': NaN,', ': null,').replace(': NaN}', ': null}')
        return json.loads(content)


def find_nan_samples(results: dict) -> list[dict]:
    """Encuentra samples con NaN en faithfulness o answer_relevancy"""
    nan_samples = []

    for sample in results['per_sample']:
        has_nan = (
            sample.get('faithfulness') is None or
            sample.get('answer_relevancy') is None
        )
        if has_nan:
            nan_samples.append(sample)

    return nan_samples


async def re_evaluate_samples(nan_samples: list[dict], config: dict) -> list[dict]:
    """Re-evalúa samples con NaN usando RAGAS"""

    if not nan_samples:
        print("No hay samples con NaN para re-evaluar")
        return []

    print(f"\n🔄 Re-evaluando {len(nan_samples)} samples con NaN...")

    # Configurar LLM y embeddings para RAGAS
    llm = ChatOpenAI(
        model=config['llm_model'],
        base_url=config['ollama_base_url'],
        api_key="dummy",
        temperature=0,
    )

    embeddings = OpenAIEmbeddings(
        model=config['embedding_model'],
        base_url=config['vllm_embedding_url'],
        api_key="dummy",
    )

    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    # Configurar métricas RAGAS
    faithfulness = Faithfulness(llm=ragas_llm)
    answer_relevancy = AnswerRelevancy(
        llm=ragas_llm,
        embeddings=ragas_embeddings
    )
    context_precision = ContextPrecision(llm=ragas_llm)
    context_recall = ContextRecall(llm=ragas_llm)

    # Preparar dataset para RAGAS
    ragas_data = {
        "question": [s['question'] for s in nan_samples],
        "answer": [s['answer'] for s in nan_samples],
        "contexts": [s['contexts'] for s in nan_samples],
        "ground_truth": [s.get('ground_truth', '') for s in nan_samples],
    }

    # Evaluar con RAGAS (secuencialmente para estabilidad)
    print("⏳ Evaluando con RAGAS (esto puede tomar unos minutos)...")
    result = evaluate(
        ragas_data,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    # Actualizar samples con nuevas métricas
    updated_samples = []
    for i, sample in enumerate(nan_samples):
        sample['faithfulness'] = result['faithfulness'][i]
        sample['answer_relevancy'] = result['answer_relevancy'][i]
        sample['context_precision'] = result['context_precision'][i]
        sample['context_recall'] = result['context_recall'][i]
        updated_samples.append(sample)
        print(f"  ✓ Sample {sample['id']}: faithfulness={result['faithfulness'][i]:.2f}, relevancy={result['answer_relevancy'][i]:.2f}")

    return updated_samples


def update_results_file(results: dict, updated_samples: list[dict], output_file: str):
    """Actualiza el JSON de resultados con los samples re-evaluados"""

    if not updated_samples:
        print("No hay samples actualizados")
        return

    # Crear un mapa de ID -> sample actualizado
    updated_map = {s['id']: s for s in updated_samples}

    # Actualizar los samples en el resultado original
    for i, sample in enumerate(results['per_sample']):
        if sample['id'] in updated_map:
            results['per_sample'][i] = updated_map[sample['id']]

    # Recalcular métricas agregadas
    all_faithfulness = [s['faithfulness'] for s in results['per_sample'] if s.get('faithfulness') is not None]
    all_relevancy = [s['answer_relevancy'] for s in results['per_sample'] if s.get('answer_relevancy') is not None]
    all_precision = [s['context_precision'] for s in results['per_sample'] if s.get('context_precision') is not None]
    all_recall = [s['context_recall'] for s in results['per_sample'] if s.get('context_recall') is not None]

    results['metrics']['quality'] = {
        'faithfulness': sum(all_faithfulness) / len(all_faithfulness) if all_faithfulness else 0,
        'answer_relevancy': sum(all_relevancy) / len(all_relevancy) if all_relevancy else 0,
        'context_precision': sum(all_precision) / len(all_precision) if all_precision else 0,
        'context_recall': sum(all_recall) / len(all_recall) if all_recall else 0,
    }

    # Guardar JSON actualizado
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Archivo actualizado: {output_file}")
    print(f"   Métricas de calidad actualizadas:")
    print(f"   - Faithfulness: {results['metrics']['quality']['faithfulness']:.4f}")
    print(f"   - Answer Relevancy: {results['metrics']['quality']['answer_relevancy']:.4f}")


async def main():
    if len(sys.argv) < 2:
        print("""
Uso: python fix_nan_metrics.py <results_file.json>

Ejemplo:
  python fix_nan_metrics.py results/eval_parallel_2000samples_20260206_000338.json

Este script:
1. Encuentra samples con NaN en faithfulness o answer_relevancy
2. Re-evalúa solo esos samples con RAGAS
3. Actualiza el JSON original con las métricas corregidas
        """)
        sys.exit(1)

    results_file = sys.argv[1]

    if not Path(results_file).exists():
        print(f"❌ Error: Archivo no encontrado: {results_file}")
        sys.exit(1)

    print(f"📂 Cargando resultados: {results_file}")
    results = load_results(results_file)

    # Encontrar samples con NaN
    nan_samples = find_nan_samples(results)

    if not nan_samples:
        print("✅ No hay samples con NaN. El archivo ya está completo.")
        return

    print(f"⚠️  Encontrados {len(nan_samples)} samples con NaN ({len(nan_samples)/len(results['per_sample'])*100:.1f}%)")

    # Extraer config del resultado
    config = results['config']

    # Re-evaluar samples con NaN
    updated_samples = await re_evaluate_samples(nan_samples, config)

    # Actualizar archivo original
    output_file = results_file.replace('.json', '_fixed.json')
    update_results_file(results, updated_samples, output_file)

    print(f"\n🎉 Listo! Samples con NaN re-evaluados y guardados en: {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
