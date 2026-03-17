#!/usr/bin/env python3
"""
Pipeline de evaluación RAGAS para RAG
Ejecuta evaluación completa desde configuración JSON
"""

import asyncio
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

import json as _json
import re

import httpx
import pandas as pd
from datasets import Dataset, load_dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from ragas.metrics.base import MetricWithEmbeddings, MetricWithLLM
from ragas.run_config import RunConfig
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


_debug_logged = 0  # Limita prints de debug a los primeros N outputs


def _extract_json(text: str) -> str:
    """
    Extrae JSON del output del LLM de forma agresiva.
    Maneja: bloques markdown, texto antes/después del JSON, arrays y objetos.
    """
    global _debug_logged

    original = text
    result = None

    # 1. Bloque markdown ```json...``` o ```...```
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        result = match.group(1).strip()

    # 2. Objeto JSON en el texto (con posible texto antes/después)
    if result is None:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            candidate = match.group(0).strip()
            try:
                _json.loads(candidate)
                result = candidate
            except _json.JSONDecodeError:
                pass

    # 3. Array JSON
    if result is None:
        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            candidate = match.group(0).strip()
            try:
                _json.loads(candidate)
                result = candidate
            except _json.JSONDecodeError:
                pass

    if result is None:
        result = text.strip()

    # Debug: mostrar los primeros outputs para diagnosticar
    if _debug_logged < 3:
        changed = result != original.strip()
        print(f"\n[RAGAS_DEBUG #{_debug_logged + 1}] {'(modificado)' if changed else '(sin cambios)'}")
        print(f"  RAW  : {repr(original[:200])}")
        print(f"  CLEAN: {repr(result[:200])}")
        _debug_logged += 1

    return result


def _fix_generation(gen) -> None:
    """
    Limpia el content de una generación para que RAGAS pueda parsearlo.
    Maneja: content=None (thinking agotó max_tokens), markdown, texto extra.
    """
    content = gen.message.content

    # content=None ocurre cuando el reasoning-parser de vLLM extrae todo a 'reasoning'
    # y el modelo se quedó sin tokens antes de generar la respuesta real.
    # Intentamos recuperar la respuesta del campo 'reasoning' (lo que generó DESPUÉS de </think>)
    if not content:
        reasoning = gen.message.additional_kwargs.get("reasoning", "") or ""
        if reasoning:
            # El texto útil puede estar al final del reasoning, tras el bloque de pensamiento
            # Intentar extraer JSON del final del reasoning
            extracted = _extract_json(reasoning)
            if extracted != reasoning.strip():
                gen.message.content = extracted
                return
        # Sin contenido recuperable — dejar vacío para que RAGAS lo maneje
        gen.message.content = ""
        return

    if isinstance(content, str):
        gen.message.content = _extract_json(content)


class CleanOutputChatOpenAI(ChatOpenAI):
    """ChatOpenAI que extrae JSON limpio del output para que RAGAS pueda parsearlo."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for gen in result.generations:
            _fix_generation(gen)
        return result

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        result = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for gen in result.generations:
            _fix_generation(gen)
        return result


@dataclass
class ExperimentConfig:
    """Configuración del experimento"""
    # RAG Configuration
    rag_base_url: str
    search_endpoint: str  # dense, bm25, colbert, hybrid, rerank, parallel, parallel-colbert

    # Dataset Configuration
    dataset_name: str = "msmarco"  # msmarco, squad, natural_questions, trivia_qa
    num_samples: int = 5
    seed: int = 42  # Seed para muestreo aleatorio reproducible

    # Qdrant Collection (opcional - usa la colección por defecto del .env si no se especifica)
    qdrant_collection: str | None = None  # Ej: "rag-test-5docs", "rag-eval-1000docs"

    # RAGAS Configuration (usa vLLM con API compatible OpenAI)
    # IMPORTANTE: Usar nombres de servicio Docker si corre dentro de contenedor
    ollama_base_url: str = "http://vllm:8080/v1"  # vLLM para LLM
    llm_model: str = "Qwen/Qwen3.5-397B-A17B-FP8"
    embedding_model: str = "Qwen/Qwen3-Embedding-8B"
    vllm_embedding_url: str | None = "http://embed:8000/v1"  # vLLM embeddings
    max_tokens: int = 2048

    # Search Parameters
    top_k: int = 5

    # Evaluation Settings
    timeout: int = 300
    max_retries: int = 3
    query_parallel_workers: int | None = None  # Queries en paralelo (None = auto-calcular)
    ragas_max_workers: int = 1  # Workers paralelos para evaluación RAGAS (1 = sin paralelismo)

    # Output Settings
    results_dir: str = "results"
    save_per_sample: bool = True

    # Indexing Settings
    skip_indexing: bool = False  # Si True, no indexa documentos (asume que ya están en Qdrant)
    clear_collection: bool = False  # Si True, limpia la colección antes de indexar

    # Parallel-synthesis settings
    num_chunks: int = 3  # Número de chunks a reranquear y evaluar con LLM
    min_score: float = 0.0  # Score mínimo LLM para considerar un candidato
    prompt_profile: str | None = None  # Nombre del profile en app/prompts/<profile>/

    # Checkpoint Settings
    load_from_checkpoint: str | None = None  # Ruta a archivo checkpoint para cargar respuestas RAG
    save_checkpoint: bool = True  # Si True, guarda checkpoint después de recolectar respuestas


@dataclass
class DatasetItem:
    """Item del dataset de evaluación"""
    id: int
    question: str
    ground_truth: str
    contexts: list[str]


@dataclass
class RAGResponse:
    """Respuesta del RAG"""
    question_id: int
    question: str
    answer: str
    contexts: list[str]
    search_method: str
    latency_ms: float  # Latencia en milisegundos
    metrics: dict[str, float] | None = None  # Métricas detalladas del backend


class RAGASEvaluationPipeline:
    """Pipeline completo de evaluación RAGAS"""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.dataset_items: list[DatasetItem] = []
        self.rag_responses: list[RAGResponse] = []
        self.ragas_result: dict | None = None

        # Configurar colección de Qdrant si está especificada
        if config.qdrant_collection:
            os.environ["QDRANT_COLLECTION"] = config.qdrant_collection

        # Crear directorio de resultados
        Path(config.results_dir).mkdir(exist_ok=True)

    def print_header(self, title: str):
        """Imprime encabezado formateado"""
        print("\n" + "=" * 80)
        print(f"  {title}")
        print("=" * 80)

    def print_config(self):
        """Imprime la configuración del experimento"""
        self.print_header("CONFIGURACIÓN DEL EXPERIMENTO")
        print(f"Fecha/Hora:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n[RAG Configuration]")
        print(f"  Base URL:          {self.config.rag_base_url}")
        print(f"  Search Endpoint:   {self.config.search_endpoint}")
        print(f"  Top K:             {self.config.top_k}")
        print(f"\n[Dataset Configuration]")
        print(f"  Dataset:           {self.config.dataset_name}")
        print(f"  Num Samples:       {self.config.num_samples}")
        print(f"  Seed:              {self.config.seed}")
        print(f"\n[RAGAS Configuration]")
        print(f"  Ollama URL:        {self.config.ollama_base_url}")
        print(f"  LLM Model:         {self.config.llm_model}")
        print(f"  Embedding Model:   {self.config.embedding_model}")
        print(f"  Max Tokens:        {self.config.max_tokens}")
        print(f"  Timeout:           {self.config.timeout}s")
        print(f"  Max Retries:       {self.config.max_retries}")
        print(f"\n[Output Configuration]")
        print(f"  Results Dir:       {self.config.results_dir}")
        print(f"  Save Per Sample:   {self.config.save_per_sample}")

    async def check_server(self) -> bool:
        """Verifica si el servidor RAG está disponible"""
        self.print_header("VERIFICACIÓN DEL SERVIDOR RAG")
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(f"{self.config.rag_base_url}/health", timeout=10.0)
                data = response.json()
                print(f"✓ Servidor RAG disponible: {data}")
                return True
            except Exception as e:
                print(f"✗ Error: Servidor no disponible")
                print(f"  Detalles: {e}")
                print(f"\n  Solución: Ejecuta el servidor RAG:")
                print(f"    uv run uvicorn app.main:app --port {self.config.rag_base_url.split(':')[-1]}")
                return False

    def load_dataset(self):
        """Carga el dataset de evaluación"""
        self.print_header(f"CARGA DE DATASET: {self.config.dataset_name.upper()}")
        print(f"Cargando {self.config.num_samples} muestras (seed={self.config.seed})...")

        dataset_name = self.config.dataset_name
        num_samples = self.config.num_samples
        seed = self.config.seed

        if dataset_name == "msmarco":
            dataset = load_dataset("microsoft/ms_marco", "v2.1", split="validation")
            dataset = dataset.shuffle(seed=seed).select(range(min(num_samples * 3, len(dataset))))

            items = []
            for item in dataset:
                answer = item['answers'][0] if item['answers'] else ""
                if answer and answer != "No Answer Present.":
                    items.append(DatasetItem(
                        id=len(items),
                        question=item['query'],
                        ground_truth=answer,
                        contexts=[p for p in item['passages']['passage_text']]
                    ))
                if len(items) >= num_samples:
                    break

        elif dataset_name == "squad":
            dataset = load_dataset("rajpurkar/squad_v2", split="validation")
            dataset = dataset.shuffle(seed=seed).select(range(min(num_samples * 2, len(dataset))))

            items = []
            for item in dataset:
                answer = item['answers']['text'][0] if item['answers']['text'] else ""
                if answer:
                    items.append(DatasetItem(
                        id=len(items),
                        question=item['question'],
                        ground_truth=answer,
                        contexts=[item['context']]
                    ))
                if len(items) >= num_samples:
                    break

        elif dataset_name == "natural_questions":
            dataset = load_dataset("google-research-datasets/natural_questions_open", split="validation")
            dataset = dataset.shuffle(seed=seed).select(range(min(num_samples * 2, len(dataset))))

            items = []
            for item in dataset:
                answer = item['answer'][0] if item['answer'] else ""
                if answer:
                    items.append(DatasetItem(
                        id=len(items),
                        question=item['question'],
                        ground_truth=answer,
                        contexts=[]
                    ))
                if len(items) >= num_samples:
                    break

        elif dataset_name == "trivia_qa":
            dataset = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
            dataset = dataset.shuffle(seed=seed).select(range(min(num_samples * 2, len(dataset))))

            items = []
            for item in dataset:
                answer = item['answer']['value']
                if answer:
                    items.append(DatasetItem(
                        id=len(items),
                        question=item['question'],
                        ground_truth=answer,
                        contexts=[]
                    ))
                if len(items) >= num_samples:
                    break

        else:
            raise ValueError(f"Dataset desconocido: {dataset_name}")

        self.dataset_items = items
        print(f"✓ Dataset cargado: {len(items)} ejemplos válidos\n")

        # Mostrar ejemplos
        print("Primeras 3 muestras:")
        for item in items[:3]:
            print(f"  [{item.id}] {item.question[:70]}...")
            print(f"      → {item.ground_truth[:80]}...")

    async def index_documents(self):
        """Indexa documentos en el RAG"""
        self.print_header("INDEXACIÓN DE DOCUMENTOS")

        # Verificar si se debe saltar la indexación
        if self.config.skip_indexing:
            collection = self.config.qdrant_collection or os.getenv("QDRANT_COLLECTION", "rag-llamaindex")
            print(f"⏭️  Saltando indexación (skip_indexing=True)")
            print(f"   Usando colección pre-indexada: '{collection}'\n")
            return

        async with httpx.AsyncClient() as client:
            indexed = 0
            total_passages = sum(len(item.contexts) for item in self.dataset_items if item.contexts)
            for item in self.dataset_items:
                if item.contexts:
                    for p_idx, passage in enumerate(item.contexts):
                        if not passage.strip():
                            continue
                        title = f"context_{item.id}_p{p_idx}"

                        try:
                            response = await client.post(
                                f"{self.config.rag_base_url}/documents",
                                json={"title": title, "content": passage},
                                timeout=120.0
                            )
                            response.raise_for_status()
                            indexed += 1
                            if indexed % 50 == 0 or indexed <= 5:
                                print(f"  [{indexed}/{total_passages}] {title}")
                        except Exception as e:
                            print(f"  ✗ Error indexando {title}: {e}")

        print(f"✓ Indexación completada: {indexed} pasajes (de {len(self.dataset_items)} documentos)")

    async def query_rag(
        self,
        client: httpx.AsyncClient,
        question: str,
    ) -> tuple[str, list[str], float, dict[str, float] | None]:
        """Consulta el RAG y retorna respuesta + contextos + métricas"""
        endpoint = self.config.search_endpoint
        top_k = self.config.top_k

        if endpoint in ["dense", "bm25", "colbert", "hybrid"]:
            payload = {"question": question, "top_k": top_k}
        elif endpoint == "rerank":
            payload = {"question": question, "top_k": top_k, "final_k": min(5, top_k)}
        elif endpoint in ["parallel", "parallel-synthesis"]:
            payload = {"question": question, "top_k": top_k, "final_k": 5, "num_chunks": self.config.num_chunks, "min_score": self.config.min_score}
            if self.config.prompt_profile:
                payload["prompt_profile"] = self.config.prompt_profile
        elif endpoint == "parallel-colbert":
            payload = {"question": question, "num_chunks": self.config.num_chunks}
        else:
            raise ValueError(f"Endpoint desconocido: {endpoint}")

        # Medir latencia
        start_time = time.time()
        response = await client.post(
            f"{self.config.rag_base_url}/chat/{endpoint}",
            json=payload,
            timeout=180.0
        )
        latency_ms = (time.time() - start_time) * 1000  # Convertir a ms
        
        response.raise_for_status()
        data = response.json()

        if endpoint in ["dense", "bm25", "colbert"]:
            answer = data["answer"]
            contexts = [s["content"] for s in data["sources"]]

        elif endpoint == "hybrid":
            answer = data["answer"]
            contexts = []
            seen = set()
            for r in data["dense_results"] + data["bm25_results"]:
                if r["content"] not in seen:
                    contexts.append(r["content"])
                    seen.add(r["content"])

        elif endpoint == "rerank":
            answer = data["answer"]
            contexts = [r["content"] for r in data["reranked_results"]]

        elif endpoint in ["parallel", "parallel-colbert"]:
            answer = data["best_answer"]
            contexts = [e["content"] for e in data["evaluations"]]

        elif endpoint == "parallel-synthesis":
            answer = data["synthesized_answer"]
            # Limpiar citations [[N]] y markdown headers para RAGAS
            answer = re.sub(r'\[\[\d+\]\]', '', answer)
            answer = re.sub(r'#{1,4}\s+', '', answer)
            answer = re.sub(r'\*{2,3}([^*]+)\*{2,3}', r'\1', answer)
            answer = answer.strip()
            contexts = [c["content"] for c in data["candidates"]]

        # Extraer métricas detalladas si están disponibles
        metrics = data.get("metrics", None)

        return answer, contexts, latency_ms, metrics

    def _calculate_optimal_query_workers(self) -> int:
        """Calcula el número óptimo de workers para queries paralelas"""
        if self.config.query_parallel_workers is not None:
            return self.config.query_parallel_workers

        # Endpoints que hacen múltiples llamadas a Ollama en paralelo
        parallel_endpoints = {
            "parallel": 3,  # 3 chunks evaluados en paralelo
            "parallel-colbert": 3
        }

        ollama_parallel = int(os.getenv("OLLAMA_NUM_PARALLEL", "10"))

        if self.config.search_endpoint in parallel_endpoints:
            # Calcular para no exceder OLLAMA_NUM_PARALLEL
            chunks_per_query = parallel_endpoints[self.config.search_endpoint]
            max_workers = max(1, ollama_parallel // chunks_per_query)
            print(f"⚠️  Endpoint '{self.config.search_endpoint}' usa {chunks_per_query} chunks/query")
            print(f"   Limitando a {max_workers} queries paralelas (OLLAMA_NUM_PARALLEL={ollama_parallel})")
            return max_workers
        else:
            # Endpoints normales: escalar con Ollama (max 20 para balance)
            return min(20, ollama_parallel)

    async def collect_rag_responses(self):
        """Recolecta respuestas del RAG en paralelo"""
        self.print_header(f"CONSULTA AL RAG: {self.config.search_endpoint.upper()}")

        # Calcular paralelismo óptimo
        parallel_workers = self._calculate_optimal_query_workers()
        print(f"⚡ Paralelismo: {parallel_workers} queries concurrentes\n")

        responses = []
        semaphore = asyncio.Semaphore(parallel_workers)
        lock = asyncio.Lock()
        completed = 0

        async def query_single_item(item, client):
            """Query un solo item con control de concurrencia"""
            nonlocal completed

            async with semaphore:
                try:
                    answer, contexts, latency_ms, metrics = await self.query_rag(client, item.question)

                    # Usar backend total_ms como latencia principal (excluye tiempo en cola)
                    # Si no está disponible, usar la latencia HTTP como fallback
                    rag_latency = metrics.get('total_ms', latency_ms) if metrics else latency_ms

                    response = RAGResponse(
                        question_id=item.id,
                        question=item.question,
                        answer=answer,
                        contexts=contexts,
                        search_method=self.config.search_endpoint,
                        latency_ms=rag_latency,  # Latencia del RAG (sin cola)
                        metrics=metrics
                    )

                    async with lock:
                        completed += 1
                        print(f"[{completed}/{len(self.dataset_items)}] {item.question[:60]}...")
                        print(f"  → {answer[:80]}...")

                        # Usar backend_total como latencia principal (excluye tiempo en cola)
                        if metrics and 'total_ms' in metrics:
                            backend_total = metrics.get('total_ms', 0)
                            emb = metrics.get('embedding_ms', 0)
                            search = metrics.get('search_ms', 0)

                            # Detectar tipo de endpoint por las métricas disponibles
                            if 'evaluation_ms' in metrics:
                                # parallel-synthesis / parallel
                                rerank = metrics.get('rerank_ms', 0)
                                evaluation = metrics.get('evaluation_ms', 0)
                                synthesis = metrics.get('synthesis_ms', 0)
                                print(f"  ⏱  Latencia RAG: {backend_total:.0f}ms (Emb={emb:.0f} + Search={search:.0f} + Rerank={rerank:.0f} + Eval={evaluation:.0f} + Synth={synthesis:.0f})")
                            else:
                                gen = metrics.get('generation_ms', 0)
                                print(f"  ⏱  Latencia RAG: {backend_total:.0f}ms (Emb={emb:.0f} + Search={search:.0f} + Gen={gen:.0f})")

                            # Mostrar HTTP total solo si hay diferencia significativa (>20%)
                            if latency_ms > backend_total * 1.2:
                                print(f"     └─ HTTP total: {latency_ms:.0f}ms (incluye tiempo en cola)")
                        else:
                            # Fallback si no hay métricas del backend
                            print(f"  ⏱  Latencia: {latency_ms:.0f}ms")
                        print()

                    return response

                except Exception as e:
                    async with lock:
                        completed += 1
                        print(f"[{completed}/{len(self.dataset_items)}] {item.question[:60]}...")
                        print(f"  ✗ Error: {e}\n")

                    return RAGResponse(
                        question_id=item.id,
                        question=item.question,
                        answer="Error: No se pudo obtener respuesta",
                        contexts=[],
                        search_method=self.config.search_endpoint,
                        latency_ms=0.0
                    )

        # Cliente HTTP con límites altos
        async with httpx.AsyncClient(
            timeout=self.config.timeout,
            limits=httpx.Limits(
                max_connections=parallel_workers * 2,
                max_keepalive_connections=parallel_workers
            )
        ) as client:
            # Crear todas las tareas
            tasks = [query_single_item(item, client) for item in self.dataset_items]

            # Ejecutar en paralelo
            responses = await asyncio.gather(*tasks)

        self.rag_responses = responses

        # Calcular estadísticas de latencia
        latencies = [r.latency_ms for r in responses if r.latency_ms > 0]
        if latencies:
            avg_latency = sum(latencies) / len(latencies)
            min_latency = min(latencies)
            max_latency = max(latencies)
            print(f"\n✓ Recolectadas {len(responses)} respuestas")
            print(f"  Latencia promedio: {avg_latency:.0f}ms")
            print(f"  Latencia min/max: {min_latency:.0f}ms / {max_latency:.0f}ms")
        else:
            print(f"\n✓ Recolectadas {len(responses)} respuestas")

    def save_rag_responses_checkpoint(self) -> Path:
        """Guarda checkpoint de respuestas RAG (antes de evaluación RAGAS)"""
        self.print_header("GUARDANDO CHECKPOINT DE RESPUESTAS RAG")

        # Generar nombre de archivo
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        suffix_parts = []
        if self.config.prompt_profile:
            suffix_parts.append(self.config.prompt_profile)
        if self.config.min_score > 0:
            suffix_parts.append(f"minscore{int(self.config.min_score)}")
        suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else ""
        filename = f"checkpoint_{self.config.search_endpoint}{suffix}_{self.config.num_samples}samples_{timestamp}.json"
        checkpoint_file = Path(self.config.results_dir) / filename

        # Preparar datos del checkpoint
        checkpoint_data = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "search_endpoint": self.config.search_endpoint,
                "dataset_name": self.config.dataset_name,
                "num_samples": self.config.num_samples,
                "qdrant_collection": self.config.qdrant_collection,
            },
            "config": asdict(self.config),
            "dataset_items": [
                {
                    "id": item.id,
                    "question": item.question,
                    "ground_truth": item.ground_truth,
                    "contexts": item.contexts,
                }
                for item in self.dataset_items
            ],
            "rag_responses": [
                {
                    "question_id": resp.question_id,
                    "question": resp.question,
                    "answer": resp.answer,
                    "contexts": resp.contexts,
                    "search_method": resp.search_method,
                    "latency_ms": resp.latency_ms,
                    "metrics": resp.metrics,
                }
                for resp in self.rag_responses
            ],
        }

        # Guardar checkpoint
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)

        print(f"✓ Checkpoint guardado: {checkpoint_file}")
        print(f"  Respuestas: {len(self.rag_responses)}")
        print(f"  Tamaño: {checkpoint_file.stat().st_size / 1024:.2f} KB")
        print(f"\n💡 Para reanudar desde este checkpoint:")
        print(f'   "load_from_checkpoint": "{checkpoint_file.name}"')

        return checkpoint_file

    def load_rag_responses_checkpoint(self, checkpoint_path: str):
        """Carga checkpoint de respuestas RAG previamente guardadas"""
        self.print_header("CARGANDO CHECKPOINT DE RESPUESTAS RAG")

        checkpoint_file = Path(self.config.results_dir) / checkpoint_path
        if not checkpoint_file.exists():
            # Intentar como ruta absoluta
            checkpoint_file = Path(checkpoint_path)
            if not checkpoint_file.exists():
                raise FileNotFoundError(f"Checkpoint no encontrado: {checkpoint_path}")

        print(f"Cargando desde: {checkpoint_file}")

        with open(checkpoint_file, "r", encoding="utf-8") as f:
            checkpoint_data = json.load(f)

        # Restaurar dataset_items
        self.dataset_items = [
            DatasetItem(
                id=item["id"],
                question=item["question"],
                ground_truth=item["ground_truth"],
                contexts=item["contexts"],
            )
            for item in checkpoint_data["dataset_items"]
        ]

        # Restaurar rag_responses
        self.rag_responses = [
            RAGResponse(
                question_id=resp["question_id"],
                question=resp["question"],
                answer=resp["answer"],
                contexts=resp["contexts"],
                search_method=resp["search_method"],
                latency_ms=resp["latency_ms"],
                metrics=resp.get("metrics", None),
            )
            for resp in checkpoint_data["rag_responses"]
        ]

        # Truncar al num_samples del config actual
        if len(self.dataset_items) > self.config.num_samples:
            print(f"  Truncando de {len(self.dataset_items)} a {self.config.num_samples} muestras")
            self.dataset_items = self.dataset_items[:self.config.num_samples]
            self.rag_responses = self.rag_responses[:self.config.num_samples]

        print(f"✓ Checkpoint cargado exitosamente")
        print(f"  Respuestas: {len(self.rag_responses)}")
        print(f"  Dataset: {checkpoint_data['metadata']['dataset_name']}")
        print(f"  Endpoint: {checkpoint_data['metadata']['search_endpoint']}")
        print(f"  Creado: {checkpoint_data['metadata']['created_at']}")

    def setup_ragas(self):
        """Configura RAGAS con vLLM (API compatible OpenAI)"""
        self.print_header("CONFIGURACIÓN DE RAGAS")

        os.environ["OPENAI_API_KEY"] = "dummy"

        # vLLM no soporta thinking_token_budget todavía (feature request #17887).
        # max_tokens + input deben caber en max_model_len (180224).
        # 32768 deja ~147k tokens para input.
        ragas_max_tokens = max(self.config.max_tokens, 32768)

        langchain_llm = CleanOutputChatOpenAI(
            model=self.config.llm_model,
            openai_api_key="dummy",
            openai_api_base=self.config.ollama_base_url,
            max_tokens=ragas_max_tokens,
            temperature=0,
            timeout=self.config.timeout,
            n=1,
        )
        self.ragas_llm = LangchainLLMWrapper(langchain_llm)
        print(f"✓ LLM configurado: {self.config.llm_model} (max_tokens={ragas_max_tokens})")

        # Configurar embeddings con vLLM
        # Usar URL separada para embeddings si está especificada
        embedding_base_url = self.config.vllm_embedding_url or self.config.ollama_base_url

        langchain_embeddings = OpenAIEmbeddings(
            model=self.config.embedding_model,
            openai_api_key="dummy",
            openai_api_base=embedding_base_url
        )
        self.ragas_embeddings = LangchainEmbeddingsWrapper(langchain_embeddings)
        print(f"✓ Embeddings configurados: {self.config.embedding_model}")
        print(f"  Embedding URL: {embedding_base_url}")

        # Crear métricas
        self.metrics = [
            Faithfulness(),
            AnswerRelevancy(strictness=3),
            ContextPrecision(),
            ContextRecall(),
        ]

        run_config = RunConfig(
            timeout=self.config.timeout,
            max_retries=self.config.max_retries,
            max_workers=self.config.ragas_max_workers,
        )

        for metric in self.metrics:
            if isinstance(metric, MetricWithLLM):
                metric.llm = self.ragas_llm
            if isinstance(metric, MetricWithEmbeddings):
                metric.embeddings = self.ragas_embeddings
            metric.init(run_config)

        print(f"✓ Métricas configuradas: Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall")

    def evaluate_with_ragas(self):
        """Ejecuta evaluación RAGAS"""
        self.print_header("EVALUACIÓN CON RAGAS")

        # Preparar datos
        evaluation_data = {
            'question': [item.question for item in self.dataset_items],
            'answer': [resp.answer for resp in self.rag_responses],
            'contexts': [resp.contexts for resp in self.rag_responses],
            'ground_truth': [item.ground_truth for item in self.dataset_items],
        }

        ragas_dataset = Dataset.from_dict(evaluation_data)

        print(f"Ejecutando evaluación...")
        print(f"  Muestras:  {len(self.dataset_items)}")
        print(f"  Método:    {self.config.search_endpoint}")
        print(f"  Métricas:  4 (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall)")
        print()

        # Evaluar
        run_config = RunConfig(
            timeout=self.config.timeout,
            max_retries=self.config.max_retries,
            max_workers=self.config.ragas_max_workers,
        )
        self.ragas_result = evaluate(
            ragas_dataset,
            metrics=self.metrics,
            run_config=run_config,
        )

        print("✓ Evaluación completada")

    def safe_mean(self, values: list[float]) -> float:
        """Calcula promedio ignorando NaN"""
        valid = [v for v in values if not math.isnan(v)]
        return sum(valid) / len(valid) if valid else 0.0

    def print_results(self):
        """Imprime resultados de la evaluación"""
        self.print_header(f"RESULTADOS - {self.config.search_endpoint.upper()}")

        metrics = {
            "Faithfulness": self.safe_mean(self.ragas_result['faithfulness']),
            "Answer Relevancy": self.safe_mean(self.ragas_result['answer_relevancy']),
            "Context Precision": self.safe_mean(self.ragas_result['context_precision']),
            "Context Recall": self.safe_mean(self.ragas_result['context_recall']),
        }

        print("[Métricas de Calidad RAGAS]")
        for name, value in metrics.items():
            print(f"  {name:20s}: {value:.4f}")

        # Estadísticas de latencia
        latencies = [r.latency_ms for r in self.rag_responses if r.latency_ms > 0]
        if latencies:
            latencies_sorted = sorted(latencies)
            n = len(latencies_sorted)
            p50 = latencies_sorted[n // 2]
            p95 = latencies_sorted[int(n * 0.95)] if n > 1 else latencies_sorted[0]
            p99 = latencies_sorted[int(n * 0.99)] if n > 1 else latencies_sorted[0]

            print(f"\n[Métricas de Rendimiento]")
            print(f"  {'Latencia promedio':20s}: {sum(latencies)/len(latencies):.0f}ms")
            print(f"  {'Latencia mínima':20s}: {min(latencies):.0f}ms")
            print(f"  {'Latencia máxima':20s}: {max(latencies):.0f}ms")
            print(f"  {'Latencia p50':20s}: {p50:.0f}ms")
            print(f"  {'Latencia p95':20s}: {p95:.0f}ms")
            print(f"  {'Latencia p99':20s}: {p99:.0f}ms")

        print(f"\n  {'Muestras':20s}: {len(self.dataset_items)}")

        # Mostrar detalles por muestra
        print(f"\n{'='*80}")
        print("DETALLES POR MUESTRA")
        print("="*80)
        for i in range(len(self.dataset_items)):
            f = self.ragas_result['faithfulness'][i]
            a = self.ragas_result['answer_relevancy'][i]
            cp = self.ragas_result['context_precision'][i]
            cr = self.ragas_result['context_recall'][i]

            f_str = f"{f:.3f}" if not math.isnan(f) else "N/A"
            a_str = f"{a:.3f}" if not math.isnan(a) else "N/A"
            cp_str = f"{cp:.3f}" if not math.isnan(cp) else "N/A"
            cr_str = f"{cr:.3f}" if not math.isnan(cr) else "N/A"

            lat = self.rag_responses[i].latency_ms

            print(f"[{i}] F={f_str} | AR={a_str} | CP={cp_str} | CR={cr_str} | ⏱{lat:.0f}ms")
            print(f"    Q: {self.dataset_items[i].question[:60]}...")

    def save_results(self) -> Path:
        """Guarda resultados en archivo JSON"""
        self.print_header("GUARDANDO RESULTADOS")

        # Generar nombre de archivo
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        suffix_parts = []
        if self.config.prompt_profile:
            suffix_parts.append(self.config.prompt_profile)
        if self.config.min_score > 0:
            suffix_parts.append(f"minscore{int(self.config.min_score)}")
        suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else ""
        filename = f"eval_{self.config.search_endpoint}{suffix}_{self.config.num_samples}samples_{timestamp}.json"
        output_file = Path(self.config.results_dir) / filename

        # Calcular estadísticas de latencia
        latencies = [r.latency_ms for r in self.rag_responses if r.latency_ms > 0]
        latency_stats = {}
        if latencies:
            latencies_sorted = sorted(latencies)
            n = len(latencies_sorted)
            latency_stats = {
                "avg_ms": sum(latencies) / len(latencies),
                "min_ms": min(latencies),
                "max_ms": max(latencies),
                "p50_ms": latencies_sorted[n // 2],
                "p95_ms": latencies_sorted[int(n * 0.95)] if n > 1 else latencies_sorted[0],
                "p99_ms": latencies_sorted[int(n * 0.99)] if n > 1 else latencies_sorted[0],
            }

        # Preparar resultados
        results = {
            "experiment": {
                "name": f"RAG Evaluation - {self.config.search_endpoint}",
                "timestamp": datetime.now().isoformat(),
                "config": asdict(self.config),
            },
            "metrics": {
                "quality": {
                    metric_name: {
                        "score": self.safe_mean(self.ragas_result[metric_name]),
                        "valid_samples": sum(1 for v in self.ragas_result[metric_name] if not math.isnan(v)),
                        "nan_samples": sum(1 for v in self.ragas_result[metric_name] if math.isnan(v)),
                        "total_samples": len(self.ragas_result[metric_name]),
                    }
                    for metric_name in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
                },
                "performance": latency_stats,
            },
        }

        # Agregar resultados por muestra si está habilitado
        if self.config.save_per_sample:
            results["per_sample"] = [
                {
                    "id": i,
                    "question": self.dataset_items[i].question,
                    "ground_truth": self.dataset_items[i].ground_truth,
                    "answer": self.rag_responses[i].answer,
                    "contexts": self.rag_responses[i].contexts,
                    "latency_ms": self.rag_responses[i].latency_ms,
                    "metrics": self.rag_responses[i].metrics,
                    "faithfulness": self.ragas_result['faithfulness'][i],
                    "answer_relevancy": self.ragas_result['answer_relevancy'][i],
                    "context_precision": self.ragas_result['context_precision'][i],
                    "context_recall": self.ragas_result['context_recall'][i],
                }
                for i in range(len(self.dataset_items))
            ]

        # Guardar
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str, ensure_ascii=False)

        print(f"✓ Resultados guardados en: {output_file}")
        print(f"  Tamaño: {output_file.stat().st_size / 1024:.2f} KB")

        return output_file

    async def run(self):
        """Ejecuta el pipeline completo"""
        start_time = datetime.now()

        # 1. Imprimir configuración
        self.print_config()

        # Si hay checkpoint, cargar desde ahí y saltar pasos previos
        if self.config.load_from_checkpoint:
            self.load_rag_responses_checkpoint(self.config.load_from_checkpoint)
            print("\n⏩ Saltando recolección de respuestas (cargadas desde checkpoint)")
        else:
            # 2. Verificar servidor
            if not await self.check_server():
                sys.exit(1)

            # 3. Cargar dataset
            self.load_dataset()

            # 4. Indexar documentos
            await self.index_documents()

            # 5. Consultar RAG
            await self.collect_rag_responses()

            # 6. Guardar checkpoint si está habilitado
            if self.config.save_checkpoint:
                self.save_rag_responses_checkpoint()

        # 7. Configurar RAGAS
        self.setup_ragas()

        # 8. Evaluar
        self.evaluate_with_ragas()

        # 9. Mostrar resultados
        self.print_results()

        # 9. Guardar resultados
        output_file = self.save_results()

        # Resumen final
        duration = (datetime.now() - start_time).total_seconds()
        self.print_header("PIPELINE COMPLETADO")
        print(f"Duración total: {duration:.2f} segundos")
        print(f"Archivo de salida: {output_file}")
        print(f"\n✓ Evaluación exitosa!")


def load_config_from_file(config_file: str) -> ExperimentConfig:
    """Carga configuración desde archivo JSON"""
    with open(config_file, 'r') as f:
        data = json.load(f)
    return ExperimentConfig(**data)


async def main():
    """Función principal"""
    if len(sys.argv) < 2:
        print("Uso: python run_ragas_eval.py <config.json>")
        print("\nEjemplo:")
        print("  python run_ragas_eval.py experiment_config.json")
        sys.exit(1)

    config_file = sys.argv[1]

    if not Path(config_file).exists():
        print(f"Error: Archivo de configuración no encontrado: {config_file}")
        sys.exit(1)

    # Cargar configuración
    config = load_config_from_file(config_file)

    # Ejecutar pipeline
    pipeline = RAGASEvaluationPipeline(config)
    await pipeline.run()


if __name__ == "__main__":
    asyncio.run(main())
