import asyncio
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import httpx

from app.config import Settings
from app.schemas.chat import ChatResponse, SourceChunk
from app.schemas.document import DocumentResponse
from app.services.index import IndexService

# Directorio base para prompt profiles
PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


class RAGService:
    # Prompts default (usados cuando no se especifica un profile)
    DEFAULT_SCORING_SYSTEM = """You are an expert evaluator that scores how relevant a text chunk is for answering a question.

Your task is to review the chunk and assign a relevance score from 0 to 10.

Scoring criteria:
- 0-2: Completely irrelevant or no useful information
- 3-4: Tangentially related but doesn't help answer the question
- 5-6: Contains some relevant information but incomplete
- 7-8: Contains good relevant information to answer the question
- 9-10: Perfectly answers the question with complete information

Respond ONLY with the numeric score (0-10), nothing else."""

    DEFAULT_SCORING_USER = """Question: {question}

Chunk to evaluate:
{chunk_content}

Relevance score (0-10):"""

    DEFAULT_SYNTHESIS_SYSTEM = """You are a helpful assistant that synthesizes information from multiple text chunks to answer questions.

Your task is to:
1. Review all the provided chunks (each has been scored for relevance)
2. Extract and combine the relevant information from these chunks
3. Synthesize a clear, coherent, and comprehensive answer to the question
4. Remove redundant information across chunks
5. Organize the information logically
6. Cite chunks when useful using [Chunk N] notation
7. Focus on higher-scored chunks but don't ignore lower-scored ones if they add value

Guidelines:
- Be concise but complete
- If chunks disagree or contradict, mention both perspectives
- Only use information actually present in the chunks
- If chunks don't fully answer the question, say what IS known based on the chunks"""

    DEFAULT_SYNTHESIS_USER = """Question: {question}

Text Chunks with Relevance Scores:
{combined_context}

Please synthesize a comprehensive answer from these chunks:"""

    @staticmethod
    def _load_prompts(profile: str | None) -> dict[str, str]:
        """Carga prompts desde archivos txt o devuelve los defaults."""
        if not profile:
            return {
                "scoring_system": RAGService.DEFAULT_SCORING_SYSTEM,
                "scoring_user": RAGService.DEFAULT_SCORING_USER,
                "synthesis_system": RAGService.DEFAULT_SYNTHESIS_SYSTEM,
                "synthesis_user": RAGService.DEFAULT_SYNTHESIS_USER,
            }

        profile_dir = PROMPTS_DIR / profile
        if not profile_dir.is_dir():
            raise FileNotFoundError(f"Prompt profile '{profile}' not found at {profile_dir}")

        prompts = {}
        for name, default in [
            ("scoring_system", RAGService.DEFAULT_SCORING_SYSTEM),
            ("scoring_user", RAGService.DEFAULT_SCORING_USER),
            ("synthesis_system", RAGService.DEFAULT_SYNTHESIS_SYSTEM),
            ("synthesis_user", RAGService.DEFAULT_SYNTHESIS_USER),
        ]:
            txt_file = profile_dir / f"{name}.txt"
            if txt_file.exists():
                prompts[name] = txt_file.read_text(encoding="utf-8").strip()
            else:
                prompts[name] = default

        return prompts

    def __init__(self, settings: Settings, index_service: IndexService) -> None:
        self.settings = settings
        self.index = index_service
        # Cliente HTTP compartido con límites de conexión altos para paralelismo
        self._http_client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=50,  # Total de conexiones
                max_keepalive_connections=20  # Conexiones keep-alive
            ),
            timeout=120.0
        )
        # Extra params for LLM calls (e.g. {"think": false} for Ollama, {"chat_template_kwargs": ...} for vLLM)
        self._llm_extra_params = settings.llm_extra_params or {"chat_template_kwargs": {"enable_thinking": False}}
        # HTTP headers for LLM calls (e.g. API key for external endpoints)
        self._llm_headers: dict[str, str] = {}
        if settings.llm_api_key:
            self._llm_headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    async def index_document(
        self, title: str, content: str, metadata: dict | None = None
    ) -> DocumentResponse:
        self.index.ensure_collection()

        document_id = str(uuid.uuid4())
        nodes = self.index.parse_document(title, content, metadata or {})

        await self.index.upsert_nodes(nodes, document_id)

        return DocumentResponse(
            id=document_id,
            title=title,
            chunk_count=len(nodes),
            created_at=datetime.utcnow(),
            metadata=metadata or {},
        )

    async def query_dense(self, question: str, top_k: int = 10) -> ChatResponse:
        self.index.ensure_collection()

        # Instrumentación: medir tiempo de embedding
        t0 = time.time()
        question_embedding = await self.index.get_dense_embedding(question)
        t1 = time.time()

        # Instrumentación: medir tiempo de búsqueda
        search_results = self.index.search_dense(question_embedding, limit=top_k)
        t2 = time.time()

        # Instrumentación: medir tiempo de generación
        response, llm_time_ms = await self._generate_response(question, search_results)
        t3 = time.time()

        # Agregar métricas a la respuesta
        response.metrics = {
            "embedding_ms": round((t1-t0)*1000, 2),
            "search_ms": round((t2-t1)*1000, 2),
            "generation_ms": round((t3-t2)*1000, 2),
            "llm_call_ms": round(llm_time_ms, 2),
            "total_ms": round((t3-t0)*1000, 2),
        }

        # Log de tiempos (opcional - comentar si no quieres logs)
        print(f"[TIMING] Embedding: {(t1-t0)*1000:.0f}ms | Search: {(t2-t1)*1000:.0f}ms | Generation: {(t3-t2)*1000:.0f}ms | Total: {(t3-t0)*1000:.0f}ms")

        return response

    async def query_bm25(self, question: str, top_k: int = 10) -> ChatResponse:
        self.index.ensure_collection()

        t0 = time.time()
        search_results = self.index.search_bm25(question, limit=top_k)
        t1 = time.time()

        response, llm_time_ms = await self._generate_response(question, search_results)
        t2 = time.time()

        # Agregar métricas a la respuesta
        response.metrics = {
            "search_ms": round((t1-t0)*1000, 2),
            "generation_ms": round((t2-t1)*1000, 2),
            "llm_call_ms": round(llm_time_ms, 2),
            "total_ms": round((t2-t0)*1000, 2),
        }

        return response

    async def query_colbert(self, question: str, top_k: int = 10) -> ChatResponse:
        self.index.ensure_collection()

        t0 = time.time()
        search_results = self.index.search_colbert(question, limit=top_k)
        t1 = time.time()

        response, llm_time_ms = await self._generate_response(question, search_results)
        t2 = time.time()

        # Agregar métricas a la respuesta
        response.metrics = {
            "search_ms": round((t1-t0)*1000, 2),
            "generation_ms": round((t2-t1)*1000, 2),
            "llm_call_ms": round(llm_time_ms, 2),
            "total_ms": round((t2-t0)*1000, 2),
        }

        return response

    async def query_hybrid(self, question: str, top_k: int = 10) -> dict:
        self.index.ensure_collection()

        question_embedding = await self.index.get_dense_embedding(question)
        results = self.index.search_hybrid(question, question_embedding, limit=top_k)

        seen_ids = set()
        merged_chunks = []

        for r in results["dense"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        for r in results["bm25"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        context = "\n\n---\n\n".join(
            f"[From: {r['document_title']}]\n{r['content']}" for r in merged_chunks
        )

        answer, llm_time_ms = await self._generate_with_ollama(question, context)

        return {
            "answer": answer,
            "dense_results": results["dense"],
            "bm25_results": results["bm25"],
        }

    async def query_rerank(
        self, question: str, top_k: int = 10, final_k: int = 5
    ) -> dict:
        self.index.ensure_collection()

        question_embedding = await self.index.get_dense_embedding(question)
        results = self.index.search_hybrid(question, question_embedding, limit=top_k)

        seen_ids = set()
        merged_chunks = []

        for r in results["dense"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        for r in results["bm25"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        reranked = self.index.rerank(question, merged_chunks, top_k=final_k)

        context = "\n\n---\n\n".join(
            f"[From: {r['document_title']}]\n{r['content']}" for r in reranked
        )

        answer, llm_time_ms = await self._generate_with_ollama(question, context)

        return {
            "answer": answer,
            "reranked_results": reranked,
            "dense_results": results["dense"],
            "bm25_results": results["bm25"],
        }

    async def query_parallel(
        self, question: str, top_k: int = 10, final_k: int = 5, num_chunks: int = 3
    ) -> dict:
        self.index.ensure_collection()

        # Instrumentación: medir tiempo de embedding
        t0 = time.time()
        question_embedding = await self.index.get_dense_embedding(question)
        t1 = time.time()

        # Instrumentación: medir tiempo de búsqueda híbrida
        results = self.index.search_hybrid(question, question_embedding, limit=top_k)
        t2 = time.time()

        seen_ids = set()
        merged_chunks = []

        for r in results["dense"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        for r in results["bm25"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        # Instrumentación: medir tiempo de reranking
        reranked = self.index.rerank(question, merged_chunks, top_k=num_chunks)
        t3 = time.time()

        # Instrumentación: medir tiempo de generación (evaluación paralela)
        gen_start = time.time()

        async def evaluate_single_chunk(chunk: dict) -> dict:
            chunk_start = time.time() - gen_start
            eval_result = await self._evaluate_chunk(question, chunk["content"])
            chunk_end = time.time() - gen_start
            return {
                "content": chunk["content"],
                "document_title": chunk["document_title"],
                "rerank_score": chunk["rerank_score"],
                "llm_score": eval_result["score"],
                "llm_answer": eval_result["answer"],
                "started_at": round(chunk_start, 3),
                "finished_at": round(chunk_end, 3),
                "duration": round(chunk_end - chunk_start, 3),
            }

        tasks = [evaluate_single_chunk(chunk) for chunk in reranked]
        evaluations = await asyncio.gather(*tasks)

        t4 = time.time()

        evaluations_sorted = sorted(
            evaluations, key=lambda x: x["llm_score"], reverse=True
        )

        best = evaluations_sorted[0] if evaluations_sorted else None
        best_answer = (
            best["llm_answer"]
            if best and best["llm_score"] > 0
            else "No relevant information found."
        )
        best_score = best["llm_score"] if best else 0.0

        # Calcular métricas de tiempo
        embedding_ms = (t1 - t0) * 1000
        search_ms = (t2 - t1) * 1000
        rerank_ms = (t3 - t2) * 1000
        generation_ms = (t4 - t3) * 1000
        total_ms = (t4 - t0) * 1000

        return {
            "best_answer": best_answer,
            "best_score": best_score,
            "total_time": round((t4 - gen_start), 3),
            "evaluations": evaluations_sorted,
            "metrics": {
                "embedding_ms": round(embedding_ms, 2),
                "search_ms": round(search_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "generation_ms": round(generation_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }

    async def query_parallel_colbert(
        self, question: str, num_chunks: int = 3
    ) -> dict:
        self.index.ensure_collection()

        # Instrumentación: medir tiempo de búsqueda ColBERT
        t0 = time.time()
        colbert_results = self.index.search_colbert(question, limit=num_chunks)
        t1 = time.time()

        # Instrumentación: medir tiempo de generación (evaluación paralela)
        gen_start = time.time()

        async def evaluate_single_chunk(chunk: dict) -> dict:
            chunk_start = time.time() - gen_start
            eval_result = await self._evaluate_chunk(question, chunk["content"])
            chunk_end = time.time() - gen_start
            return {
                "content": chunk["content"],
                "document_title": chunk["document_title"],
                "colbert_score": chunk["score"],
                "llm_score": eval_result["score"],
                "llm_answer": eval_result["answer"],
                "started_at": round(chunk_start, 3),
                "finished_at": round(chunk_end, 3),
                "duration": round(chunk_end - chunk_start, 3),
            }

        tasks = [evaluate_single_chunk(chunk) for chunk in colbert_results]
        evaluations = await asyncio.gather(*tasks)

        t2 = time.time()

        evaluations_sorted = sorted(
            evaluations, key=lambda x: x["llm_score"], reverse=True
        )

        best = evaluations_sorted[0] if evaluations_sorted else None
        best_answer = (
            best["llm_answer"]
            if best and best["llm_score"] > 0
            else "No relevant information found."
        )
        best_score = best["llm_score"] if best else 0.0

        # Calcular métricas de tiempo
        search_ms = (t1 - t0) * 1000
        generation_ms = (t2 - t1) * 1000
        total_ms = (t2 - t0) * 1000

        return {
            "best_answer": best_answer,
            "best_score": best_score,
            "total_time": round((t2 - gen_start), 3),
            "evaluations": evaluations_sorted,
            "metrics": {
                "search_ms": round(search_ms, 2),
                "generation_ms": round(generation_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }

    async def query_parallel_synthesis(
        self, question: str, top_k: int = 10, final_k: int = 5, num_chunks: int = 3, min_score: float = 0.0,
        prompt_profile: str | None = None,
    ) -> dict:
        """
        Similar a parallel pero sintetiza todos los candidatos válidos en lugar de elegir solo el mejor

        Args:
            question: Pregunta del usuario
            top_k: Número de resultados de búsqueda híbrida
            final_k: No usado (mantenido por compatibilidad)
            num_chunks: Número de chunks a reranquear y evaluar
            min_score: Score mínimo para considerar un candidato (default: 4.0)

        Returns:
            Dict con respuesta sintetizada y candidatos evaluados
        """
        self.index.ensure_collection()

        # Cargar prompts (default o desde archivos)
        prompts = self._load_prompts(prompt_profile)

        # Instrumentación: medir tiempo de embedding
        t0 = time.time()
        question_embedding = await self.index.get_dense_embedding(question)
        t1 = time.time()

        # Instrumentación: medir tiempo de búsqueda híbrida
        results = self.index.search_hybrid(question, question_embedding, limit=top_k)
        t2 = time.time()

        seen_ids = set()
        merged_chunks = []

        for r in results["dense"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        for r in results["bm25"]:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                merged_chunks.append(r)

        # Instrumentación: medir tiempo de reranking
        reranked = self.index.rerank(question, merged_chunks, top_k=num_chunks)
        t3 = time.time()

        # Instrumentación: medir tiempo de evaluación paralela (solo scoring)
        gen_start = time.time()

        async def evaluate_single_chunk_score(chunk: dict, idx: int) -> dict:
            chunk_start = time.time() - gen_start
            eval_result = await self._evaluate_chunk_score_only(
                question, chunk["content"], prompts=prompts, chunk_id=f"ch{idx+1}",
            )
            chunk_end = time.time() - gen_start
            return {
                "content": chunk["content"],
                "document_title": chunk["document_title"],
                "rerank_score": chunk["rerank_score"],
                "llm_score": eval_result["score"],
                "extracted_spans": eval_result.get("extracted_spans", []),
                "llm_answer": "",  # No generamos respuesta en esta etapa
                "started_at": round(chunk_start, 3),
                "finished_at": round(chunk_end, 3),
                "duration": round(chunk_end - chunk_start, 3),
            }

        tasks = [evaluate_single_chunk_score(chunk, i) for i, chunk in enumerate(reranked)]
        evaluations = await asyncio.gather(*tasks)

        t4 = time.time()

        # Filtrar candidatos con score >= min_score
        valid_candidates = [
            e for e in evaluations
            if e["llm_score"] >= min_score
        ]

        num_filtered = len(evaluations) - len(valid_candidates)

        # Sintetizar respuesta combinando candidatos válidos
        synth_start = time.time()
        if valid_candidates:
            sorted_candidates = sorted(valid_candidates, key=lambda x: x["llm_score"], reverse=True)
            has_spans = any(c.get("extracted_spans") for c in sorted_candidates)

            if has_spans:
                # v2 mode: construir citation reference map + evidence desde extracted spans
                citation_map_lines = []
                evidence_lines = []
                citation_idx = 1

                for candidate in sorted_candidates:
                    for span in candidate.get("extracted_spans", []):
                        text_preview = span.get("text", "")[:100]
                        evidence_type = span.get("evidence_type", "unknown")
                        source = candidate["document_title"]
                        score = span.get("relevance_score", 0)

                        citation_map_lines.append(
                            f'[[{citation_idx}]] = "{text_preview}..." [{evidence_type}] from "{source}"'
                        )
                        evidence_lines.append(
                            f'{citation_idx}. Research Task: Evidence {citation_idx}: {evidence_type}\n'
                            f'   Results (type: {evidence_type}, relevance: {score}): "{span.get("text", "")}"'
                        )
                        citation_idx += 1

                combined_context = (
                    "## CITATION REFERENCE MAP\n"
                    + "\n".join(citation_map_lines)
                    + "\n\n## COMPLETED RESEARCH RESULTS\n"
                    + "\n\n".join(evidence_lines)
                )
            else:
                # Default mode: chunks completos con scores
                combined_context = "\n\n---\n\n".join([
                    f"[Chunk {i+1} - Relevance Score: {c['llm_score']:.1f}/10 - Source: {c['document_title']}]\n{c['content']}"
                    for i, c in enumerate(sorted_candidates)
                ])

            synthesized_answer, synth_llm_time = await self._synthesize_answer_from_chunks(question, combined_context, prompts=prompts)
        else:
            synthesized_answer = "No relevant information found to answer the question."
            synth_llm_time = 0.0

        t5 = time.time()

        # Calcular métricas de tiempo
        embedding_ms = (t1 - t0) * 1000
        search_ms = (t2 - t1) * 1000
        rerank_ms = (t3 - t2) * 1000
        evaluation_ms = (t4 - t3) * 1000
        synthesis_ms = (t5 - t4) * 1000
        total_ms = (t5 - t0) * 1000

        return {
            "synthesized_answer": synthesized_answer,
            "num_candidates": len(valid_candidates),
            "num_filtered": num_filtered,
            "total_time": round((t5 - gen_start), 3),
            "candidates": sorted(valid_candidates, key=lambda x: x["llm_score"], reverse=True),
            "metrics": {
                "embedding_ms": round(embedding_ms, 2),
                "search_ms": round(search_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "evaluation_ms": round(evaluation_ms, 2),
                "synthesis_ms": round(synthesis_ms, 2),
                "synthesis_llm_ms": round(synth_llm_time, 2),
                "total_ms": round(total_ms, 2),
            },
        }

    async def _synthesize_answer_from_chunks(
        self, question: str, combined_context: str, prompts: dict[str, str] | None = None,
    ) -> tuple[str, float]:
        """Sintetiza una respuesta final a partir de múltiples chunks relevantes puntuados"""
        if prompts:
            system_prompt = prompts["synthesis_system"]
            user_message = prompts["synthesis_user"].format(question=question, combined_context=combined_context)
        else:
            system_prompt = self.DEFAULT_SYNTHESIS_SYSTEM
            user_message = self.DEFAULT_SYNTHESIS_USER.format(question=question, combined_context=combined_context)

        # Instrumentación: medir tiempo de llamada HTTP al LLM
        llm_start = time.time()

        # Usar vLLM con API compatible OpenAI
        response = await self._http_client.post(
            f"{self.settings.vllm_main_url}/chat/completions",
            headers=self._llm_headers,
            json={
                "model": self.settings.vllm_main_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "stream": False,
                "max_tokens": 1024,
                **self._llm_extra_params,
            },
        )
        response.raise_for_status()
        data = response.json()

        llm_end = time.time()
        llm_time_ms = (llm_end - llm_start) * 1000

        content = data["choices"][0]["message"]["content"]
        if not content:
            content = data["choices"][0]["message"].get("reasoning", "") or ""
        return content.strip(), llm_time_ms

    async def _generate_response(
        self, question: str, search_results: list[dict]
    ) -> tuple[ChatResponse, float]:
        if not search_results:
            return ChatResponse(
                answer="No relevant documents found to answer your question.",
                sources=[],
            ), 0.0

        context = "\n\n---\n\n".join(
            f"[From: {r['document_title']}]\n{r['content']}" for r in search_results
        )

        answer, llm_time_ms = await self._generate_with_ollama(question, context)

        sources = [
            SourceChunk(
                content=r["content"],
                document_title=r["document_title"],
                score=r["score"],
            )
            for r in search_results
        ]

        return ChatResponse(answer=answer, sources=sources), llm_time_ms

    async def _generate_with_ollama(self, prompt: str, context: str) -> tuple[str, float]:
        system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Use only the information from the context to answer. If the context doesn't contain enough information to answer the question, say so.
Be concise and direct in your answers."""

        user_message = f"""Context:
{context}

Question: {prompt}

Answer:"""

        # Instrumentación: medir tiempo de llamada HTTP al LLM
        llm_start = time.time()

        # Usar vLLM con API compatible OpenAI
        response = await self._http_client.post(
            f"{self.settings.vllm_main_url}/chat/completions",
            headers=self._llm_headers,
            json={
                "model": self.settings.vllm_main_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "stream": False,
                "max_tokens": 1024,
                **self._llm_extra_params,
            },
        )
        response.raise_for_status()
        data = response.json()

        llm_end = time.time()
        llm_time_ms = (llm_end - llm_start) * 1000
        print(f"[LLM TIMING] HTTP call to vLLM: {llm_time_ms:.0f}ms")

        content = data["choices"][0]["message"]["content"]
        if not content:
            content = data["choices"][0]["message"].get("reasoning", "") or "No response generated."
        return content, llm_time_ms

    async def _evaluate_chunk(self, question: str, chunk_content: str) -> dict:
        system_prompt = """You evaluate if a text chunk can answer a question.
You must respond in this EXACT JSON format, nothing else:
{"score": <number 0-10>, "answer": "<your answer or empty string>"}

Rules:
- score 0: The chunk has NO relevant information to answer the question
- score 1-3: The chunk has some related info but doesn't answer the question
- score 4-6: The chunk partially answers the question
- score 7-9: The chunk answers the question well
- score 10: The chunk perfectly and completely answers the question
- If score is 0, answer must be empty string ""
- Be strict: only give high scores if the chunk truly answers the question"""

        user_message = f"""Chunk:
{chunk_content}

Question: {question}

Evaluate and respond with JSON only:"""

        # Usar vLLM con API compatible OpenAI
        response = await self._http_client.post(
            f"{self.settings.vllm_main_url}/chat/completions",
            headers=self._llm_headers,
            json={
                "model": self.settings.vllm_main_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "stream": False,
                "max_tokens": 1024,
                **self._llm_extra_params,
            },
        )
        response.raise_for_status()
        data = response.json()
        raw_response = data["choices"][0]["message"]["content"]
        # Fallback: si content es null (thinking model agotó tokens), intentar extraer del reasoning
        if not raw_response:
            reasoning = data["choices"][0]["message"].get("reasoning", "") or ""
            raw_response = reasoning
        if not raw_response:
            return {"score": 0.0, "answer": ""}

        try:
            json_match = re.search(r"\{[^}]+\}", raw_response)
            if json_match:
                result = json.loads(json_match.group())
                return {
                    "score": float(result.get("score", 0)),
                    "answer": str(result.get("answer", "")),
                }
        except (json.JSONDecodeError, ValueError):
            pass

        return {"score": 0.0, "answer": ""}

    async def _evaluate_chunk_score_only(
        self, question: str, chunk_content: str, prompts: dict[str, str] | None = None,
        chunk_id: str = "ch1",
    ) -> dict:
        """Evalúa relevancia de un chunk. Retorna dict con score y extracted_spans opcionales.

        Returns:
            {"score": float, "extracted_spans": list} - spans vacío para default, poblado para v2
        """
        if prompts:
            system_prompt = prompts["scoring_system"]
            # El template v2 usa {chunk_id}, el default no
            try:
                user_message = prompts["scoring_user"].format(
                    question=question, chunk_content=chunk_content, chunk_id=chunk_id,
                )
            except KeyError:
                # Fallback si el template no tiene {chunk_id}
                user_message = prompts["scoring_user"].format(
                    question=question, chunk_content=chunk_content,
                )
        else:
            system_prompt = self.DEFAULT_SCORING_SYSTEM
            user_message = self.DEFAULT_SCORING_USER.format(
                question=question, chunk_content=chunk_content,
            )

        # Detectar si el prompt espera JSON con extracted_spans (v2 Evidence Extractor)
        json_mode = "extracted_spans" in system_prompt

        max_tokens = 4096 if json_mode else 128
        llm_params = {
            "model": self.settings.vllm_main_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            "stream": False,
            "max_tokens": max_tokens,
            **self._llm_extra_params,
        }

        try:
            response = await self._http_client.post(
                f"{self.settings.vllm_main_url}/chat/completions",
                headers=self._llm_headers,
                json=llm_params,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            # Fallback: si content es null (thinking model agotó tokens), intentar extraer del reasoning
            if not content:
                reasoning = data["choices"][0]["message"].get("reasoning", "") or ""
                content = reasoning
            if not content:
                return {"score": 0.0, "extracted_spans": []}
            raw_response = content.strip()

            if json_mode:
                # Parsear JSON con extracted_spans del Evidence Extractor
                json_match = re.search(r"\{[\s\S]*\}", raw_response)
                if json_match:
                    result = json.loads(json_match.group())
                    spans = result.get("extracted_spans", [])
                    if spans:
                        max_score = max(
                            float(s.get("relevance_score", 0)) for s in spans
                        )
                        return {
                            "score": min(max(max_score, 0.0), 10.0),
                            "extracted_spans": spans,
                        }
                return {"score": 0.0, "extracted_spans": []}
            else:
                # Extraer el número (puede venir como "8", "8.5", "Score: 8", etc.)
                score_match = re.search(r"(\d+\.?\d*)", raw_response)
                if score_match:
                    score = float(score_match.group(1))
                    return {"score": min(max(score, 0.0), 10.0), "extracted_spans": []}
        except Exception:
            pass

        return {"score": 0.0, "extracted_spans": []}

    def list_documents(self) -> list[dict]:
        self.index.ensure_collection()
        return list(self.index.get_document_ids().values())
