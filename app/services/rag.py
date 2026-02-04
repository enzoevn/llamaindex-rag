import asyncio
import json
import re
import time
import uuid
from datetime import datetime

import httpx

from app.config import Settings
from app.schemas.chat import ChatResponse, SourceChunk
from app.schemas.document import DocumentResponse
from app.services.index import IndexService


class RAGService:
    def __init__(self, settings: Settings, index_service: IndexService) -> None:
        self.settings = settings
        self.index = index_service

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

        question_embedding = await self.index.get_dense_embedding(question)
        search_results = self.index.search_dense(question_embedding, limit=top_k)

        return await self._generate_response(question, search_results)

    async def query_bm25(self, question: str, top_k: int = 10) -> ChatResponse:
        self.index.ensure_collection()

        search_results = self.index.search_bm25(question, limit=top_k)

        return await self._generate_response(question, search_results)

    async def query_colbert(self, question: str, top_k: int = 10) -> ChatResponse:
        self.index.ensure_collection()

        search_results = self.index.search_colbert(question, limit=top_k)

        return await self._generate_response(question, search_results)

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

        answer = await self._generate_with_ollama(question, context)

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

        answer = await self._generate_with_ollama(question, context)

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

        reranked = self.index.rerank(question, merged_chunks, top_k=num_chunks)

        start_time = time.time()

        async def evaluate_single_chunk(chunk: dict) -> dict:
            chunk_start = time.time() - start_time
            eval_result = await self._evaluate_chunk(question, chunk["content"])
            chunk_end = time.time() - start_time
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

        total_time = time.time() - start_time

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

        return {
            "best_answer": best_answer,
            "best_score": best_score,
            "total_time": round(total_time, 3),
            "evaluations": evaluations_sorted,
        }

    async def query_parallel_colbert(
        self, question: str, num_chunks: int = 3
    ) -> dict:
        self.index.ensure_collection()

        colbert_results = self.index.search_colbert(question, limit=num_chunks)

        start_time = time.time()

        async def evaluate_single_chunk(chunk: dict) -> dict:
            chunk_start = time.time() - start_time
            eval_result = await self._evaluate_chunk(question, chunk["content"])
            chunk_end = time.time() - start_time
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

        total_time = time.time() - start_time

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

        return {
            "best_answer": best_answer,
            "best_score": best_score,
            "total_time": round(total_time, 3),
            "evaluations": evaluations_sorted,
        }

    async def _generate_response(
        self, question: str, search_results: list[dict]
    ) -> ChatResponse:
        if not search_results:
            return ChatResponse(
                answer="No relevant documents found to answer your question.",
                sources=[],
            )

        context = "\n\n---\n\n".join(
            f"[From: {r['document_title']}]\n{r['content']}" for r in search_results
        )

        answer = await self._generate_with_ollama(question, context)

        sources = [
            SourceChunk(
                content=r["content"],
                document_title=r["document_title"],
                score=r["score"],
            )
            for r in search_results
        ]

        return ChatResponse(answer=answer, sources=sources)

    async def _generate_with_ollama(self, prompt: str, context: str) -> str:
        system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Use only the information from the context to answer. If the context doesn't contain enough information to answer the question, say so.
Be concise and direct in your answers."""

        full_prompt = f"""Context:
{context}

Question: {prompt}

Answer:"""

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.settings.ollama_base_url}/api/generate",
                json={
                    "model": self.settings.ollama_llm_model,
                    "prompt": full_prompt,
                    "system": system_prompt,
                    "stream": False,
                },
                timeout=120.0,
            )
            response.raise_for_status()
            data = response.json()
            return data["response"]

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

        full_prompt = f"""Chunk:
{chunk_content}

Question: {question}

Evaluate and respond with JSON only:"""

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.settings.ollama_base_url}/api/generate",
                json={
                    "model": self.settings.ollama_llm_model,
                    "prompt": full_prompt,
                    "system": system_prompt,
                    "stream": False,
                },
                timeout=60.0,
            )
            response.raise_for_status()
            data = response.json()
            raw_response = data["response"]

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

    def list_documents(self) -> list[dict]:
        self.index.ensure_collection()
        return list(self.index.get_document_ids().values())
