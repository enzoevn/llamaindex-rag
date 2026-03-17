import asyncio
from concurrent.futures import ThreadPoolExecutor

import httpx
from fastembed import LateInteractionTextEmbedding, SparseTextEmbedding
from llama_index.core import Settings as LlamaSettings
from app.embeddings import VLLMEmbedding
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document as LlamaDocument
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    MultiVectorComparator,
    MultiVectorConfig,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.config import Settings

DENSE_DIM = 4096
COLBERT_DIM = 96


class IndexService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._init_llama_index()
        self._init_qdrant()
        self._init_fastembed()

    def _init_llama_index(self) -> None:
        # Embedding model usando vLLM con clase personalizada
        self.embed_model = VLLMEmbedding(
            api_base=self.settings.embed_url,
            model=self.settings.embed_model,
        )

        # LLM model usando vLLM con API compatible OpenAI
        self.llm = OpenAI(
            model=self.settings.vllm_main_model,
            api_base=self.settings.vllm_main_url,
            api_key="dummy",  # vLLM no requiere API key real
        )

        LlamaSettings.embed_model = self.embed_model
        LlamaSettings.llm = self.llm

        self.node_parser = SentenceSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    def _init_qdrant(self) -> None:
        self.qdrant_client = QdrantClient(
            host=self.settings.qdrant_host,
            port=self.settings.qdrant_port,
            api_key=self.settings.qdrant_api_key,
            https=self.settings.qdrant_port == 443,
        )
        self.collection_name = self.settings.qdrant_collection

    def _init_fastembed(self) -> None:
        import os
        cache_dir = os.getenv("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")

        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            cache_dir=cache_dir,
            providers=["CPUExecutionProvider"]  # BM25 sparse es ligero, no necesita GPU
        )
        self.colbert_model = LateInteractionTextEmbedding(
            model_name="answerdotai/answerai-colbert-small-v1",
            cuda=False,  # Sin GPU en este container; usar docker-compose.colbert.yml para GPU
            cache_dir=cache_dir,
            providers=["CPUExecutionProvider"]
        )
        # Cliente HTTP para reranker vLLM
        self._reranker_client = httpx.Client(timeout=120.0)

        # ThreadPoolExecutor para operaciones CPU/GPU bound (BM25, ColBERT)
        # Pool grande para manejar muchos documentos concurrentemente
        # FastAPI con asyncio + este pool = alta concurrencia sin múltiples workers
        self._executor = ThreadPoolExecutor(max_workers=32)

    def ensure_collection(self) -> None:
        collections = self.qdrant_client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.collection_name not in collection_names:
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": VectorParams(
                        size=DENSE_DIM,
                        distance=Distance.COSINE,
                    ),
                    "colbert": VectorParams(
                        size=COLBERT_DIM,
                        distance=Distance.COSINE,
                        multivector_config=MultiVectorConfig(
                            comparator=MultiVectorComparator.MAX_SIM,
                        ),
                    ),
                },
                sparse_vectors_config={
                    "bm25": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False),
                    ),
                },
            )

    def get_vector_store(self) -> QdrantVectorStore:
        return QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=self.collection_name,
            enable_hybrid=False,
        )

    def get_index(self) -> VectorStoreIndex:
        vector_store = self.get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
            embed_model=self.embed_model,
        )

    def parse_document(self, title: str, content: str, metadata: dict) -> list[TextNode]:
        doc = LlamaDocument(
            text=content,
            metadata={"title": title, **metadata},
        )
        return self.node_parser.get_nodes_from_documents([doc])

    async def get_dense_embedding(self, text: str) -> list[float]:
        return await self.embed_model.aget_text_embedding(text)

    async def get_dense_embeddings(self, texts: list[str]) -> list[list[float]]:
        # Procesar en lotes para evitar ReadError con requests grandes
        # Si vLLM es rápido, podemos usar lotes más grandes
        batch_size = 50
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = await self.embed_model._aget_text_embeddings(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def get_sparse_embedding(self, text: str) -> SparseVector:
        embeddings = list(self.sparse_model.embed([text]))
        sparse = embeddings[0]
        return SparseVector(
            indices=sparse.indices.tolist(),
            values=sparse.values.tolist(),
        )

    def get_sparse_embeddings(self, texts: list[str]) -> list[SparseVector]:
        embeddings = list(self.sparse_model.embed(texts))
        return [
            SparseVector(
                indices=e.indices.tolist(),
                values=e.values.tolist(),
            )
            for e in embeddings
        ]

    def get_colbert_embeddings(self, texts: list[str]) -> list[list[list[float]]]:
        embeddings = list(self.colbert_model.embed(texts))
        return [e.tolist() for e in embeddings]

    def get_colbert_query_embedding(self, text: str) -> list[list[float]]:
        embeddings = list(self.colbert_model.query_embed(text))
        return embeddings[0].tolist()

    async def upsert_nodes(
        self,
        nodes: list[TextNode],
        document_id: str,
    ) -> None:
        texts = [node.text for node in nodes]

        # Ejecutar las 3 operaciones de embeddings EN PARALELO
        # BM25 y ColBERT son SYNC, pero usando run_in_executor no bloquean el event loop
        dense_task = self.get_dense_embeddings(texts)
        sparse_task = asyncio.get_event_loop().run_in_executor(
            self._executor, self.get_sparse_embeddings, texts
        )
        colbert_task = asyncio.get_event_loop().run_in_executor(
            self._executor, self.get_colbert_embeddings, texts
        )

        # Esperar a que las 3 terminen en paralelo
        dense_embeddings, sparse_embeddings, colbert_embeddings = await asyncio.gather(
            dense_task, sparse_task, colbert_task
        )

        points = [
            PointStruct(
                id=node.node_id,
                vector={
                    "dense": dense_emb,
                    "bm25": sparse_emb,
                    "colbert": colbert_emb,
                },
                payload={
                    "document_id": document_id,
                    "content": node.text,
                    "chunk_index": i,
                    "_node_content": node.to_json(),
                    **node.metadata,
                },
            )
            for i, (node, dense_emb, sparse_emb, colbert_emb) in enumerate(
                zip(nodes, dense_embeddings, sparse_embeddings, colbert_embeddings)
            )
        ]

        self.qdrant_client.upsert(collection_name=self.collection_name, points=points)

    def search_dense(self, embedding: list[float], limit: int = 10) -> list[dict]:
        results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=embedding,
            using="dense",
            limit=limit,
        )

        return [
            {
                "id": point.id,
                "score": point.score,
                "content": point.payload.get("content", ""),
                "document_id": point.payload.get("document_id", ""),
                "document_title": point.payload.get("title", "Unknown"),
                "chunk_index": point.payload.get("chunk_index", 0),
                "method": "dense",
            }
            for point in results.points
        ]

    def search_bm25(self, text: str, limit: int = 10) -> list[dict]:
        sparse_vector = self.get_sparse_embedding(text)

        results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=sparse_vector,
            using="bm25",
            limit=limit,
        )

        return [
            {
                "id": point.id,
                "score": point.score,
                "content": point.payload.get("content", ""),
                "document_id": point.payload.get("document_id", ""),
                "document_title": point.payload.get("title", "Unknown"),
                "chunk_index": point.payload.get("chunk_index", 0),
                "method": "bm25",
            }
            for point in results.points
        ]

    def search_colbert(self, text: str, limit: int = 10) -> list[dict]:
        query_embedding = self.get_colbert_query_embedding(text)

        results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            using="colbert",
            limit=limit,
        )

        return [
            {
                "id": point.id,
                "score": point.score,
                "content": point.payload.get("content", ""),
                "document_id": point.payload.get("document_id", ""),
                "document_title": point.payload.get("title", "Unknown"),
                "chunk_index": point.payload.get("chunk_index", 0),
                "method": "colbert",
            }
            for point in results.points
        ]

    def search_hybrid(
        self, text: str, dense_embedding: list[float], limit: int = 10
    ) -> dict:
        dense_results = self.search_dense(dense_embedding, limit=limit)
        bm25_results = self.search_bm25(text, limit=limit)

        return {
            "dense": dense_results,
            "bm25": bm25_results,
        }

    def _format_for_qwen_reranker(
        self,
        query: str,
        documents: list[str],
        instruction: str = "Given a query, retrieve relevant passages that answer the query"
    ) -> tuple[str, list[str]]:
        """
        Formatea query y documentos para Qwen3-Reranker

        Args:
            query: La consulta del usuario
            documents: Lista de contenidos de documentos
            instruction: Instrucción para el reranker

        Returns:
            (formatted_query, formatted_documents)
        """
        prefix = (
            '<|im_start|>system\n'
            'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".<|im_end|>\n'
            '<|im_start|>user\n'
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        formatted_query = f"{prefix}<Instruct>: {instruction}\n<Query>: {query}\n"
        formatted_docs = [f"<Document>: {doc}{suffix}" for doc in documents]

        return formatted_query, formatted_docs

    def rerank(
        self, query: str, results: list[dict], top_k: int | None = None
    ) -> list[dict]:
        if not results:
            return []

        # Extraer contenidos y formatear para Qwen3-Reranker
        documents = [r['content'] for r in results]
        formatted_query, formatted_documents = self._format_for_qwen_reranker(query, documents)

        # Llamar al endpoint de reranking de vLLM
        response = self._reranker_client.post(
            f"{self.settings.reranker_url}/rerank",
            json={
                "model": self.settings.reranker_model,
                "query": formatted_query,
                "documents": formatted_documents,
                "top_n": top_k if top_k else len(results),
                "return_documents": True,
            },
        )
        response.raise_for_status()
        rerank_response = response.json()

        # Mapear scores de vuelta a los resultados
        for rerank_result in rerank_response.get("results", []):
            idx = rerank_result["index"]
            if idx < len(results):
                results[idx]["rerank_score"] = float(rerank_result["relevance_score"])
                results[idx]["original_score"] = results[idx]["score"]

        # Ordenar por rerank_score
        reranked = sorted(
            [r for r in results if "rerank_score" in r],
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        if top_k:
            reranked = reranked[:top_k]

        return reranked

    def get_document_ids(self) -> dict[str, dict]:
        points, _ = self.qdrant_client.scroll(
            collection_name=self.collection_name,
            limit=10000,
            with_payload=["document_id", "title"],
        )

        documents: dict[str, dict] = {}
        for point in points:
            doc_id = point.payload.get("document_id")
            if doc_id and doc_id not in documents:
                documents[doc_id] = {
                    "id": doc_id,
                    "title": point.payload.get("title", "Unknown"),
                }

        return documents
