from fastembed import LateInteractionTextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from llama_index.core import Settings as LlamaSettings
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document as LlamaDocument
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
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
        self.embed_model = OllamaEmbedding(
            model_name=self.settings.ollama_embed_model,
            base_url=self.settings.ollama_base_url,
        )

        self.llm = Ollama(
            model=self.settings.ollama_llm_model,
            base_url=self.settings.ollama_base_url,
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
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        self.colbert_model = LateInteractionTextEmbedding(
            model_name="answerdotai/answerai-colbert-small-v1"
        )
        self.reranker = TextCrossEncoder(
            model_name="jinaai/jina-reranker-v2-base-multilingual"
        )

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
        return await self.embed_model.aget_text_embedding_batch(texts)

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

        dense_embeddings = await self.get_dense_embeddings(texts)
        sparse_embeddings = self.get_sparse_embeddings(texts)
        colbert_embeddings = self.get_colbert_embeddings(texts)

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

    def rerank(
        self, query: str, results: list[dict], top_k: int | None = None
    ) -> list[dict]:
        if not results:
            return []

        documents = [r["content"] for r in results]
        scores = list(self.reranker.rerank(query, documents))

        for i, result in enumerate(results):
            result["rerank_score"] = float(scores[i])
            result["original_score"] = result["score"]

        reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)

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
