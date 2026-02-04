from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)


class RerankRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    final_k: int = Field(default=5, ge=1, le=20)


class SourceChunk(BaseModel):
    content: str
    document_title: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class HybridSourceChunk(BaseModel):
    content: str
    document_title: str
    score: float
    method: str


class HybridChatResponse(BaseModel):
    answer: str
    dense_results: list[HybridSourceChunk]
    bm25_results: list[HybridSourceChunk]


class RerankedSourceChunk(BaseModel):
    content: str
    document_title: str
    original_score: float
    rerank_score: float
    method: str


class RerankChatResponse(BaseModel):
    answer: str
    reranked_results: list[RerankedSourceChunk]
    dense_results: list[HybridSourceChunk]
    bm25_results: list[HybridSourceChunk]


class ParallelRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    final_k: int = Field(default=5, ge=1, le=20)
    num_chunks: int = Field(default=3, ge=1, le=10)


class ChunkEvaluation(BaseModel):
    content: str
    document_title: str
    rerank_score: float
    llm_score: float
    llm_answer: str
    started_at: float
    finished_at: float
    duration: float


class ParallelChatResponse(BaseModel):
    best_answer: str
    best_score: float
    total_time: float
    evaluations: list[ChunkEvaluation]


class ColbertChunkEvaluation(BaseModel):
    content: str
    document_title: str
    colbert_score: float
    llm_score: float
    llm_answer: str
    started_at: float
    finished_at: float
    duration: float


class ParallelColbertRequest(BaseModel):
    question: str = Field(..., min_length=1)
    num_chunks: int = Field(default=3, ge=1, le=10)


class ParallelColbertResponse(BaseModel):
    best_answer: str
    best_score: float
    total_time: float
    evaluations: list[ColbertChunkEvaluation]
