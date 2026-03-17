from typing import Optional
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
    metrics: Optional[dict[str, float]] = None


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
    min_score: float = Field(default=0.0, ge=0.0, le=10.0, description="Minimum LLM score to consider a candidate")
    prompt_profile: Optional[str] = Field(default=None, description="Prompt profile to load from app/prompts/<profile>/")


class ExtractedSpan(BaseModel):
    source_chunk_id: Optional[str] = None
    text: str
    element_id: Optional[str] = None
    relevance_score: float = 0.0
    relevance_reason: Optional[str] = None
    evidence_type: Optional[str] = None


class ChunkEvaluation(BaseModel):
    content: str
    document_title: str
    rerank_score: float
    llm_score: float
    llm_answer: str
    extracted_spans: Optional[list[ExtractedSpan]] = None
    started_at: float
    finished_at: float
    duration: float


class ParallelChatResponse(BaseModel):
    best_answer: str
    best_score: float
    total_time: float
    evaluations: list[ChunkEvaluation]
    metrics: Optional[dict[str, float]] = None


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
    metrics: Optional[dict[str, float]] = None


class ParallelSynthesisResponse(BaseModel):
    synthesized_answer: str
    num_candidates: int
    num_filtered: int
    total_time: float
    candidates: list[ChunkEvaluation]
    metrics: Optional[dict[str, float]] = None
