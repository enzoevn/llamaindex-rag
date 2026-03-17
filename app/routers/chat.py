from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_rag_service
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    HybridChatResponse,
    ParallelChatResponse,
    ParallelColbertRequest,
    ParallelColbertResponse,
    ParallelRequest,
    ParallelSynthesisResponse,
    RerankChatResponse,
    RerankRequest,
)
from app.services.rag import RAGService

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/dense", response_model=ChatResponse)
async def chat_dense(
    request: ChatRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ChatResponse:
    try:
        return await rag.query_dense(request.question, top_k=request.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/bm25", response_model=ChatResponse)
async def chat_bm25(
    request: ChatRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ChatResponse:
    try:
        return await rag.query_bm25(request.question, top_k=request.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/colbert", response_model=ChatResponse)
async def chat_colbert(
    request: ChatRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ChatResponse:
    try:
        return await rag.query_colbert(request.question, top_k=request.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/hybrid", response_model=HybridChatResponse)
async def chat_hybrid(
    request: ChatRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> HybridChatResponse:
    try:
        result = await rag.query_hybrid(request.question, top_k=request.top_k)
        return HybridChatResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/rerank", response_model=RerankChatResponse)
async def chat_rerank(
    request: RerankRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> RerankChatResponse:
    try:
        result = await rag.query_rerank(
            request.question, top_k=request.top_k, final_k=request.final_k
        )
        return RerankChatResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/parallel", response_model=ParallelChatResponse)
async def chat_parallel(
    request: ParallelRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ParallelChatResponse:
    try:
        result = await rag.query_parallel(
            request.question,
            top_k=request.top_k,
            final_k=request.final_k,
            num_chunks=request.num_chunks,
        )
        return ParallelChatResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/parallel-colbert", response_model=ParallelColbertResponse)
async def chat_parallel_colbert(
    request: ParallelColbertRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ParallelColbertResponse:
    try:
        result = await rag.query_parallel_colbert(
            request.question,
            num_chunks=request.num_chunks,
        )
        return ParallelColbertResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/parallel-synthesis", response_model=ParallelSynthesisResponse)
async def chat_parallel_synthesis(
    request: ParallelRequest,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ParallelSynthesisResponse:
    try:
        result = await rag.query_parallel_synthesis(
            request.question,
            top_k=request.top_k,
            final_k=request.final_k,
            num_chunks=request.num_chunks,
            min_score=request.min_score,
            prompt_profile=request.prompt_profile,
        )
        return ParallelSynthesisResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
