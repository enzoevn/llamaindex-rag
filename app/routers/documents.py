from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_rag_service
from app.schemas.document import DocumentCreate, DocumentListResponse, DocumentResponse
from app.services.rag import RAGService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentResponse)
async def create_document(
    document: DocumentCreate,
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> DocumentResponse:
    try:
        return await rag.index_document(
            title=document.title,
            content=document.content,
            metadata=document.metadata,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> DocumentListResponse:
    try:
        docs = rag.list_documents()
        return DocumentListResponse(
            documents=[
                DocumentResponse(
                    id=d["id"],
                    title=d["title"],
                    chunk_count=0,
                    created_at=None,
                    metadata={},
                )
                for d in docs
            ],
            total=len(docs),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
