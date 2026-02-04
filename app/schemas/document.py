from datetime import datetime

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    metadata: dict = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    id: str
    title: str
    chunk_count: int
    created_at: datetime | None = None
    metadata: dict


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int
