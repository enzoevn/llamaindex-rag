from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.config import Settings, get_settings
from app.services.index import IndexService
from app.services.rag import RAGService


@lru_cache
def get_index_service(settings: Settings = Depends(get_settings)) -> IndexService:
    return IndexService(settings)


def get_rag_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> RAGService:
    index_service = IndexService(settings)
    return RAGService(settings, index_service)
