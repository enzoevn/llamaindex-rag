from typing import Any, List

import httpx
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.embeddings import BaseEmbedding


class VLLMEmbedding(BaseEmbedding):
    """Custom embedding class for vLLM compatible with OpenAI API"""

    api_base: str = Field(description="Base URL for vLLM API")
    model_name: str = Field(description="Model name")

    _client: Any = PrivateAttr()
    _async_client: Any = PrivateAttr()

    def __init__(self, api_base: str, model: str, **kwargs):
        super().__init__(
            api_base=api_base,
            model_name=model,
            **kwargs
        )
        # Cliente HTTP síncrono
        self._client = httpx.Client(
            timeout=120.0,
            limits=httpx.Limits(
                max_connections=50,
                max_keepalive_connections=25
            ),
            transport=httpx.HTTPTransport(retries=3)
        )
        # Cliente HTTP asíncrono reutilizable
        self._async_client = httpx.AsyncClient(
            timeout=120.0,
            limits=httpx.Limits(
                max_connections=50,
                max_keepalive_connections=25
            ),
            transport=httpx.AsyncHTTPTransport(retries=3)
        )

    def _get_query_embedding(self, query: str) -> List[float]:
        """Get embedding for a single query"""
        response = self._client.post(
            f"{self.api_base}/embeddings",
            json={"model": self.model_name, "input": query},
        )
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]

    def _get_text_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text"""
        return self._get_query_embedding(text)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """Async get embedding for a single query"""
        response = await self._async_client.post(
            f"{self.api_base}/embeddings",
            json={"model": self.model_name, "input": query},
        )
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]

    async def _aget_text_embedding(self, text: str) -> List[float]:
        """Async get embedding for a single text"""
        return await self._aget_query_embedding(text)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for a list of texts"""
        response = self._client.post(
            f"{self.api_base}/embeddings",
            json={"model": self.model_name, "input": texts},
        )
        response.raise_for_status()
        return [item["embedding"] for item in response.json()["data"]]

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Async get embeddings for a list of texts"""
        response = await self._async_client.post(
            f"{self.api_base}/embeddings",
            json={"model": self.model_name, "input": texts},
        )
        response.raise_for_status()
        return [item["embedding"] for item in response.json()["data"]]
