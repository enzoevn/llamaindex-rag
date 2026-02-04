from fastapi import FastAPI

from app.routers import chat, documents

app = FastAPI(
    title="LlamaIndex RAG",
    description="RAG API using LlamaIndex with Ollama and Qdrant",
    version="0.1.0",
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
