from contextlib import asynccontextmanager
import logging
import os
from typing import Optional

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from autohire_chroma import (
    COLLECTION_RAG_BGE,
    COLLECTION_MINILM_LEGACY,
    get_active_vector_backend,
    get_chroma_health,
    retrieve_rag_context,
)
from autohire_embeddings import (
    BGE_DIMENSION,
    BGE_MODEL_NAME,
    MINILM_DIMENSION,
    MINILM_MODEL_NAME,
    SharedMiniLMEmbeddings,
    get_bge_model,
    get_embedding_readiness,
    get_minilm_model,
)

logger = logging.getLogger("autohire.main")

# 1. Knowledge Base (preserved for rollback / standalone FAISS fallback)
raw_documents = [
    "User Alice joined in 2023. Her email is alice@example.com and she is an Admin.",
    "User Bob joined in 2024. His email is bob@example.com and he is a Standard User.",
    "The system logout policy requires clearing local storage and invalidating session tokens.",
    "Profile pictures must be uploaded in PNG or JPEG format under 2MB.",
]

_legacy_faiss_db = None


def get_legacy_faiss_db():
    """Lazy legacy MiniLM FAISS index preserved strictly for fallback/rollback."""
    global _legacy_faiss_db
    if _legacy_faiss_db is None:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_community.vectorstores import FAISS

        splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
        docs = splitter.create_documents(raw_documents)
        _legacy_faiss_db = FAISS.from_documents(docs, SharedMiniLMEmbeddings())
    return _legacy_faiss_db


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize shared embedding model once per process without re-running migration on restart."""
    preload = os.getenv("AUTOHIRE_PRELOAD_MODEL", "false").lower() in {"1", "true", "yes"}
    if preload:
        backend = get_active_vector_backend()
        try:
            if backend == "bge":
                await anyio.to_thread.run_sync(get_bge_model)
            else:
                await anyio.to_thread.run_sync(get_minilm_model)
        except Exception as exc:
            logger.error("Startup embedding warmup failed (server stays up degraded): %s", exc)
    yield


app = FastAPI(title="AutoHire AI RAG Chat Backend", lifespan=lifespan)

# Enable CORS so HTML can query the Python backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def home():
    return {
        "status": "success",
        "message": "Backend is running successfully!",
        "platform": os.getenv("AUTOHIRE_PLATFORM", "Render"),
    }


@app.get("/health")
async def health():
    backend = get_active_vector_backend()
    readiness = get_embedding_readiness()
    chroma = get_chroma_health()
    model_ready = readiness["primary_loaded"] if backend == "bge" else readiness["legacy_loaded"]
    return {
        "status": "healthy",
        "active_vector_backend": backend,
        "embedding_model": BGE_MODEL_NAME if backend == "bge" else MINILM_MODEL_NAME,
        "embedding_dimension": BGE_DIMENSION if backend == "bge" else MINILM_DIMENSION,
        "model_ready": model_ready,
        "readiness": readiness,
        "chroma": chroma,
    }


class ChatRequest(BaseModel):
    query: str
    user_email: str
    top_k: Optional[int] = 3
    min_similarity: Optional[float] = None
    category: Optional[str] = None


@app.post("/api/chat")
async def rag_chat(request: ChatRequest):
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    backend = get_active_vector_backend()
    top_k = max(1, min(20, int(request.top_k or 3)))

    try:
        rag_result = await anyio.to_thread.run_sync(
            lambda: retrieve_rag_context(
                query=query,
                collection_key="rag",
                top_k=top_k,
                min_similarity=request.min_similarity,
                category=request.category,
            )
        )
    except Exception as exc:
        logger.warning("Chroma retrieval failed (%s); falling back to legacy FAISS index.", exc)
        results = await anyio.to_thread.run_sync(get_legacy_faiss_db().similarity_search, query, min(top_k, 4))
        chunks = [doc.page_content for doc in results]
        return {
            "user": request.user_email,
            "query": query,
            "retrieved_context": chunks,
            "answer": "Based on knowledge base:\n" + "\n".join(chunks),
            "backend": "minilm_faiss_fallback",
            "embedding_model": MINILM_MODEL_NAME,
            "embedding_dimension": MINILM_DIMENSION,
        }

    retrieved_chunks = rag_result["retrieved_context"]
    if not retrieved_chunks and rag_result.get("backend") == "minilm":
        # Standalone fallback only if legacy Chroma collection has not been populated yet
        health = get_chroma_health()
        if (health.get("collections") or {}).get(COLLECTION_MINILM_LEGACY, 0) == 0:
            results = await anyio.to_thread.run_sync(get_legacy_faiss_db().similarity_search, query, min(top_k, 4))
            retrieved_chunks = [doc.page_content for doc in results]

    if not retrieved_chunks:
        return {
            "user": request.user_email,
            "query": query,
            "retrieved_context": [],
            "answer": "No closely matching knowledge base passages met the relevance threshold for this query.",
            "backend": rag_result["backend"],
            "collection": rag_result["collection"],
            "embedding_model": rag_result["embedding_model"],
            "embedding_dimension": rag_result["embedding_dimension"],
            "similarity_scores": [],
        }

    context_str = "\n".join(retrieved_chunks)
    return {
        "user": request.user_email,
        "query": query,
        "retrieved_context": retrieved_chunks,
        "answer": f"Based on knowledge base:\n{context_str}",
        "backend": rag_result["backend"],
        "collection": rag_result["collection"],
        "embedding_model": rag_result["embedding_model"],
        "embedding_dimension": rag_result["embedding_dimension"],
        "similarity_scores": [m["similarity"] for m in rag_result["matches"]],
    }
