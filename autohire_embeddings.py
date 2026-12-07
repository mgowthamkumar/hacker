"""Shared singleton embedding service for AutoHire AI (BGE Base + MiniLM rollback/eval)."""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import anyio
import numpy as np

logger = logging.getLogger("autohire.embeddings")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

BGE_MODEL_NAME = os.getenv("AUTOHIRE_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
BGE_DIMENSION = 768
BGE_QUERY_INSTRUCTION = os.getenv(
    "AUTOHIRE_BGE_QUERY_INSTRUCTION",
    "Represent this sentence for searching relevant passages: ",
)

MINILM_MODEL_NAME = os.getenv("AUTOHIRE_LEGACY_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
MINILM_DIMENSION = 384

DEFAULT_BATCH_SIZE = max(1, int(os.getenv("AUTOHIRE_EMBED_BATCH_SIZE", "8")))


def configure_local_hf_cache() -> str:
    """Configure Hugging Face and Sentence-Transformers cache paths without forcing downloads."""
    cache_root = os.getenv("AUTOHIRE_HF_CACHE_DIR") or os.getenv("HF_HOME")
    if cache_root:
        os.environ.setdefault("HF_HOME", cache_root)
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", cache_root)
        return cache_root
    return str(Path.home() / ".cache" / "huggingface")


def _get_ram_snapshot_mb() -> Dict[str, Optional[float]]:
    try:
        import psutil

        proc = psutil.Process()
        mem = proc.memory_info()
        sys_mem = psutil.virtual_memory()
        return {
            "process_rss_mb": round(mem.rss / (1024 * 1024), 2),
            "process_vms_mb": round(mem.vms / (1024 * 1024), 2),
            "system_available_mb": round(sys_mem.available / (1024 * 1024), 2),
        }
    except Exception:
        return {"process_rss_mb": None, "process_vms_mb": None, "system_available_mb": None}


def _validate_non_empty_text(text: Any) -> str:
    if not isinstance(text, str):
        raise ValueError("Embedding input must be a string.")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Embedding input cannot be empty or whitespace.")
    return cleaned


def _validate_vectors(vectors: np.ndarray, expected_dim: int, expect_normalized: bool = True) -> List[List[float]]:
    if vectors is None or len(vectors) == 0:
        raise ValueError("Generated empty embedding output.")
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != expected_dim:
        raise ValueError(f"Expected {expected_dim}-dimensional embeddings, got {arr.shape[1]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Generated embeddings contain NaN or Inf values.")

    if expect_normalized:
        norms = np.linalg.norm(arr, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            # Re-normalize defensively if floating-point tolerance drifted slightly
            safe_norms = np.where(norms == 0.0, 1.0, norms)[:, None]
            arr = arr / safe_norms
            norms = np.linalg.norm(arr, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-3):
                raise ValueError("Failed to verify unit L2 norm on normalized embeddings.")
    return arr.tolist()


def _configure_torch_inference() -> None:
    """Bound CPU thread scratch memory and configure low-overhead inference."""
    try:
        import torch

        raw_threads = os.getenv("AUTOHIRE_TORCH_THREADS", "").strip()
        target_threads = int(raw_threads) if raw_threads else min(4, os.cpu_count() or 2)
        if target_threads > 0:
            torch.set_num_threads(target_threads)
    except Exception:
        pass


def _instantiate_sentence_transformer(model_name: str, device: str, local_files_only: bool):
    from sentence_transformers import SentenceTransformer

    kwargs: Dict[str, Any] = {"device": device}
    if local_files_only:
        kwargs["local_files_only"] = True
    try:
        model = SentenceTransformer(model_name, model_kwargs={"low_cpu_mem_usage": True}, **kwargs)
    except TypeError:
        model = SentenceTransformer(model_name, **kwargs)
    try:
        model.eval()
    except Exception:
        pass
    gc.collect()
    return model


def _load_sentence_transformer(model_name: str):
    """Load SentenceTransformer preferring local cache first to avoid unnecessary restarts/downloads."""
    cache_dir = configure_local_hf_cache()
    _configure_torch_inference()
    device = os.getenv("AUTOHIRE_EMBED_DEVICE", "cpu")
    offline_only = os.getenv("AUTOHIRE_HF_OFFLINE", "").lower() in {"1", "true", "yes"}

    try:
        logger.info("Loading SentenceTransformer '%s' from local cache (%s)...", model_name, cache_dir)
        return _instantiate_sentence_transformer(model_name, device=device, local_files_only=True)
    except Exception as local_err:
        if offline_only:
            raise RuntimeError(
                f"Model '{model_name}' could not be loaded offline from local cache: {local_err}"
            ) from local_err
        logger.warning(
            "Local cache lookup for '%s' fell back to remote hub (%s); downloading once.",
            model_name,
            local_err,
        )
        return _instantiate_sentence_transformer(model_name, device=device, local_files_only=False)


class _ModelManager:
    """Thread-safe shared singleton registry for BGE Base and rollback MiniLM."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bge_model: Any = None
        self._bge_load_seconds: Optional[float] = None
        self._bge_error: Optional[str] = None
        self._minilm_model: Any = None
        self._minilm_load_seconds: Optional[float] = None
        self._minilm_error: Optional[str] = None

    def get_bge_model(self):
        if self._bge_model is not None:
            return self._bge_model
        with self._lock:
            if self._bge_model is not None:
                return self._bge_model
            start = time.perf_counter()
            try:
                model = _load_sentence_transformer(BGE_MODEL_NAME)
                elapsed = round(time.perf_counter() - start, 4)
                self._bge_model = model
                self._bge_load_seconds = elapsed
                self._bge_error = None
                ram = _get_ram_snapshot_mb()
                logger.info(
                    "Loaded shared BGE model '%s' in %.2fs (RSS=%s MB).",
                    BGE_MODEL_NAME,
                    elapsed,
                    ram.get("process_rss_mb"),
                )
                return self._bge_model
            except Exception as exc:
                self._bge_error = str(exc)
                logger.exception("Failed to initialize BGE model '%s': %s", BGE_MODEL_NAME, exc)
                raise RuntimeError(f"Failed to load BGE embedding model '{BGE_MODEL_NAME}': {exc}") from exc

    def get_minilm_model(self):
        if self._minilm_model is not None:
            return self._minilm_model
        with self._lock:
            if self._minilm_model is not None:
                return self._minilm_model
            start = time.perf_counter()
            try:
                model = _load_sentence_transformer(MINILM_MODEL_NAME)
                elapsed = round(time.perf_counter() - start, 4)
                self._minilm_model = model
                self._minilm_load_seconds = elapsed
                self._minilm_error = None
                logger.info("Loaded MiniLM rollback/eval model '%s' in %.2fs.", MINILM_MODEL_NAME, elapsed)
                return self._minilm_model
            except Exception as exc:
                self._minilm_error = str(exc)
                logger.exception("Failed to initialize MiniLM model '%s': %s", MINILM_MODEL_NAME, exc)
                raise RuntimeError(f"Failed to load MiniLM embedding model '{MINILM_MODEL_NAME}': {exc}") from exc

    def is_bge_ready(self) -> bool:
        return self._bge_model is not None and self._bge_error is None

    def status(self) -> Dict[str, Any]:
        return {
            "primary_model": BGE_MODEL_NAME,
            "primary_dimension": BGE_DIMENSION,
            "primary_loaded": self._bge_model is not None,
            "primary_load_seconds": self._bge_load_seconds,
            "primary_error": self._bge_error,
            "legacy_model": MINILM_MODEL_NAME,
            "legacy_dimension": MINILM_DIMENSION,
            "legacy_loaded": self._minilm_model is not None,
            "legacy_load_seconds": self._minilm_load_seconds,
            "legacy_error": self._minilm_error,
            "cache_dir": configure_local_hf_cache(),
            "memory": _get_ram_snapshot_mb(),
        }


_MANAGER = _ModelManager()
_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(max(1, int(os.getenv("AUTOHIRE_EMBED_MAX_CONCURRENCY", "1"))))


def get_bge_model():
    """Return the shared singleton SentenceTransformer instance for BAAI/bge-base-en-v1.5."""
    return _MANAGER.get_bge_model()


def get_minilm_model():
    """Return the shared singleton SentenceTransformer instance for all-MiniLM-L6-v2 (rollback/eval only)."""
    return _MANAGER.get_minilm_model()


def get_embedding_readiness() -> Dict[str, Any]:
    """Return readiness, caching, load timing, and memory telemetry for shared embedding models."""
    return _MANAGER.status()


def format_bge_query(query: str) -> str:
    """Apply the official BGE retrieval query instruction without applying it twice."""
    cleaned = _validate_non_empty_text(query)
    if cleaned.startswith(BGE_QUERY_INSTRUCTION):
        return cleaned
    return f"{BGE_QUERY_INSTRUCTION}{cleaned}"


def _encode_validated_batch(model: Any, items: Sequence[str], expected_dim: int, batch_size: int) -> List[List[float]]:
    try:
        import torch

        inference_ctx = torch.inference_mode()
    except Exception:
        from contextlib import nullcontext

        inference_ctx = nullcontext()

    with _INFERENCE_SEMAPHORE:
        with inference_ctx:
            raw = model.encode(
                list(items),
                batch_size=max(1, int(batch_size or DEFAULT_BATCH_SIZE)),
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
    validated = _validate_vectors(raw, expected_dim, expect_normalized=True)
    if len(items) >= DEFAULT_BATCH_SIZE:
        gc.collect()
    return validated


def embed_bge_documents(texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> List[List[float]]:
    """Generate normalized 768-d document embeddings using BAAI/bge-base-en-v1.5 (no query prefix)."""
    if not isinstance(texts, (list, tuple)):
        raise ValueError("texts must be a sequence of strings.")
    if len(texts) == 0:
        return []
    cleaned = [_validate_non_empty_text(t) for t in texts]
    return _encode_validated_batch(get_bge_model(), cleaned, BGE_DIMENSION, batch_size)


def embed_bge_document(text: str) -> List[float]:
    """Generate a single normalized 768-d document embedding."""
    return embed_bge_documents([text], batch_size=1)[0]


def embed_bge_queries(queries: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> List[List[float]]:
    """Generate normalized 768-d retrieval query embeddings with the BGE query instruction."""
    if not isinstance(queries, (list, tuple)):
        raise ValueError("queries must be a sequence of strings.")
    if len(queries) == 0:
        return []
    formatted = [format_bge_query(q) for q in queries]
    return _encode_validated_batch(get_bge_model(), formatted, BGE_DIMENSION, batch_size)


def embed_bge_query(query: str) -> List[float]:
    """Generate a single normalized 768-d BGE query embedding."""
    return embed_bge_queries([query], batch_size=1)[0]


def embed_minilm_documents(texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> List[List[float]]:
    """Generate normalized 384-d legacy MiniLM document embeddings (for migration rollback/eval)."""
    if not isinstance(texts, (list, tuple)):
        raise ValueError("texts must be a sequence of strings.")
    if len(texts) == 0:
        return []
    cleaned = [_validate_non_empty_text(t) for t in texts]
    return _encode_validated_batch(get_minilm_model(), cleaned, MINILM_DIMENSION, batch_size)


def embed_minilm_document(text: str) -> List[float]:
    """Generate a single normalized 384-d legacy MiniLM document embedding."""
    return embed_minilm_documents([text], batch_size=1)[0]


def embed_minilm_query(query: str) -> List[float]:
    """Generate a normalized 384-d legacy MiniLM query embedding."""
    cleaned = _validate_non_empty_text(query)
    return _encode_validated_batch(get_minilm_model(), [cleaned], MINILM_DIMENSION, 1)[0]


async def embed_bge_query_async(query: str) -> List[float]:
    """Offload CPU-bound BGE query encoding to a worker thread so FastAPI event loops stay responsive."""
    return await anyio.to_thread.run_sync(embed_bge_query, query)


async def embed_bge_documents_async(texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> List[List[float]]:
    """Offload CPU-bound BGE document batch encoding to a worker thread."""
    return await anyio.to_thread.run_sync(embed_bge_documents, list(texts), batch_size)


def vector_l2_norm(vector: Sequence[float]) -> float:
    """Compute rounded L2 norm for telemetry and validation."""
    return round(math.sqrt(sum(float(x) * float(x) for x in vector)), 4)


try:
    from langchain_core.embeddings import Embeddings as _LangChainEmbeddingsBase
except Exception:
    class _LangChainEmbeddingsBase:  # type: ignore[no-redef]
        pass


class SharedBGEEmbeddings(_LangChainEmbeddingsBase):
    """LangChain-compatible adapter delegating to the single shared BGE SentenceTransformer instance."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        valid = [t for t in texts if isinstance(t, str) and t.strip()]
        if not valid:
            return []
        return embed_bge_documents(valid)

    def embed_query(self, text: str) -> List[float]:
        return embed_bge_query(text)


class SharedMiniLMEmbeddings(_LangChainEmbeddingsBase):
    """LangChain-compatible adapter delegating to the shared legacy MiniLM instance (rollback only)."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        valid = [t for t in texts if isinstance(t, str) and t.strip()]
        if not valid:
            return []
        return embed_minilm_documents(valid)

    def embed_query(self, text: str) -> List[float]:
        return embed_minilm_query(text)
