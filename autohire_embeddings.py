"""Shared singleton, Hugging Face InferenceClient, and Cloudflare Workers AI embedding service for AutoHire AI."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import logging
import math
import os
import re
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import anyio
import httpx
import numpy as np

logger = logging.getLogger("autohire.embeddings")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
# Prevent httpx/httpcore INFO logs from emitting URLs containing Cloudflare Account IDs
for _noisy_logger in ("httpx", "httpcore"):
    _lg = logging.getLogger(_noisy_logger)
    if _lg.level == logging.NOTSET or _lg.level < logging.WARNING:
        _lg.setLevel(logging.WARNING)

BGE_BASE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
BGE_SMALL_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CLOUDFLARE_BGE_SMALL_MODEL_NAME = "@cf/baai/bge-small-en-v1.5"
CLOUDFLARE_BGE_BASE_MODEL_NAME = "@cf/baai/bge-base-en-v1.5"
DEFAULT_CLOUDFLARE_BASE_URL = "https://api.cloudflare.com/client/v4"
KNOWN_MODEL_DIMENSIONS: Dict[str, int] = {
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-large-en-v1.5": 1024,
    "@cf/baai/bge-small-en-v1.5": 384,
    "@cf/baai/bge-base-en-v1.5": 768,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "all-MiniLM-L6-v2": 384,
}

BGE_MODEL_NAME = os.getenv("AUTOHIRE_EMBEDDING_MODEL", BGE_BASE_MODEL_NAME)
BGE_DIMENSION = KNOWN_MODEL_DIMENSIONS.get(BGE_MODEL_NAME, 768)
BGE_QUERY_INSTRUCTION = os.getenv(
    "AUTOHIRE_BGE_QUERY_INSTRUCTION",
    "Represent this sentence for searching relevant passages: ",
)
DEFAULT_HF_PROVIDER = os.getenv("HF_PROVIDER", "hf-inference")
DEFAULT_HF_BGE_ENDPOINT = f"https://router.huggingface.co/hf-inference/models/{BGE_MODEL_NAME}"
DEFAULT_OPENAI_ROUTER_ENDPOINT = "https://router.huggingface.co/v1/embeddings"

MINILM_MODEL_NAME = os.getenv("AUTOHIRE_LEGACY_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
MINILM_DIMENSION = 384

DEFAULT_BATCH_SIZE = max(1, int(os.getenv("AUTOHIRE_EMBED_BATCH_SIZE", "8")))

_VALID_PROVIDERS = {
    "local",
    "sentence_transformers",
    "external",
    "remote",
    "hf",
    "hf_inference",
    "hf-inference",
    "huggingface",
    "tei",
    "openai_compatible",
    "cloudflare",
}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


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
_EXTERNAL_SYNC_SEMAPHORE = threading.BoundedSemaphore(max(1, int(os.getenv("AUTOHIRE_BGE_MAX_CONCURRENCY", "4"))))
_EXTERNAL_CLIENT_LOCK = threading.RLock()
_SYNC_HTTP_CLIENT: Optional[httpx.Client] = None
_SYNC_HTTP_CLIENT_TIMEOUT: Optional[float] = None
_ASYNC_HTTP_CLIENTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()
_HF_SYNC_CLIENTS: Dict[Tuple[str, str, str, str, float], Any] = {}
_HF_ASYNC_CLIENTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[Tuple[str, str, str, str, float], Any]]" = weakref.WeakKeyDictionary()
_EXTERNAL_STATE_LOCK = threading.RLock()
_EXTERNAL_STATE: Dict[str, Any] = {
    "last_latency_ms": None,
    "last_error": None,
    "ready": False,
}


def get_embedding_provider() -> str:
    """Return 'local' or configured external embedding provider alias (default: 'local')."""
    raw = (os.getenv("AUTOHIRE_EMBEDDING_PROVIDER") or "local").strip().lower()
    if not raw or raw == "sentence_transformers":
        return "local"
    if raw not in _VALID_PROVIDERS:
        raise ValueError(
            f"Unsupported AUTOHIRE_EMBEDDING_PROVIDER '{raw}'. "
            f"Expected 'local' or one of {sorted(_VALID_PROVIDERS - {'local', 'sentence_transformers'})}."
        )
    return raw


def is_external_embedding_enabled() -> bool:
    """Return True only when remote Hugging Face / HTTP embedding inference is explicitly enabled."""
    return get_embedding_provider() != "local"


def get_hf_provider() -> str:
    """Return configured Hugging Face provider name (defaults to HF_PROVIDER env or 'hf-inference')."""
    raw = (os.getenv("HF_PROVIDER") or DEFAULT_HF_PROVIDER or "hf-inference").strip().lower()
    if raw in {"hf_inference", "hf"}:
        return "hf-inference"
    return raw


def get_hf_embedding_model() -> str:
    """Return Hugging Face embedding model configured via HF_EMBEDDING_MODEL or AUTOHIRE_EMBEDDING_MODEL."""
    explicit = (os.getenv("HF_EMBEDDING_MODEL") or "").strip()
    if explicit:
        return explicit
    return (os.getenv("AUTOHIRE_EMBEDDING_MODEL") or BGE_BASE_MODEL_NAME).strip()


def get_cloudflare_embedding_model() -> str:
    """Return Cloudflare Workers AI BGE model configured via CLOUDFLARE_EMBEDDING_MODEL (default: @cf/baai/bge-small-en-v1.5)."""
    explicit = (os.getenv("CLOUDFLARE_EMBEDDING_MODEL") or "").strip()
    if explicit:
        return explicit
    return CLOUDFLARE_BGE_SMALL_MODEL_NAME


def get_cloudflare_pooling() -> str:
    """Return configured Cloudflare pooling mode ('cls' default to match BGE-small, or 'mean'/'default')."""
    raw = (os.getenv("CLOUDFLARE_EMBEDDING_POOLING") or "cls").strip().lower()
    if raw not in {"cls", "mean", "default"}:
        raise ValueError(f"Unsupported CLOUDFLARE_EMBEDDING_POOLING '{raw}'. Expected 'cls', 'mean', or 'default'.")
    return raw


def _resolve_cloudflare_credentials() -> Tuple[str, str]:
    account_id = (os.getenv("CLOUDFLARE_ACCOUNT_ID") or "").strip()
    api_token = (os.getenv("CLOUDFLARE_API_TOKEN") or "").strip()
    return account_id, api_token


def is_cloudflare_account_id_valid(account_id: Optional[str] = None) -> bool:
    aid = (account_id if account_id is not None else _resolve_cloudflare_credentials()[0]).strip()
    return bool(re.fullmatch(r"[0-9a-fA-F]{32}", aid))


def _truncate_for_bge_tokens(text: str, max_chars: Optional[int] = None) -> str:
    """Clamp long passages cleanly on whitespace boundaries within BGE's 512-token context budget (~1800 chars)."""
    try:
        limit = max_chars if max_chars is not None else max(256, int(os.getenv("AUTOHIRE_CF_MAX_CHARS", "1800")))
    except ValueError:
        limit = 1800
    if len(text) <= limit:
        return text
    cut = text[:limit]
    last_space = cut.rfind(" ")
    if last_space > int(limit * 0.65):
        cut = cut[:last_space]
    return cut.strip() or text[:limit]


def get_model_dimension(model_name: str) -> int:
    """Resolve strict expected vector dimension for the configured embedding model."""
    clean = (model_name or "").strip()
    if clean in KNOWN_MODEL_DIMENSIONS:
        return KNOWN_MODEL_DIMENSIONS[clean]
    env_dim = (os.getenv("AUTOHIRE_EMBEDDING_DIMENSION") or "").strip()
    if env_dim.isdigit() and int(env_dim) > 0:
        return int(env_dim)
    raise ValueError(
        f"Unknown embedding dimension for model '{clean}'. "
        f"Known models: {sorted(KNOWN_MODEL_DIMENSIONS)} (or set AUTOHIRE_EMBEDDING_DIMENSION)."
    )


def get_active_bge_model_name() -> str:
    """Return active BGE model ID strictly preserving provider/model selection without silent fallback."""
    provider = get_embedding_provider()
    if provider == "cloudflare":
        return get_cloudflare_embedding_model()
    if provider != "local":
        return get_hf_embedding_model()
    return (os.getenv("AUTOHIRE_EMBEDDING_MODEL") or BGE_MODEL_NAME).strip()


def get_active_bge_dimension() -> int:
    """Return active BGE vector dimension (384 for bge-small-en-v1.5, 768 for bge-base-en-v1.5)."""
    return get_model_dimension(get_active_bge_model_name())


def _resolve_external_endpoint(provider: Optional[str] = None, model_name: Optional[str] = None) -> str:
    prov = (provider or get_embedding_provider()).strip().lower()
    explicit = (os.getenv("AUTOHIRE_BGE_API_URL") or "").strip()
    if explicit:
        return explicit
    if prov == "cloudflare":
        account_id, _ = _resolve_cloudflare_credentials()
        cf_base = (os.getenv("CLOUDFLARE_AI_BASE_URL") or DEFAULT_CLOUDFLARE_BASE_URL).strip().rstrip("/")
        target_model = model_name or get_cloudflare_embedding_model()
        aid_segment = account_id or "<CLOUDFLARE_ACCOUNT_ID>"
        return f"{cf_base}/accounts/{aid_segment}/ai/run/{target_model}"
    if prov == "openai_compatible":
        return DEFAULT_OPENAI_ROUTER_ENDPOINT
    target_model = model_name or get_active_bge_model_name()
    hf_prov = get_hf_provider()
    return f"https://router.huggingface.co/{hf_prov}/models/{target_model}"


def _sanitize_endpoint_for_telemetry(endpoint: str) -> str:
    try:
        parsed = urlsplit(endpoint)
        path = re.sub(r"/accounts/[^/]+/", "/accounts/***/", parsed.path)
        return f"{parsed.scheme}://{parsed.netloc}{path}" if parsed.scheme and parsed.netloc else re.sub(r"/accounts/[^/]+/", "/accounts/***/", endpoint)
    except Exception:
        return re.sub(r"/accounts/[^/]+/", "/accounts/***/", str(endpoint or ""))


def _sanitize_error_message(msg: str) -> str:
    clean = re.sub(r"hf_[A-Za-z0-9]{10,}", "hf_***", str(msg or ""))
    clean = re.sub(r"Bearer\s+\S+", "Bearer ***", clean, flags=re.IGNORECASE)
    clean = re.sub(r"/accounts/[^/\s]+/", "/accounts/***/", clean)
    for env_key in ("HF_TOKEN", "AUTOHIRE_BGE_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"):
        secret = (os.getenv(env_key) or "").strip()
        if secret and len(secret) >= 6:
            clean = clean.replace(secret, "***")
    return clean[:260]


def _resolve_external_api_key() -> str:
    for env_name in ("HF_TOKEN", "AUTOHIRE_BGE_API_KEY", "HUGGINGFACE_API_KEY", "HUGGINGFACEHUB_API_TOKEN"):
        val = (os.getenv(env_name) or "").strip()
        if val:
            return val
    return ""


def _external_timeout_seconds() -> float:
    try:
        return max(1.0, float(os.getenv("AUTOHIRE_BGE_TIMEOUT_SECONDS", "30.0")))
    except ValueError:
        return 30.0


def _external_max_retries() -> int:
    try:
        return max(0, min(4, int(os.getenv("AUTOHIRE_BGE_MAX_RETRIES", "2"))))
    except ValueError:
        return 2


def _external_retry_backoff() -> float:
    try:
        return max(0.05, float(os.getenv("AUTOHIRE_BGE_RETRY_BACKOFF", "0.75")))
    except ValueError:
        return 0.75


def _is_openai_embeddings_endpoint(endpoint: str, provider: str) -> bool:
    return provider == "openai_compatible" or endpoint.rstrip("/").endswith("/embeddings")


def _build_external_payload(items: Sequence[str], endpoint: str, provider: str, model_name: Optional[str] = None) -> Dict[str, Any]:
    target_model = model_name or get_active_bge_model_name()
    if _is_openai_embeddings_endpoint(endpoint, provider):
        return {
            "model": target_model,
            "input": list(items),
            "encoding_format": "float",
        }
    return {
        "inputs": list(items),
        "normalize": True,
        "truncate": True,
    }


def _build_external_headers(api_key: str) -> Dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "AutoHireAI/2.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _build_cloudflare_payload(items: Sequence[str]) -> Dict[str, Any]:
    clamped = [_truncate_for_bge_tokens(item) for item in items]
    payload: Dict[str, Any] = {"text": clamped}
    pooling = get_cloudflare_pooling()
    if pooling in {"cls", "mean"}:
        payload["pooling"] = pooling
    return payload


def _parse_cloudflare_response(data: Any, expected_count: int, expected_dim: int = 384) -> List[List[float]]:
    if not isinstance(data, dict):
        raise ValueError(f"Expected Cloudflare JSON object response, got {type(data).__name__}.")
    if data.get("errors"):
        first = data["errors"][0] if isinstance(data["errors"], list) and data["errors"] else data["errors"]
        code = first.get("code") if isinstance(first, dict) else None
        msg = first.get("message") if isinstance(first, dict) else str(first)
        code_hint = f" (code {code})" if code is not None else ""
        raise RuntimeError(f"Cloudflare Workers AI API error{code_hint}: {_sanitize_error_message(str(msg))}")
    if data.get("success") is False:
        raise RuntimeError("Cloudflare Workers AI request returned success=false.")

    result = data.get("result")
    if not isinstance(result, dict):
        raise ValueError("Cloudflare Workers AI response missing 'result' object.")

    shape = result.get("shape")
    if shape is not None:
        if not isinstance(shape, list) or len(shape) != 2 or not all(isinstance(x, int) for x in shape):
            raise ValueError(f"Cloudflare Workers AI returned invalid 'shape' metadata: {shape!r}.")
        if shape[0] != expected_count or shape[1] != expected_dim:
            raise ValueError(
                f"Cloudflare Workers AI returned shape {shape}, expected [{expected_count}, {expected_dim}]."
            )

    raw_vectors = result.get("data")
    if not isinstance(raw_vectors, list):
        raise ValueError("Cloudflare Workers AI response 'result' missing 'data' embedding matrix.")

    arr = np.asarray(raw_vectors, dtype=np.float32)
    if arr.ndim == 3:
        raise ValueError("Cloudflare endpoint returned unpooled 3D token embeddings; expected pooled 2D vectors.")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix from Cloudflare Workers AI, got shape {arr.shape}.")
    if arr.shape[0] != expected_count:
        raise ValueError(f"Expected {expected_count} embeddings from Cloudflare Workers AI, got {arr.shape[0]}.")
    return _validate_vectors(arr, expected_dim, expect_normalized=True)


def _parse_external_response(data: Any, expected_count: int, expected_dim: Optional[int] = None) -> List[List[float]]:
    target_dim = expected_dim or get_active_bge_dimension()
    if isinstance(data, dict):
        if data.get("error"):
            raise RuntimeError(f"External BGE inference API error: {_sanitize_error_message(str(data.get('error')))}")
        rows = data.get("data")
        if not isinstance(rows, list):
            raise ValueError("External BGE inference response dict missing 'data' embeddings list.")
        ordered = sorted(rows, key=lambda row: int(row.get("index", 0)) if isinstance(row, dict) else 0)
        vectors = []
        for row in ordered:
            if not isinstance(row, dict) or not isinstance(row.get("embedding"), list):
                raise ValueError("External BGE inference response row missing 'embedding' list.")
            vectors.append(row["embedding"])
        arr = np.asarray(vectors, dtype=np.float32)
    elif isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1 and expected_count == 1:
            arr = arr.reshape(1, -1)
    elif isinstance(data, list):
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1 and expected_count == 1:
            arr = arr.reshape(1, -1)
    else:
        raise ValueError(f"Unexpected external BGE response type: {type(data).__name__}.")

    if arr.ndim == 3:
        raise ValueError(
            "External embedding endpoint returned unpooled 3D token embeddings; "
            f"configure a CLS-pooled BGE endpoint returning 2D {target_dim}-d vectors."
        )
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}.")
    if arr.shape[0] != expected_count:
        raise ValueError(f"Expected {expected_count} embeddings from external API, got {arr.shape[0]}.")
    return _validate_vectors(arr, target_dim, expect_normalized=True)


def _compute_retry_delay(attempt: int, retry_after_header: Optional[str] = None) -> float:
    if retry_after_header:
        try:
            parsed = float(retry_after_header.strip())
            if parsed > 0:
                return min(10.0, parsed)
        except ValueError:
            pass
    return min(10.0, _external_retry_backoff() * (2 ** attempt))


def _raise_for_status_code(
    status_code: int,
    detail: str,
    endpoint: str,
    model_name: str = "",
    provider: str = "hf-inference",
) -> None:
    safe_url = _sanitize_endpoint_for_telemetry(endpoint)
    safe_detail = _sanitize_error_message(detail)
    model_hint = f" for model '{model_name}'" if model_name else ""
    is_cf = provider == "cloudflare" or "api.cloudflare.com" in endpoint.lower()
    svc = "Cloudflare Workers AI" if is_cf else "Hugging Face"
    if status_code == 401:
        raise RuntimeError(f"{svc} authentication failed (HTTP 401){model_hint} at {safe_url}.")
    if status_code == 402:
        hint = "quota/payment required" if is_cf else "pre-paid credits or PRO tier required"
        raise RuntimeError(f"{svc} returned HTTP 402 ({hint}){model_hint} at {safe_url}.")
    if status_code == 403:
        raise RuntimeError(f"{svc} inference access forbidden (HTTP 403){model_hint} at {safe_url}.")
    if status_code == 404:
        extra = " Check 32-hex CLOUDFLARE_ACCOUNT_ID and model ID." if is_cf else ""
        detail_hint = f" ({safe_detail})" if safe_detail else ""
        raise RuntimeError(f"{svc} model or route not found (HTTP 404){model_hint} at {safe_url}{detail_hint}.{extra}")
    suffix = f": {safe_detail}" if safe_detail else ""
    raise RuntimeError(f"External embedding inference failed with HTTP {status_code}{model_hint} at {safe_url}{suffix}")


def _raise_for_http_error(
    resp: httpx.Response,
    endpoint: str,
    model_name: str = "",
    provider: str = "hf-inference",
) -> None:
    detail = ""
    try:
        body = resp.json()
        if isinstance(body, dict):
            if body.get("error"):
                detail = str(body["error"])[:200]
            elif isinstance(body.get("errors"), list) and body["errors"]:
                first = body["errors"][0]
                if isinstance(first, dict):
                    code = first.get("code")
                    msg = first.get("message") or ""
                    detail = f"code={code} {msg}".strip()[:200] if code is not None else str(msg)[:200]
                else:
                    detail = str(first)[:200]
    except Exception:
        detail = (resp.text or "")[:200]
    _raise_for_status_code(resp.status_code, detail, endpoint, model_name=model_name, provider=provider)


def _get_sync_http_client() -> httpx.Client:
    global _SYNC_HTTP_CLIENT, _SYNC_HTTP_CLIENT_TIMEOUT
    timeout = _external_timeout_seconds()
    with _EXTERNAL_CLIENT_LOCK:
        if _SYNC_HTTP_CLIENT is not None and not _SYNC_HTTP_CLIENT.is_closed and _SYNC_HTTP_CLIENT_TIMEOUT == timeout:
            return _SYNC_HTTP_CLIENT
        if _SYNC_HTTP_CLIENT is not None and not _SYNC_HTTP_CLIENT.is_closed:
            try:
                _SYNC_HTTP_CLIENT.close()
            except Exception:
                pass
        _SYNC_HTTP_CLIENT = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
        _SYNC_HTTP_CLIENT_TIMEOUT = timeout
        return _SYNC_HTTP_CLIENT


def _get_async_http_client() -> httpx.AsyncClient:
    timeout = _external_timeout_seconds()
    loop = asyncio.get_running_loop()
    client = _ASYNC_HTTP_CLIENTS.get(loop)
    if client is not None and not client.is_closed:
        return client
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
        limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
    )
    _ASYNC_HTTP_CLIENTS[loop] = client
    return client


def _get_hf_inference_client(model_name: str, hf_provider: str, api_key: str, base_url: str = ""):
    from huggingface_hub import InferenceClient

    timeout = _external_timeout_seconds()
    tok_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12] if api_key else "anon"
    cache_key = (model_name, hf_provider, base_url, tok_digest, timeout)
    with _EXTERNAL_CLIENT_LOCK:
        cached = _HF_SYNC_CLIENTS.get(cache_key)
        if cached is not None:
            return cached
        kwargs: Dict[str, Any] = {"token": api_key or None, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        else:
            kwargs["model"] = model_name
            kwargs["provider"] = hf_provider
        client = InferenceClient(**kwargs)
        _HF_SYNC_CLIENTS[cache_key] = client
        return client


def _get_async_hf_inference_client(model_name: str, hf_provider: str, api_key: str, base_url: str = ""):
    from huggingface_hub import AsyncInferenceClient

    timeout = _external_timeout_seconds()
    loop = asyncio.get_running_loop()
    tok_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12] if api_key else "anon"
    cache_key = (model_name, hf_provider, base_url, tok_digest, timeout)
    with _EXTERNAL_CLIENT_LOCK:
        per_loop = _HF_ASYNC_CLIENTS.get(loop)
        if per_loop is None:
            per_loop = {}
            _HF_ASYNC_CLIENTS[loop] = per_loop
        cached = per_loop.get(cache_key)
        if cached is not None:
            return cached
        kwargs: Dict[str, Any] = {"token": api_key or None, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        else:
            kwargs["model"] = model_name
            kwargs["provider"] = hf_provider
        client = AsyncInferenceClient(**kwargs)
        per_loop[cache_key] = client
        return client


def reset_external_http_clients() -> None:
    """Close cached sync external HTTP and HF Inference clients cleanly (primarily for tests/shutdown)."""
    global _SYNC_HTTP_CLIENT, _SYNC_HTTP_CLIENT_TIMEOUT
    with _EXTERNAL_CLIENT_LOCK:
        if _SYNC_HTTP_CLIENT is not None and not _SYNC_HTTP_CLIENT.is_closed:
            try:
                _SYNC_HTTP_CLIENT.close()
            except Exception:
                pass
        _SYNC_HTTP_CLIENT = None
        _SYNC_HTTP_CLIENT_TIMEOUT = None
        _HF_SYNC_CLIENTS.clear()
        _HF_ASYNC_CLIENTS.clear()
    with _EXTERNAL_STATE_LOCK:
        _EXTERNAL_STATE["last_latency_ms"] = None
        _EXTERNAL_STATE["last_error"] = None
        _EXTERNAL_STATE["ready"] = False


def _record_external_status(latency_ms: Optional[float], error: Optional[str], ready: bool) -> None:
    with _EXTERNAL_STATE_LOCK:
        if latency_ms is not None:
            _EXTERNAL_STATE["last_latency_ms"] = round(latency_ms, 2)
        _EXTERNAL_STATE["last_error"] = _sanitize_error_message(error) if error else None
        _EXTERNAL_STATE["ready"] = ready


def _prepare_external_config():
    provider = get_embedding_provider()
    model_name = get_active_bge_model_name()
    expected_dim = get_model_dimension(model_name)
    hf_provider = get_hf_provider()
    explicit_url = (os.getenv("AUTOHIRE_BGE_API_URL") or "").strip()
    endpoint = _resolve_external_endpoint(provider, model_name=model_name)
    if provider == "cloudflare":
        account_id, api_token = _resolve_cloudflare_credentials()
        if not account_id or not api_token:
            raise RuntimeError(
                "External Cloudflare Workers AI embedding requested without CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN; "
                "set both in backend environment."
            )
        return provider, "", model_name, expected_dim, explicit_url, endpoint, api_token, "cloudflare"

    api_key = _resolve_external_api_key()
    use_openai = _is_openai_embeddings_endpoint(endpoint, provider)
    if not api_key and ("router.huggingface.co" in endpoint or not explicit_url):
        raise RuntimeError(
            "External Hugging Face embedding requested without HF_TOKEN; set HF_TOKEN in backend environment."
        )
    transport_kind = "openai" if use_openai else "hf"
    return provider, hf_provider, model_name, expected_dim, explicit_url, endpoint, api_key, transport_kind


def _handle_hf_exception(
    exc: Exception,
    attempt: int,
    max_retries: int,
    endpoint: str,
    model_name: str,
) -> Optional[float]:
    from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError

    if isinstance(exc, HfHubHTTPError):
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", 0)
        if status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
            retry_after = resp.headers.get("Retry-After") if resp is not None else None
            return _compute_retry_delay(attempt, retry_after)
        detail = ""
        if resp is not None:
            try:
                body = resp.json()
                if isinstance(body, dict) and body.get("error"):
                    detail = str(body["error"])[:200]
            except Exception:
                detail = (getattr(resp, "text", "") or "")[:200]
        _raise_for_status_code(status_code or 500, detail or str(exc), endpoint, model_name=model_name)

    if isinstance(exc, (InferenceTimeoutError, httpx.TimeoutException, httpx.TransportError)):
        if attempt < max_retries:
            return _compute_retry_delay(attempt)
        msg = f"External HF embedding transport/timeout error for '{model_name}': {type(exc).__name__}"
        raise RuntimeError(msg) from exc

    raise exc


def _embed_external_sync(items: Sequence[str], batch_size: int) -> List[List[float]]:
    if not items:
        return []
    effective_batch = max(1, min(32, int(batch_size or DEFAULT_BATCH_SIZE)))
    max_retries = _external_max_retries()
    provider, hf_provider, model_name, expected_dim, explicit_url, endpoint, api_key, transport_kind = _prepare_external_config()
    results: List[List[float]] = []

    for start in range(0, len(items), effective_batch):
        chunk = list(items[start : start + effective_batch])
        t0 = time.perf_counter()

        for attempt in range(max_retries + 1):
            try:
                if transport_kind in {"cloudflare", "openai"}:
                    headers = _build_external_headers(api_key)
                    payload = (
                        _build_cloudflare_payload(chunk)
                        if transport_kind == "cloudflare"
                        else _build_external_payload(chunk, endpoint, provider, model_name=model_name)
                    )
                    with _EXTERNAL_SYNC_SEMAPHORE:
                        resp = _get_sync_http_client().post(endpoint, headers=headers, json=payload)
                    if resp.status_code in _RETRYABLE_STATUS_CODES:
                        if attempt < max_retries:
                            time.sleep(_compute_retry_delay(attempt, resp.headers.get("Retry-After")))
                            continue
                        _raise_for_http_error(resp, endpoint, model_name=model_name, provider=provider)
                    if resp.status_code >= 400:
                        _raise_for_http_error(resp, endpoint, model_name=model_name, provider=provider)
                    vectors = (
                        _parse_cloudflare_response(resp.json(), expected_count=len(chunk), expected_dim=expected_dim)
                        if transport_kind == "cloudflare"
                        else _parse_external_response(resp.json(), expected_count=len(chunk), expected_dim=expected_dim)
                    )
                else:
                    client = _get_hf_inference_client(
                        model_name=model_name,
                        hf_provider=hf_provider,
                        api_key=api_key,
                        base_url=explicit_url,
                    )
                    with _EXTERNAL_SYNC_SEMAPHORE:
                        raw = client.feature_extraction(chunk, normalize=True, truncate=True)
                    vectors = _parse_external_response(raw, expected_count=len(chunk), expected_dim=expected_dim)

                results.extend(vectors)
                _record_external_status((time.perf_counter() - t0) * 1000.0, None, True)
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < max_retries:
                    time.sleep(_compute_retry_delay(attempt))
                    continue
                msg = f"External BGE inference transport error at {_sanitize_endpoint_for_telemetry(endpoint)}: {type(exc).__name__}"
                _record_external_status(None, msg, False)
                raise RuntimeError(msg) from exc
            except Exception as exc:
                if transport_kind in {"cloudflare", "openai"}:
                    _record_external_status(None, str(exc), False)
                    raise
                try:
                    delay = _handle_hf_exception(exc, attempt, max_retries, endpoint, model_name)
                except Exception as handled_exc:
                    _record_external_status(None, str(handled_exc), False)
                    raise
                if delay is not None:
                    time.sleep(delay)
                    continue
                _record_external_status(None, str(exc), False)
                raise

    return results


async def _embed_external_async(items: Sequence[str], batch_size: int) -> List[List[float]]:
    if not items:
        return []
    effective_batch = max(1, min(32, int(batch_size or DEFAULT_BATCH_SIZE)))
    max_retries = _external_max_retries()
    provider, hf_provider, model_name, expected_dim, explicit_url, endpoint, api_key, transport_kind = _prepare_external_config()
    results: List[List[float]] = []

    for start in range(0, len(items), effective_batch):
        chunk = list(items[start : start + effective_batch])
        t0 = time.perf_counter()

        for attempt in range(max_retries + 1):
            try:
                if transport_kind in {"cloudflare", "openai"}:
                    headers = _build_external_headers(api_key)
                    payload = (
                        _build_cloudflare_payload(chunk)
                        if transport_kind == "cloudflare"
                        else _build_external_payload(chunk, endpoint, provider, model_name=model_name)
                    )
                    client = _get_async_http_client()
                    resp = await client.post(endpoint, headers=headers, json=payload)
                    if resp.status_code in _RETRYABLE_STATUS_CODES:
                        if attempt < max_retries:
                            await anyio.sleep(_compute_retry_delay(attempt, resp.headers.get("Retry-After")))
                            continue
                        _raise_for_http_error(resp, endpoint, model_name=model_name, provider=provider)
                    if resp.status_code >= 400:
                        _raise_for_http_error(resp, endpoint, model_name=model_name, provider=provider)
                    vectors = (
                        _parse_cloudflare_response(resp.json(), expected_count=len(chunk), expected_dim=expected_dim)
                        if transport_kind == "cloudflare"
                        else _parse_external_response(resp.json(), expected_count=len(chunk), expected_dim=expected_dim)
                    )
                else:
                    client = _get_async_hf_inference_client(
                        model_name=model_name,
                        hf_provider=hf_provider,
                        api_key=api_key,
                        base_url=explicit_url,
                    )
                    raw = await client.feature_extraction(chunk, normalize=True, truncate=True)
                    vectors = _parse_external_response(raw, expected_count=len(chunk), expected_dim=expected_dim)

                results.extend(vectors)
                _record_external_status((time.perf_counter() - t0) * 1000.0, None, True)
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < max_retries:
                    await anyio.sleep(_compute_retry_delay(attempt))
                    continue
                msg = f"External BGE inference transport error at {_sanitize_endpoint_for_telemetry(endpoint)}: {type(exc).__name__}"
                _record_external_status(None, msg, False)
                raise RuntimeError(msg) from exc
            except Exception as exc:
                if transport_kind in {"cloudflare", "openai"}:
                    _record_external_status(None, str(exc), False)
                    raise
                try:
                    delay = _handle_hf_exception(exc, attempt, max_retries, endpoint, model_name)
                except Exception as handled_exc:
                    _record_external_status(None, str(handled_exc), False)
                    raise
                if delay is not None:
                    await anyio.sleep(delay)
                    continue
                _record_external_status(None, str(exc), False)
                raise

    return results


def verify_hf_authentication() -> Dict[str, Any]:
    """Validate HF_TOKEN authentication non-destructively via HfApi.whoami without printing credentials."""
    from huggingface_hub import HfApi

    api_key = _resolve_external_api_key()
    if not api_key:
        return {"authenticated": False, "error": "HF_TOKEN not configured"}
    try:
        info = HfApi(token=api_key).whoami()
        return {
            "authenticated": True,
            "type": info.get("type"),
            "is_pro": bool(info.get("isPro")),
            "auth_type": (info.get("auth") or {}).get("type"),
        }
    except Exception as exc:
        return {"authenticated": False, "error": _sanitize_error_message(str(exc))}


def verify_cloudflare_authentication() -> Dict[str, Any]:
    """Verify CLOUDFLARE_API_TOKEN and 32-hex CLOUDFLARE_ACCOUNT_ID format without exposing credentials."""
    account_id, api_token = _resolve_cloudflare_credentials()
    aid_valid_format = is_cloudflare_account_id_valid(account_id)
    if not account_id or not api_token:
        return {
            "authenticated": False,
            "account_id_set": bool(account_id),
            "account_id_valid_format": aid_valid_format,
            "api_token_set": bool(api_token),
            "error": "CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN not configured",
        }
    cf_base = (os.getenv("CLOUDFLARE_AI_BASE_URL") or DEFAULT_CLOUDFLARE_BASE_URL).strip().rstrip("/")
    try:
        resp = _get_sync_http_client().get(
            f"{cf_base}/user/tokens/verify",
            headers=_build_external_headers(api_token),
        )
        body = resp.json() if resp.headers.get("content-type", "").lower().startswith("application/json") else {}
        ok = resp.status_code == 200 and bool(isinstance(body, dict) and body.get("success", False))
        return {
            "authenticated": ok,
            "status_code": resp.status_code,
            "account_id_set": True,
            "account_id_valid_format": aid_valid_format,
            "api_token_set": True,
            "error": None if (ok and aid_valid_format) else (
                "CLOUDFLARE_ACCOUNT_ID is not a 32-character hexadecimal Cloudflare Account ID"
                if ok and not aid_valid_format
                else f"HTTP {resp.status_code}"
            ),
        }
    except Exception as exc:
        return {
            "authenticated": False,
            "account_id_set": True,
            "account_id_valid_format": aid_valid_format,
            "api_token_set": True,
            "error": _sanitize_error_message(str(exc)),
        }


def warmup_external_bge() -> Dict[str, Any]:
    """Validate external BGE inference with a tiny probe without loading torch or SentenceTransformer."""
    vec = embed_bge_query("software engineering warmup")
    prov = get_embedding_provider()
    return {
        "provider": prov,
        "hf_provider": None if prov == "cloudflare" else get_hf_provider(),
        "model": get_active_bge_model_name(),
        "endpoint": _sanitize_endpoint_for_telemetry(_resolve_external_endpoint()),
        "dimension": len(vec),
        "l2_norm": vector_l2_norm(vec),
        "ready": True,
    }


class _ExternalBGEHandle:
    """Lightweight handle returned by get_bge_model() in external mode without importing torch."""

    def __init__(self, provider: str, endpoint: str, model_name: Optional[str] = None, dimension: Optional[int] = None) -> None:
        self.provider = provider
        self.endpoint = _sanitize_endpoint_for_telemetry(endpoint)
        self.model_name = model_name or get_active_bge_model_name()
        self.dimension = dimension or get_model_dimension(self.model_name)


def get_bge_model():
    """Return the shared singleton SentenceTransformer or lightweight external provider descriptor."""
    if is_external_embedding_enabled():
        provider = get_embedding_provider()
        model_name = get_active_bge_model_name()
        dimension = get_model_dimension(model_name)
        endpoint = _resolve_external_endpoint(provider, model_name=model_name)
        if provider == "cloudflare":
            aid, tok = _resolve_cloudflare_credentials()
            if not aid or not tok:
                raise RuntimeError(
                    "External Cloudflare Workers AI embedding requested without CLOUDFLARE_ACCOUNT_ID and "
                    "CLOUDFLARE_API_TOKEN; set both in backend environment."
                )
        elif not _resolve_external_api_key() and "router.huggingface.co" in endpoint:
            raise RuntimeError(
                "External Hugging Face embedding requested without HF_TOKEN; set HF_TOKEN in backend environment."
            )
        return _ExternalBGEHandle(provider=provider, endpoint=endpoint, model_name=model_name, dimension=dimension)
    return _MANAGER.get_bge_model()


def get_minilm_model():
    """Return the shared singleton SentenceTransformer instance for all-MiniLM-L6-v2 (rollback/eval only)."""
    return _MANAGER.get_minilm_model()


def get_embedding_readiness() -> Dict[str, Any]:
    """Return readiness, caching, load timing, external embedding client state, and memory telemetry."""
    status = _MANAGER.status()
    provider = get_embedding_provider()
    active_model = get_active_bge_model_name()
    active_dim = get_model_dimension(active_model)
    endpoint = _resolve_external_endpoint(provider, model_name=active_model)
    if provider == "cloudflare":
        aid, tok = _resolve_cloudflare_credentials()
        external_configured = bool(aid and tok)
    else:
        api_key_set = bool(_resolve_external_api_key())
        external_configured = provider != "local" and (api_key_set or "router.huggingface.co" not in endpoint)
    with _EXTERNAL_STATE_LOCK:
        ext_snapshot = dict(_EXTERNAL_STATE)
    status.update(
        {
            "provider": provider,
            "hf_provider": get_hf_provider() if provider not in {"local", "cloudflare"} else None,
            "primary_model": active_model,
            "primary_dimension": active_dim,
            "external_configured": external_configured,
            "external_endpoint": _sanitize_endpoint_for_telemetry(endpoint) if provider != "local" else None,
            "external_ready": ext_snapshot["ready"] or (external_configured and ext_snapshot["last_error"] is None),
            "external_last_latency_ms": ext_snapshot["last_latency_ms"],
            "external_error": ext_snapshot["last_error"],
        }
    )
    if provider != "local":
        status["primary_loaded"] = bool(external_configured and ext_snapshot["last_error"] is None)
        status["primary_error"] = ext_snapshot["last_error"]
    return status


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
    """Generate normalized document embeddings using the active BGE model (no query prefix)."""
    if not isinstance(texts, (list, tuple)):
        raise ValueError("texts must be a sequence of strings.")
    if len(texts) == 0:
        return []
    cleaned = [_validate_non_empty_text(t) for t in texts]
    if is_external_embedding_enabled():
        return _embed_external_sync(cleaned, batch_size=batch_size)
    return _encode_validated_batch(get_bge_model(), cleaned, get_active_bge_dimension(), batch_size)


def embed_bge_document(text: str) -> List[float]:
    """Generate a single normalized BGE document embedding."""
    return embed_bge_documents([text], batch_size=1)[0]


def embed_bge_queries(queries: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> List[List[float]]:
    """Generate normalized BGE retrieval query embeddings with the official BGE query instruction."""
    if not isinstance(queries, (list, tuple)):
        raise ValueError("queries must be a sequence of strings.")
    if len(queries) == 0:
        return []
    formatted = [format_bge_query(q) for q in queries]
    if is_external_embedding_enabled():
        return _embed_external_sync(formatted, batch_size=batch_size)
    return _encode_validated_batch(get_bge_model(), formatted, get_active_bge_dimension(), batch_size)


def embed_bge_query(query: str) -> List[float]:
    """Generate a single normalized BGE query embedding."""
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
    """Generate a normalized 768-d BGE query embedding via async external HTTP or worker thread."""
    if is_external_embedding_enabled():
        formatted = [format_bge_query(query)]
        return (await _embed_external_async(formatted, batch_size=1))[0]
    return await anyio.to_thread.run_sync(embed_bge_query, query)


async def embed_bge_documents_async(texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE) -> List[List[float]]:
    """Generate normalized 768-d document embeddings via async external HTTP or worker thread."""
    if not isinstance(texts, (list, tuple)):
        raise ValueError("texts must be a sequence of strings.")
    if len(texts) == 0:
        return []
    cleaned = [_validate_non_empty_text(t) for t in texts]
    if is_external_embedding_enabled():
        return await _embed_external_async(cleaned, batch_size=batch_size)
    return await anyio.to_thread.run_sync(embed_bge_documents, cleaned, batch_size)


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
