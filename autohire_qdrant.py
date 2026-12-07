"""Opt-in Qdrant Cloud vector store adapter preserving BGE 768-d cosine retrieval and metadata filters."""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import httpx

from autohire_embeddings import DEFAULT_BATCH_SIZE, embed_bge_documents, embed_bge_query
from autohire_vector_common import (
    BGE_COLLECTION_KEY_MAP,
    COLLECTION_JOBS_BGE,
    COLLECTION_JOBS_BGE_SMALL,
    COLLECTION_RAG_BGE,
    COLLECTION_RAG_BGE_SMALL,
    COLLECTION_RESUMES_BGE,
    COLLECTION_RESUMES_BGE_SMALL,
    COLLECTION_SPECS,
    DEFAULT_JOB_TOP_K,
    DEFAULT_RAG_TOP_K,
    build_hybrid_job_query,
    build_resume_chunk_records,
    content_sha256,
    dedup_signature,
    default_min_similarity,
    get_bge_collection_key_map,
    rank_hybrid_job_matches,
    sanitize_metadata,
    validate_collection_vectors,
)

logger = logging.getLogger("autohire.qdrant")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

QDRANT_BGE_COLLECTIONS: Tuple[str, ...] = (
    COLLECTION_RAG_BGE,
    COLLECTION_JOBS_BGE,
    COLLECTION_RESUMES_BGE,
)
QDRANT_BGE_SMALL_COLLECTIONS: Tuple[str, ...] = (
    COLLECTION_RAG_BGE_SMALL,
    COLLECTION_JOBS_BGE_SMALL,
    COLLECTION_RESUMES_BGE_SMALL,
)


def get_active_qdrant_collections(model_name: Optional[str] = None) -> Tuple[str, ...]:
    """Return active BGE collection names matching configured BGE model (384-d small or 768-d base)."""
    key_map = get_bge_collection_key_map(model_name)
    return (key_map["rag"], key_map["jobs"], key_map["resumes"])
QDRANT_INDEXED_PAYLOAD_FIELDS: Tuple[str, ...] = (
    "category_lower",
    "source_group",
    "type",
    "domain",
    "content_hash",
    "embedding_model",
)

_CLIENT_LOCK = threading.RLock()
_CLIENT_CACHE: Dict[Tuple[str, float], Any] = {}


def _import_qdrant():
    try:
        from qdrant_client import QdrantClient, models

        return QdrantClient, models
    except Exception as exc:
        raise RuntimeError(
            f"qdrant-client is required for Qdrant vector operations but is not installed: {exc}"
        ) from exc


def doc_id_to_point_id(collection_name: str, doc_id: str) -> str:
    """Map arbitrary AutoHire string document IDs deterministically to valid UUIDv5 Qdrant point IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection_name}::{doc_id}"))


def _qdrant_timeout_seconds() -> float:
    try:
        return max(2.0, float(os.getenv("AUTOHIRE_QDRANT_TIMEOUT_SECONDS", "20.0")))
    except ValueError:
        return 20.0


def _sanitize_qdrant_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}" if parsed.scheme and parsed.netloc else url
    except Exception:
        return url


def _resolve_qdrant_credentials() -> Tuple[Optional[str], str, Optional[str]]:
    location = (os.getenv("AUTOHIRE_QDRANT_LOCATION") or "").strip() or None
    url = (os.getenv("QDRANT_URL") or "").strip() or None
    api_key = (os.getenv("QDRANT_API_KEY") or "").strip()
    return url, api_key, location


def is_qdrant_configured() -> bool:
    url, api_key, location = _resolve_qdrant_credentials()
    if location:
        return True
    return bool(url and api_key)


def get_qdrant_client(
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    location: Optional[str] = None,
):
    """Return a cached REST-based QdrantClient configured from env or explicit args."""
    QdrantClient, _ = _import_qdrant()
    env_url, env_key, env_loc = _resolve_qdrant_credentials()
    eff_loc = location if location is not None else env_loc
    eff_url = (url if url is not None else env_url) or ""
    eff_key = (api_key if api_key is not None else env_key) or ""
    timeout = _qdrant_timeout_seconds()

    if eff_loc:
        cache_key = (f"loc:{eff_loc}", timeout)
        with _CLIENT_LOCK:
            if cache_key not in _CLIENT_CACHE:
                _CLIENT_CACHE[cache_key] = QdrantClient(location=eff_loc)
            return _CLIENT_CACHE[cache_key]

    if not eff_url:
        raise RuntimeError("QDRANT_URL is not configured.")
    if not eff_key:
        typo_hint = " (detected QRANT_API_KEY in env — rename it to QDRANT_API_KEY)" if os.getenv("QRANT_API_KEY") else ""
        raise RuntimeError(f"QDRANT_API_KEY is not configured{typo_hint}.")

    cache_key = (f"url:{_sanitize_qdrant_url(eff_url)}", timeout)
    with _CLIENT_LOCK:
        if cache_key not in _CLIENT_CACHE:
            _CLIENT_CACHE[cache_key] = QdrantClient(
                url=eff_url,
                api_key=eff_key,
                timeout=timeout,
                prefer_grpc=False,
            )
        return _CLIENT_CACHE[cache_key]


def reset_qdrant_clients() -> None:
    """Clear cached Qdrant client instances (primarily for tests)."""
    with _CLIENT_LOCK:
        for client in _CLIENT_CACHE.values():
            try:
                client.close()
            except Exception:
                pass
        _CLIENT_CACHE.clear()


def _with_qdrant_retry(fn: Callable[[], Any], max_retries: int = 2) -> Any:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (httpx.TimeoutException, httpx.TransportError, ConnectionError, TimeoutError) as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"Qdrant Cloud transient network failure after {attempt + 1} attempts: {type(exc).__name__}") from exc
            time.sleep(min(4.0, 0.5 * (2 ** attempt)))


def _extract_vector_params(info: Any) -> Tuple[Optional[int], Optional[Any]]:
    config = getattr(info, "config", None)
    params = getattr(config, "params", None)
    vectors = getattr(params, "vectors", None)
    if vectors is None:
        return None, None
    if isinstance(vectors, dict):
        first = next(iter(vectors.values()), None)
        return getattr(first, "size", None), getattr(first, "distance", None)
    return getattr(vectors, "size", None), getattr(vectors, "distance", None)


def _is_in_memory_client(client: Any) -> bool:
    return client.__class__.__name__ == "QdrantClient" and getattr(getattr(client, "_client", None), "location", None) == ":memory:"


def ensure_qdrant_collection(collection_name: str, client: Optional[Any] = None) -> Dict[str, Any]:
    """Ensure a cosine Qdrant collection (384-d or 768-d) and required keyword payload indexes exist."""
    _, models = _import_qdrant()
    spec = COLLECTION_SPECS.get(collection_name)
    if not spec or spec.backend != "bge":
        raise ValueError(f"Only registered BGE collections are supported in Qdrant; got '{collection_name}'.")

    qclient = client or get_qdrant_client()
    exists = _with_qdrant_retry(lambda: qclient.collection_exists(spec.name))
    if not exists:
        _with_qdrant_retry(
            lambda: qclient.create_collection(
                collection_name=spec.name,
                vectors_config=models.VectorParams(
                    size=spec.dimension,
                    distance=models.Distance.COSINE,
                ),
            )
        )
        logger.info("Created Qdrant collection '%s' (%sd cosine).", spec.name, spec.dimension)

    info = _with_qdrant_retry(lambda: qclient.get_collection(spec.name))
    size, dist = _extract_vector_params(info)
    if size != spec.dimension:
        raise ValueError(
            f"Qdrant collection '{spec.name}' dimension mismatch: has {size}, expected {spec.dimension}."
        )
    if dist != models.Distance.COSINE:
        raise ValueError(
            f"Qdrant collection '{spec.name}' distance mismatch: has {dist}, expected {models.Distance.COSINE}."
        )

    if not _is_in_memory_client(qclient):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for field_name in QDRANT_INDEXED_PAYLOAD_FIELDS:
                try:
                    qclient.create_payload_index(
                        collection_name=spec.name,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                        wait=True,
                    )
                except Exception as idx_exc:
                    logger.debug("Payload index creation note for %s.%s: %s", spec.name, field_name, idx_exc)

    return {
        "name": spec.name,
        "dimension": size,
        "distance": str(dist),
        "points_count": getattr(info, "points_count", None),
    }


def build_qdrant_filter(where: Optional[Dict[str, Any]]) -> Optional[Any]:
    """Translate Chroma-style scalar/and metadata filters cleanly to Qdrant Filter."""
    if not where:
        return None
    _, models = _import_qdrant()
    conditions: List[Any] = []

    if "$and" in where and isinstance(where["$and"], (list, tuple)):
        for clause in where["$and"]:
            if isinstance(clause, dict):
                for key, val in clause.items():
                    if not str(key).startswith("$") and val is not None:
                        conditions.append(
                            models.FieldCondition(key=str(key), match=models.MatchValue(value=val))
                        )
    else:
        for key, val in where.items():
            if str(key).startswith("$") or val is None:
                continue
            conditions.append(
                models.FieldCondition(key=str(key), match=models.MatchValue(value=val))
            )

    return models.Filter(must=conditions) if conditions else None


def upsert_qdrant_records(
    collection_name: str,
    records: Sequence[Dict[str, Any]],
    client: Optional[Any] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    skip_existing: bool = True,
) -> Dict[str, int]:
    """
    Idempotently upsert records into Qdrant Cloud with deterministic UUIDv5 IDs and full payload preservation.
    Accepts optional pre-computed 768-d 'embedding' vectors on each record; otherwise embeds with BGE.
    """
    _, models = _import_qdrant()
    spec = COLLECTION_SPECS[collection_name]
    qclient = client or get_qdrant_client()
    ensure_qdrant_collection(collection_name, client=qclient)

    seen_ids = set()
    unique_records: List[Dict[str, Any]] = []
    for rec in records:
        rid = str(rec.get("id") or "").strip()
        text = str(rec.get("text") or "").strip()
        if not rid or not text or rid in seen_ids:
            continue
        seen_ids.add(rid)
        meta = sanitize_metadata(rec.get("metadata"))
        meta["content_hash"] = meta.get("content_hash") or content_sha256(text)
        meta["embedding_model"] = spec.model_name
        meta["embedding_dimension"] = spec.dimension
        meta.setdefault("source_id", rid)
        unique_records.append(
            {
                "id": rid,
                "point_id": doc_id_to_point_id(collection_name, rid),
                "text": text,
                "metadata": meta,
                "embedding": rec.get("embedding"),
            }
        )

    inserted = 0
    skipped = 0
    bsize = max(1, int(batch_size or DEFAULT_BATCH_SIZE))

    for i in range(0, len(unique_records), bsize):
        batch = unique_records[i : i + bsize]
        to_process = batch

        if skip_existing:
            batch_point_ids = [r["point_id"] for r in batch]
            existing_points = _with_qdrant_retry(
                lambda pids=batch_point_ids: qclient.retrieve(
                    collection_name=spec.name,
                    ids=pids,
                    with_payload=["content_hash"],
                    with_vectors=False,
                )
            )
            existing_hashes = {
                str(pt.id): (pt.payload or {}).get("content_hash")
                for pt in (existing_points or [])
            }
            to_process = []
            for rec in batch:
                if existing_hashes.get(rec["point_id"]) == rec["metadata"]["content_hash"]:
                    skipped += 1
                else:
                    to_process.append(rec)

        if not to_process:
            continue

        precomputed = [r["embedding"] for r in to_process]
        if all(vec is not None for vec in precomputed):
            vectors = [list(map(float, vec)) for vec in precomputed]
        else:
            vectors = embed_bge_documents([r["text"] for r in to_process], batch_size=bsize)
        validate_collection_vectors(collection_name, vectors)

        points = [
            models.PointStruct(
                id=rec["point_id"],
                vector=vec,
                payload={
                    "doc_id": rec["id"],
                    "text": rec["text"],
                    **rec["metadata"],
                },
            )
            for rec, vec in zip(to_process, vectors)
        ]
        _with_qdrant_retry(
            lambda pts=points: qclient.upsert(
                collection_name=spec.name,
                points=pts,
                wait=True,
            )
        )
        inserted += len(points)

    count_res = _with_qdrant_retry(lambda: qclient.count(collection_name=spec.name, exact=True))
    total = int(getattr(count_res, "count", 0) or 0)
    return {"inserted": inserted, "skipped": skipped, "total": total}


def query_qdrant_collection(
    collection_name: str,
    query_text: str,
    top_k: int = DEFAULT_RAG_TOP_K,
    min_similarity: Optional[float] = None,
    where: Optional[Dict[str, Any]] = None,
    client: Optional[Any] = None,
    deduplicate_content: bool = True,
) -> List[Dict[str, Any]]:
    """Query a Qdrant cosine collection using BGE query embeddings and return Chroma-compatible match dicts."""
    spec = COLLECTION_SPECS.get(collection_name)
    if not spec or spec.backend != "bge":
        raise ValueError(f"Unsupported Qdrant BGE collection '{collection_name}'.")

    cleaned_query = (query_text or "").strip()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")

    qclient = client or get_qdrant_client()
    if not _with_qdrant_retry(lambda: qclient.collection_exists(spec.name)):
        return []

    count_res = _with_qdrant_retry(lambda: qclient.count(collection_name=spec.name, exact=True))
    total_count = int(getattr(count_res, "count", 0) or 0)
    if total_count == 0:
        return []

    q_vec = embed_bge_query(cleaned_query)
    validate_collection_vectors(collection_name, [q_vec])

    fetch_k = min(total_count, max(int(top_k) * 2 if deduplicate_content else int(top_k), int(top_k)))
    q_filter = build_qdrant_filter(where)

    try:
        response = _with_qdrant_retry(
            lambda: qclient.query_points(
                collection_name=spec.name,
                query=q_vec,
                query_filter=q_filter,
                limit=fetch_k,
                with_payload=True,
                with_vectors=False,
            )
        )
    except Exception as exc:
        if q_filter is not None:
            logger.warning("Qdrant metadata-filtered query failed on %s (%s); retrying unfiltered.", spec.name, exc)
            response = _with_qdrant_retry(
                lambda: qclient.query_points(
                    collection_name=spec.name,
                    query=q_vec,
                    query_filter=None,
                    limit=fetch_k,
                    with_payload=True,
                    with_vectors=False,
                )
            )
        else:
            raise

    threshold = default_min_similarity(spec.backend, "rag") if min_similarity is None else float(min_similarity)
    seen_hashes = set()
    results: List[Dict[str, Any]] = []

    for hit in (getattr(response, "points", None) or []):
        raw_score = float(getattr(hit, "score", 0.0) or 0.0)
        similarity = round(max(0.0, min(1.0, raw_score)), 4)
        if similarity < threshold:
            continue
        payload = dict(getattr(hit, "payload", None) or {})
        text_str = str(payload.pop("text", "") or "")
        doc_id = str(payload.pop("doc_id", None) or payload.get("source_id") or hit.id)
        if deduplicate_content:
            sig = dedup_signature(text_str)
            if sig in seen_hashes:
                continue
            seen_hashes.add(sig)
        results.append(
            {
                "id": doc_id,
                "text": text_str,
                "metadata": payload,
                "similarity": similarity,
                "distance": round(max(0.0, 1.0 - raw_score), 4),
                "embedding_model": spec.model_name,
                "embedding_dimension": spec.dimension,
            }
        )
        if len(results) >= int(top_k):
            break

    return results


def retrieve_rag_context_qdrant(
    query: str,
    collection_key: str = "rag",
    top_k: int = DEFAULT_RAG_TOP_K,
    min_similarity: Optional[float] = None,
    category: Optional[str] = None,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Unified BGE Qdrant retrieval preserving collection routing and unfiltered fallback."""
    key_map = get_bge_collection_key_map()
    if collection_key not in key_map:
        raise ValueError(f"Unsupported collection_key '{collection_key}'.")

    target_collection = key_map[collection_key]
    where_filter: Optional[Dict[str, Any]] = None
    if category and str(category).strip().lower() not in {"all", ""}:
        where_filter = {"category_lower": str(category).strip().lower()}

    effective_threshold = (
        default_min_similarity("bge", collection_key) if min_similarity is None else float(min_similarity)
    )
    matches = query_qdrant_collection(
        target_collection,
        query_text=query,
        top_k=top_k,
        min_similarity=effective_threshold,
        where=where_filter,
        client=client,
        deduplicate_content=True,
    )
    if not matches and where_filter is not None:
        matches = query_qdrant_collection(
            target_collection,
            query_text=query,
            top_k=top_k,
            min_similarity=effective_threshold,
            where=None,
            client=client,
            deduplicate_content=True,
        )

    spec = COLLECTION_SPECS[target_collection]
    return {
        "query": query,
        "backend": "bge",
        "vector_store": "qdrant",
        "collection": target_collection,
        "embedding_model": spec.model_name,
        "embedding_dimension": spec.dimension,
        "min_similarity": effective_threshold,
        "matches": matches,
        "retrieved_context": [m["text"] for m in matches],
    }


def index_resume_chunks_to_qdrant(
    chunks: Sequence[Dict[str, Any]],
    candidate_name: str = "",
    email: str = "",
    domain: str = "",
    skills: Sequence[str] = (),
    filename: str = "resume.pdf",
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Embed and upsert validated resume chunks into the active Qdrant BGE resumes collection."""
    target_collection = get_bge_collection_key_map()["resumes"]
    if not chunks:
        return {"indexed": 0, "skipped": 0, "collection": target_collection, "vector_store": "qdrant"}

    records = build_resume_chunk_records(
        chunks=chunks,
        candidate_name=candidate_name,
        email=email,
        domain=domain,
        skills=skills,
        filename=filename,
    )
    stats = upsert_qdrant_records(
        target_collection,
        records,
        client=client,
        skip_existing=True,
    )
    return {
        "indexed": stats["inserted"],
        "skipped": stats["skipped"],
        "collection": target_collection,
        "collection_total": stats["total"],
        "embedding_dimension": COLLECTION_SPECS[target_collection].dimension,
        "vector_store": "qdrant",
    }


def recommend_jobs_hybrid_qdrant(
    raw_text: str,
    domain_name: str = "",
    detected_skills: Sequence[str] = (),
    company_skills: Sequence[str] = (),
    education: Optional[Sequence[Any]] = None,
    projects: Optional[Sequence[Any]] = None,
    experience: Optional[Sequence[Any]] = None,
    top_k: int = DEFAULT_JOB_TOP_K,
    min_similarity: Optional[float] = None,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Hybrid BGE Qdrant job matching + structured skill/domain scoring."""
    semantic_query = build_hybrid_job_query(
        raw_text=raw_text,
        domain_name=domain_name,
        detected_skills=detected_skills,
        company_skills=company_skills,
        education=education,
        projects=projects,
        experience=experience,
    )
    if not semantic_query:
        return {"backend": "bge", "vector_store": "qdrant", "matches": []}

    job_threshold = default_min_similarity("bge", "jobs") if min_similarity is None else float(min_similarity)
    retrieval = retrieve_rag_context_qdrant(
        query=semantic_query,
        collection_key="jobs",
        top_k=max(12, top_k * 3),
        min_similarity=job_threshold,
        client=client,
    )
    ranked = rank_hybrid_job_matches(
        matches=retrieval["matches"],
        domain_name=domain_name,
        detected_skills=detected_skills,
        company_skills=company_skills,
        top_k=top_k,
    )
    return {
        "backend": retrieval["backend"],
        "vector_store": "qdrant",
        "collection": retrieval["collection"],
        "embedding_model": retrieval["embedding_model"],
        "embedding_dimension": retrieval["embedding_dimension"],
        "matches": ranked,
    }


def get_qdrant_health(client: Optional[Any] = None) -> Dict[str, Any]:
    """Return non-mutating Qdrant Cloud collection counts, dimensions, and distance status."""
    url, api_key, location = _resolve_qdrant_credentials()
    endpoint = location or (_sanitize_qdrant_url(url) if url else None)
    configured = is_qdrant_configured() or client is not None
    active_collections = get_active_qdrant_collections()
    if not configured:
        return {
            "configured": False,
            "endpoint": endpoint,
            "connected": False,
            "collections": {cname: 0 for cname in active_collections},
            "details": {},
            "error": "QDRANT_URL or QDRANT_API_KEY not configured",
        }

    try:
        qclient = client or get_qdrant_client()
        counts: Dict[str, int] = {}
        details: Dict[str, Dict[str, Any]] = {}
        for cname in active_collections:
            if _with_qdrant_retry(lambda n=cname: qclient.collection_exists(n)):
                info = _with_qdrant_retry(lambda n=cname: qclient.get_collection(n))
                size, dist = _extract_vector_params(info)
                cnt = getattr(info, "points_count", None)
                if cnt is None:
                    cnt = getattr(_with_qdrant_retry(lambda n=cname: qclient.count(n, exact=True)), "count", 0)
                counts[cname] = int(cnt or 0)
                details[cname] = {"dimension": size, "distance": str(dist)}
            else:
                counts[cname] = 0
                details[cname] = {"dimension": None, "distance": None}

        return {
            "configured": True,
            "endpoint": endpoint,
            "connected": True,
            "collections": counts,
            "details": details,
            "error": None,
        }
    except Exception as exc:
        return {
            "configured": True,
            "endpoint": endpoint,
            "connected": False,
            "collections": {cname: -1 for cname in active_collections},
            "details": {},
            "error": str(exc),
        }
