"""Persistent ChromaDB vector store, RAG retrieval, and hybrid job matching for AutoHire AI."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# chromadb is imported lazily inside get_chroma_client() so Qdrant-only deployments never load ChromaDB.

from autohire_embeddings import (
    BGE_DIMENSION,
    BGE_MODEL_NAME,
    MINILM_DIMENSION,
    MINILM_MODEL_NAME,
    DEFAULT_BATCH_SIZE,
    embed_bge_documents,
    embed_bge_query,
    embed_minilm_documents,
    embed_minilm_query,
)
from autohire_vector_common import (
    BGE_COLLECTION_KEY_MAP,
    COLLECTION_JOBS_BGE,
    COLLECTION_JOBS_BGE_SMALL,
    COLLECTION_MINILM_LEGACY,
    COLLECTION_RAG_BGE,
    COLLECTION_RAG_BGE_SMALL,
    COLLECTION_RESUMES_BGE,
    COLLECTION_RESUMES_BGE_SMALL,
    COLLECTION_SPECS,
    CollectionSpec,
    DEFAULT_BGE_JOB_MIN_SIMILARITY,
    DEFAULT_BGE_MIN_SIMILARITY,
    DEFAULT_JOB_TOP_K,
    DEFAULT_MINILM_JOB_MIN_SIMILARITY,
    DEFAULT_MINILM_MIN_SIMILARITY,
    DEFAULT_RAG_TOP_K,
    build_hybrid_job_query,
    build_resume_chunk_records,
    content_sha256,
    dedup_signature,
    default_min_similarity,
    get_active_vector_store,
    get_bge_collection_key_map,
    rank_hybrid_job_matches,
    sanitize_metadata,
    validate_collection_vectors,
)

logger = logging.getLogger("autohire.chroma")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHROMA_DIR = Path(os.getenv("AUTOHIRE_CHROMA_DIR", str(BASE_DIR / "chroma_db")))

_CLIENT_LOCK = threading.RLock()
_CLIENTS: Dict[str, Any] = {}


def _resolve_dir(persist_dir: Optional[str | Path] = None) -> Path:
    raw = persist_dir if persist_dir is not None else os.getenv("AUTOHIRE_CHROMA_DIR", str(DEFAULT_CHROMA_DIR))
    path = Path(raw).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_chroma_client(persist_dir: Optional[str | Path] = None):
    """Return a cached chromadb.PersistentClient for the target directory."""
    resolved = str(_resolve_dir(persist_dir))
    if resolved in _CLIENTS:
        return _CLIENTS[resolved]
    with _CLIENT_LOCK:
        if resolved in _CLIENTS:
            return _CLIENTS[resolved]
        import chromadb

        client = chromadb.PersistentClient(path=resolved)
        _CLIENTS[resolved] = client
        return client


def _state_file(persist_dir: Optional[str | Path] = None) -> Path:
    return _resolve_dir(persist_dir) / "migration_state.json"


def read_migration_state(persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    path = _state_file(persist_dir)
    if not path.exists():
        return {"active_backend": "minilm", "verified": False, "bge_ready": False}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {"active_backend": "minilm", "verified": False}
    except Exception as exc:
        logger.warning("Could not read migration state file %s: %s", path, exc)
        return {"active_backend": "minilm", "verified": False}


def write_json_atomic(path: Path, data: Any) -> Path:
    """Write JSON atomically with Windows/OneDrive PermissionError fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    payload = json.dumps(data, indent=2)
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(payload)
    for delay in (0.05, 0.15, 0.3):
        try:
            os.replace(tmp_path, path)
            return path
        except PermissionError:
            time.sleep(delay)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(payload)
    try:
        if tmp_path.exists():
            tmp_path.unlink()
    except OSError:
        pass
    return path


def write_migration_state(state: Dict[str, Any], persist_dir: Optional[str | Path] = None) -> Path:
    return write_json_atomic(_state_file(persist_dir), state)


def get_active_vector_backend(persist_dir: Optional[str | Path] = None) -> str:
    """Return 'bge' or 'minilm'; defaults to 'minilm' until verified migration switches production."""
    env_override = (os.getenv("AUTOHIRE_VECTOR_BACKEND") or "").strip().lower()
    if env_override in {"bge", "minilm"}:
        return env_override
    if persist_dir is None and get_active_vector_store() == "qdrant":
        return "bge"
    state = read_migration_state(persist_dir)
    if state.get("active_backend") == "bge" and state.get("verified") is True:
        return "bge"
    return "minilm"


def switch_active_backend(target_backend: str, persist_dir: Optional[str | Path] = None, verified: bool = True) -> Dict[str, Any]:
    """Explicitly switch active production vector backend ('bge' or 'minilm' for rollback)."""
    target = (target_backend or "").strip().lower()
    if target not in {"bge", "minilm"}:
        raise ValueError("target_backend must be 'bge' or 'minilm'.")
    state = read_migration_state(persist_dir)
    state.update(
        {
            "active_backend": target,
            "verified": bool(verified) if target == "bge" else state.get("verified", False),
            "switched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_migration_state(state, persist_dir)
    logger.info("Switched active vector backend to '%s' in %s", target, _resolve_dir(persist_dir))
    return state


def get_or_create_collection(collection_name: str, persist_dir: Optional[str | Path] = None):
    """Open or create a collection configured with cosine HNSW space and strict model metadata."""
    spec = COLLECTION_SPECS.get(collection_name)
    if not spec:
        raise ValueError(f"Unknown ChromaDB collection '{collection_name}'.")
    client = get_chroma_client(persist_dir)
    collection = client.get_or_create_collection(
        name=spec.name,
        metadata={
            "hnsw:space": spec.space,
            "embedding_model": spec.model_name,
            "embedding_dimension": spec.dimension,
            "backend": spec.backend,
        },
    )
    meta = getattr(collection, "metadata", None) or {}
    existing_dim = meta.get("embedding_dimension")
    if existing_dim is not None and int(existing_dim) != spec.dimension:
        raise ValueError(
            f"Collection '{collection_name}' dimension mismatch: metadata has {existing_dim}, expected {spec.dimension}."
        )
    return collection


def _validate_collection_vectors(collection_name: str, embeddings: Sequence[Sequence[float]]) -> None:
    validate_collection_vectors(collection_name, embeddings)


def upsert_records_with_embeddings(
    collection_name: str,
    records: Sequence[Dict[str, Any]],
    persist_dir: Optional[str | Path] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    skip_existing: bool = True,
) -> Dict[str, int]:
    """
    Embed and insert records into a target Chroma collection in batches.
    Each record requires: {'id': str, 'text': str, 'metadata': dict}.
    Returns counts {'inserted': int, 'skipped': int, 'total': int}.
    """
    spec = COLLECTION_SPECS[collection_name]
    collection = get_or_create_collection(collection_name, persist_dir)
    embed_docs_fn = embed_bge_documents if spec.backend == "bge" else embed_minilm_documents

    # Deduplicate input list preserving first occurrence per ID
    seen_ids = set()
    unique_records: List[Dict[str, Any]] = []
    for rec in records:
        rid = str(rec.get("id") or "").strip()
        text = str(rec.get("text") or "").strip()
        if not rid or not text:
            continue
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        meta = sanitize_metadata(rec.get("metadata"))
        meta["content_hash"] = meta.get("content_hash") or content_sha256(text)
        meta["embedding_model"] = spec.model_name
        meta["embedding_dimension"] = spec.dimension
        unique_records.append({"id": rid, "text": text, "metadata": meta})

    inserted = 0
    skipped = 0
    bsize = max(1, int(batch_size or DEFAULT_BATCH_SIZE))

    for i in range(0, len(unique_records), bsize):
        batch = unique_records[i : i + bsize]
        batch_ids = [r["id"] for r in batch]

        to_process = batch
        if skip_existing:
            existing = collection.get(ids=batch_ids, include=["metadatas"])
            existing_map = {}
            for eid, emeta in zip(existing.get("ids") or [], existing.get("metadatas") or []):
                existing_map[eid] = emeta or {}
            to_process = []
            for rec in batch:
                prev_meta = existing_map.get(rec["id"])
                if prev_meta and prev_meta.get("content_hash") == rec["metadata"]["content_hash"]:
                    skipped += 1
                else:
                    to_process.append(rec)

        if not to_process:
            continue

        docs = [r["text"] for r in to_process]
        vectors = embed_docs_fn(docs, batch_size=bsize)
        _validate_collection_vectors(collection_name, vectors)

        collection.upsert(
            ids=[r["id"] for r in to_process],
            documents=docs,
            metadatas=[r["metadata"] for r in to_process],
            embeddings=vectors,
        )
        inserted += len(to_process)

    return {"inserted": inserted, "skipped": skipped, "total": collection.count()}


def query_collection(
    collection_name: str,
    query_text: str,
    top_k: int = DEFAULT_RAG_TOP_K,
    min_similarity: Optional[float] = None,
    where: Optional[Dict[str, Any]] = None,
    persist_dir: Optional[str | Path] = None,
    deduplicate_content: bool = True,
) -> List[Dict[str, Any]]:
    """Query a ChromaDB cosine collection using its matching embedding model and validate dimensions."""
    spec = COLLECTION_SPECS[collection_name]
    collection = get_or_create_collection(collection_name, persist_dir)
    total_count = collection.count()
    if total_count == 0:
        return []

    cleaned_query = (query_text or "").strip()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")

    query_fn = embed_bge_query if spec.backend == "bge" else embed_minilm_query
    q_vec = query_fn(cleaned_query)
    _validate_collection_vectors(collection_name, [q_vec])

    fetch_k = min(total_count, max(int(top_k) * 2 if deduplicate_content else int(top_k), int(top_k)))
    query_kwargs: Dict[str, Any] = {
        "query_embeddings": [q_vec],
        "n_results": fetch_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_kwargs["where"] = where

    try:
        raw = collection.query(**query_kwargs)
    except Exception as exc:
        if where:
            logger.warning("Metadata-filtered query failed on %s (%s); retrying unfiltered.", collection_name, exc)
            query_kwargs.pop("where", None)
            raw = collection.query(**query_kwargs)
        else:
            raise

    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    threshold = default_min_similarity(spec.backend, "rag") if min_similarity is None else float(min_similarity)
    seen_hashes = set()
    results: List[Dict[str, Any]] = []

    for doc_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
        similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
        if similarity < threshold:
            continue
        text_str = str(doc_text or "")
        if deduplicate_content:
            sig = dedup_signature(text_str)
            if sig in seen_hashes:
                continue
            seen_hashes.add(sig)
        results.append(
            {
                "id": doc_id,
                "text": text_str,
                "metadata": meta or {},
                "similarity": similarity,
                "distance": round(float(dist), 4),
                "embedding_model": spec.model_name,
                "embedding_dimension": spec.dimension,
            }
        )
        if len(results) >= int(top_k):
            break

    return results


def retrieve_rag_context(
    query: str,
    collection_key: str = "rag",
    top_k: int = DEFAULT_RAG_TOP_K,
    min_similarity: Optional[float] = None,
    category: Optional[str] = None,
    persist_dir: Optional[str | Path] = None,
    backend_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified RAG retrieval supporting automatic BGE production routing, opt-in Qdrant Cloud, or MiniLM rollback.
    collection_key: 'rag' | 'jobs' | 'resumes'
    """
    backend = (backend_override or get_active_vector_backend(persist_dir)).lower()
    if persist_dir is None and get_active_vector_store() == "qdrant" and backend == "bge":
        from autohire_qdrant import retrieve_rag_context_qdrant

        return retrieve_rag_context_qdrant(
            query=query,
            collection_key=collection_key,
            top_k=top_k,
            min_similarity=min_similarity,
            category=category,
        )

    key_map = get_bge_collection_key_map()
    if collection_key not in key_map:
        raise ValueError(f"Unsupported collection_key '{collection_key}'.")

    where_filter: Optional[Dict[str, Any]] = None
    if backend == "bge":
        target_collection = key_map[collection_key]
        if category and str(category).strip().lower() not in {"all", ""}:
            where_filter = {"category_lower": str(category).strip().lower()}
    else:
        target_collection = COLLECTION_MINILM_LEGACY
        if category and str(category).strip().lower() not in {"all", ""}:
            where_filter = {
                "$and": [
                    {"source_group": collection_key},
                    {"category_lower": str(category).strip().lower()},
                ]
            }
        else:
            where_filter = {"source_group": collection_key}

    effective_threshold = default_min_similarity(backend, collection_key) if min_similarity is None else float(min_similarity)
    matches = query_collection(
        target_collection,
        query_text=query,
        top_k=top_k,
        min_similarity=effective_threshold,
        where=where_filter,
        persist_dir=persist_dir,
        deduplicate_content=True,
    )
    # If strict category metadata returned nothing, fall back within the same collection unfiltered
    if not matches and category and str(category).strip().lower() not in {"all", ""}:
        fallback_where = None if backend == "bge" else {"source_group": collection_key}
        matches = query_collection(
            target_collection,
            query_text=query,
            top_k=top_k,
            min_similarity=effective_threshold,
            where=fallback_where,
            persist_dir=persist_dir,
            deduplicate_content=True,
        )

    spec = COLLECTION_SPECS[target_collection]
    return {
        "query": query,
        "backend": backend,
        "collection": target_collection,
        "embedding_model": spec.model_name,
        "embedding_dimension": spec.dimension,
        "min_similarity": effective_threshold,
        "matches": matches,
        "retrieved_context": [m["text"] for m in matches],
    }


def index_resume_chunks_to_chroma(
    chunks: Sequence[Dict[str, Any]],
    candidate_name: str = "",
    email: str = "",
    domain: str = "",
    skills: Sequence[str] = (),
    filename: str = "resume.pdf",
    persist_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Embed validated resume chunks into the active resume collection cleanly (Qdrant or Chroma)."""
    if not chunks:
        return {"indexed": 0, "skipped": 0, "collection": COLLECTION_RESUMES_BGE}

    backend = get_active_vector_backend(persist_dir)
    if persist_dir is None and get_active_vector_store() == "qdrant" and backend == "bge":
        from autohire_qdrant import index_resume_chunks_to_qdrant

        return index_resume_chunks_to_qdrant(
            chunks=chunks,
            candidate_name=candidate_name,
            email=email,
            domain=domain,
            skills=skills,
            filename=filename,
        )

    target_collection = get_bge_collection_key_map()["resumes"] if backend == "bge" else COLLECTION_MINILM_LEGACY
    records = build_resume_chunk_records(
        chunks=chunks,
        candidate_name=candidate_name,
        email=email,
        domain=domain,
        skills=skills,
        filename=filename,
    )

    stats = upsert_records_with_embeddings(
        target_collection,
        records,
        persist_dir=persist_dir,
        skip_existing=True,
    )
    return {
        "indexed": stats["inserted"],
        "skipped": stats["skipped"],
        "collection": target_collection,
        "collection_total": stats["total"],
        "embedding_dimension": COLLECTION_SPECS[target_collection].dimension,
    }


def recommend_jobs_hybrid(
    raw_text: str,
    domain_name: str = "",
    detected_skills: Sequence[str] = (),
    company_skills: Sequence[str] = (),
    education: Optional[Sequence[Any]] = None,
    projects: Optional[Sequence[Any]] = None,
    experience: Optional[Sequence[Any]] = None,
    top_k: int = DEFAULT_JOB_TOP_K,
    min_similarity: Optional[float] = None,
    persist_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Combine structured candidate profile evidence (skills, education, projects, experience, domain)
    with BGE semantic similarity over autohire_jobs_bge_base_v1 (Qdrant Cloud or persistent ChromaDB).
    """
    backend = get_active_vector_backend(persist_dir)
    if persist_dir is None and get_active_vector_store() == "qdrant" and backend == "bge":
        from autohire_qdrant import recommend_jobs_hybrid_qdrant

        return recommend_jobs_hybrid_qdrant(
            raw_text=raw_text,
            domain_name=domain_name,
            detected_skills=detected_skills,
            company_skills=company_skills,
            education=education,
            projects=projects,
            experience=experience,
            top_k=top_k,
            min_similarity=min_similarity,
        )

    job_threshold = default_min_similarity(backend, "jobs") if min_similarity is None else float(min_similarity)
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
        return {"backend": get_active_vector_backend(persist_dir), "matches": []}

    retrieval = retrieve_rag_context(
        query=semantic_query,
        collection_key="jobs",
        top_k=max(12, top_k * 3),
        min_similarity=job_threshold,
        persist_dir=persist_dir,
        backend_override=backend,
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
        "collection": retrieval["collection"],
        "embedding_model": retrieval["embedding_model"],
        "embedding_dimension": retrieval["embedding_dimension"],
        "matches": ranked,
    }


def get_chroma_health(persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Return non-mutating ChromaDB collection counts and active backend state."""
    path = _resolve_dir(persist_dir)
    state = read_migration_state(path)
    counts: Dict[str, int] = {cname: 0 for cname in COLLECTION_SPECS}
    try:
        client = get_chroma_client(path)
        existing_names = {c.name for c in client.list_collections()}
        for cname in COLLECTION_SPECS:
            if cname in existing_names:
                try:
                    counts[cname] = client.get_collection(name=cname).count()
                except Exception:
                    counts[cname] = -1
    except ImportError:
        return {
            "installed": False,
            "persist_dir": str(path),
            "active_backend": get_active_vector_backend(path),
            "migration_state": state,
            "collections": counts,
        }
    return {
        "persist_dir": str(path),
        "active_backend": get_active_vector_backend(path),
        "migration_state": state,
        "collections": counts,
    }
