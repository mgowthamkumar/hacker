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

import chromadb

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

logger = logging.getLogger("autohire.chroma")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHROMA_DIR = Path(os.getenv("AUTOHIRE_CHROMA_DIR", str(BASE_DIR / "chroma_db")))

COLLECTION_MINILM_LEGACY = "autohire_minilm_v1"
COLLECTION_RAG_BGE = "autohire_rag_bge_base_v1"
COLLECTION_JOBS_BGE = "autohire_jobs_bge_base_v1"
COLLECTION_RESUMES_BGE = "autohire_resumes_bge_base_v1"

DEFAULT_RAG_TOP_K = max(1, int(os.getenv("AUTOHIRE_RAG_TOP_K", "5")))
DEFAULT_BGE_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_RAG_MIN_SIMILARITY", "0.50"))
DEFAULT_MINILM_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_MINILM_MIN_SIMILARITY", "0.25"))
DEFAULT_JOB_TOP_K = max(1, int(os.getenv("AUTOHIRE_JOB_TOP_K", "6")))
DEFAULT_BGE_JOB_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_JOB_MIN_SIMILARITY", "0.48"))
DEFAULT_MINILM_JOB_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_MINILM_JOB_MIN_SIMILARITY", "0.22"))


def default_min_similarity(backend: str, collection_key: str = "rag") -> float:
    """Return benchmark-calibrated cosine similarity threshold for the selected model & task."""
    is_bge = (backend or "bge").lower() == "bge"
    if collection_key == "jobs":
        return DEFAULT_BGE_JOB_MIN_SIMILARITY if is_bge else DEFAULT_MINILM_JOB_MIN_SIMILARITY
    return DEFAULT_BGE_MIN_SIMILARITY if is_bge else DEFAULT_MINILM_MIN_SIMILARITY


@dataclass(frozen=True)
class CollectionSpec:
    name: str
    model_name: str
    dimension: int
    backend: str
    space: str = "cosine"


COLLECTION_SPECS: Dict[str, CollectionSpec] = {
    COLLECTION_MINILM_LEGACY: CollectionSpec(
        name=COLLECTION_MINILM_LEGACY,
        model_name=MINILM_MODEL_NAME,
        dimension=MINILM_DIMENSION,
        backend="minilm",
    ),
    COLLECTION_RAG_BGE: CollectionSpec(
        name=COLLECTION_RAG_BGE,
        model_name=BGE_MODEL_NAME,
        dimension=BGE_DIMENSION,
        backend="bge",
    ),
    COLLECTION_JOBS_BGE: CollectionSpec(
        name=COLLECTION_JOBS_BGE,
        model_name=BGE_MODEL_NAME,
        dimension=BGE_DIMENSION,
        backend="bge",
    ),
    COLLECTION_RESUMES_BGE: CollectionSpec(
        name=COLLECTION_RESUMES_BGE,
        model_name=BGE_MODEL_NAME,
        dimension=BGE_DIMENSION,
        backend="bge",
    ),
}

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
    spec = COLLECTION_SPECS[collection_name]
    for idx, vec in enumerate(embeddings):
        if len(vec) != spec.dimension:
            raise ValueError(
                f"Refused to mix vector dimensions in '{collection_name}': item {idx} has {len(vec)} dims, "
                f"expected {spec.dimension} ({spec.model_name})."
            )


def sanitize_metadata(raw_meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Coerce arbitrary metadata into ChromaDB-safe scalar types without storing secrets."""
    forbidden_keys = {"password", "passwordhash", "passwordsalt", "token", "secret", "otp"}
    cleaned: Dict[str, Any] = {}
    for key, val in (raw_meta or {}).items():
        if not key or str(key).lower() in forbidden_keys:
            continue
        k = str(key)
        if val is None or isinstance(val, (str, int, float, bool)):
            cleaned[k] = val
        elif isinstance(val, (list, tuple, set)):
            cleaned[k] = ", ".join(str(x) for x in val if x is not None)[:1000]
        elif isinstance(val, dict):
            cleaned[k] = json.dumps(val, ensure_ascii=False)[:1000]
        else:
            cleaned[k] = str(val)[:1000]
    return cleaned


def content_sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:24]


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
            sig = content_sha256(re.sub(r"\s+", " ", text_str.lower()).strip()[:260])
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
    Unified RAG retrieval supporting automatic BGE production routing or MiniLM rollback.
    collection_key: 'rag' | 'jobs' | 'resumes'
    """
    backend = (backend_override or get_active_vector_backend(persist_dir)).lower()
    key_map = {
        "rag": COLLECTION_RAG_BGE,
        "jobs": COLLECTION_JOBS_BGE,
        "resumes": COLLECTION_RESUMES_BGE,
    }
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
    """Embed validated resume chunks into the active resume ChromaDB collection cleanly."""
    if not chunks:
        return {"indexed": 0, "skipped": 0, "collection": COLLECTION_RESUMES_BGE}

    backend = get_active_vector_backend(persist_dir)
    target_collection = COLLECTION_RESUMES_BGE if backend == "bge" else COLLECTION_MINILM_LEGACY
    owner_key = (email or candidate_name or filename or "candidate").strip().lower()
    records: List[Dict[str, Any]] = []
    for chunk in chunks:
        content = str(chunk.get("content") or chunk.get("text") or "").strip()
        if not content:
            continue
        cid = chunk.get("chunk_id") or f"chunk_{content_sha256(content)[:8]}"
        doc_id = f"resume::{content_sha256(owner_key)[:10]}::{cid}"
        records.append(
            {
                "id": doc_id,
                "text": content,
                "metadata": {
                    "source_group": "resumes",
                    "type": "resume_chunk",
                    "candidate": candidate_name or "Candidate",
                    "email": (email or "").strip().lower(),
                    "domain": domain or "",
                    "skills_csv": ", ".join(skills),
                    "filename": filename,
                },
            }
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
    with BGE semantic similarity over autohire_jobs_bge_base_v1 (or rollback collection).
    """
    backend = get_active_vector_backend(persist_dir)
    job_threshold = default_min_similarity(backend, "jobs") if min_similarity is None else float(min_similarity)
    cand_skills_norm = {str(s).strip().lower() for s in detected_skills if str(s).strip()}
    comp_skills_norm = {str(s).strip().lower() for s in company_skills if str(s).strip()}

    def _summarize_items(items: Optional[Sequence[Any]], limit: int = 3) -> str:
        if not items:
            return ""
        parts: List[str] = []
        for it in list(items)[:limit]:
            if isinstance(it, dict):
                vals = [str(v) for k, v in it.items() if v and k not in {"confidence", "evidence"} and isinstance(v, (str, int))]
                if vals:
                    parts.append(" ".join(vals[:4]))
            elif it:
                parts.append(str(it))
        return "; ".join(parts)

    edu_text = _summarize_items(education, 2)
    proj_text = _summarize_items(projects, 3)
    exp_text = _summarize_items(experience, 3)

    query_parts = [
        f"Domain: {domain_name}" if domain_name else "",
        f"Technical Skills: {', '.join(sorted(cand_skills_norm))}" if cand_skills_norm else "",
        f"Target Skills: {', '.join(sorted(comp_skills_norm))}" if comp_skills_norm else "",
        f"Education: {edu_text}" if edu_text else "",
        f"Projects: {proj_text}" if proj_text else "",
        f"Experience: {exp_text}" if exp_text else "",
        f"Resume Summary: {(raw_text or '').strip()[:900]}" if (raw_text or "").strip() else "",
    ]
    semantic_query = "\n".join(p for p in query_parts if p).strip()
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

    ranked: List[Dict[str, Any]] = []
    seen_titles = set()
    for match in retrieval["matches"]:
        meta = match["metadata"]
        title = str(meta.get("title") or "").strip()
        company = str(meta.get("company") or meta.get("organization") or "").strip()
        dedup_key = f"{title.lower()}::{company.lower()}"
        if not title or dedup_key in seen_titles:
            continue
        seen_titles.add(dedup_key)

        req_skills_raw = [
            s.strip().lower()
            for s in str(meta.get("skills_csv") or "").split(",")
            if s.strip()
        ]
        req_set = set(req_skills_raw)
        matched = sorted(cand_skills_norm & req_set)
        target_matched = sorted(comp_skills_norm & req_set)
        missing = sorted(req_set - cand_skills_norm)

        skill_ratio = (len(matched) / len(req_set)) if req_set else 0.0
        target_bonus = min(0.15, len(target_matched) * 0.05)
        domain_bonus = 0.12 if (domain_name and domain_name.split("&")[0].strip().lower() in str(meta.get("domain") or meta.get("category") or "").lower()) else 0.0

        sem_score = float(match["similarity"])
        # Guardrail: prevent pure semantic score without any skill or domain signal from ranking high
        has_structured_anchor = bool(matched or target_matched or domain_bonus > 0)
        if req_set and not has_structured_anchor and sem_score < 0.68:
            continue

        hybrid_score_float = min(
            1.0,
            (sem_score * 0.55) + (skill_ratio * 0.35) + target_bonus + domain_bonus,
        )
        match_score = int(round(hybrid_score_float * 100))

        reason_bits = [f"Semantic relevance {round(sem_score * 100)}%"]
        if matched:
            reason_bits.append(f"Matched skills: {', '.join(matched[:4])}")
        if missing:
            reason_bits.append(f"Key gaps: {', '.join(missing[:3])}")

        ranked.append(
            {
                "id": match["id"],
                "title": title,
                "company": company or "Employer",
                "category": meta.get("category") or "General",
                "type": meta.get("type") or "job",
                "location": meta.get("location") or "Remote",
                "apply_url": meta.get("apply_url") or "",
                "match_score": match_score,
                "semantic_score": round(sem_score * 100, 1),
                "skill_match_score": round(skill_ratio * 100, 1),
                "matched_skills": matched,
                "missing_skills": missing[:4],
                "reason": " | ".join(reason_bits),
            }
        )

    ranked.sort(key=lambda item: (-item["match_score"], -item["semantic_score"], item["title"]))
    return {
        "backend": retrieval["backend"],
        "collection": retrieval["collection"],
        "embedding_model": retrieval["embedding_model"],
        "embedding_dimension": retrieval["embedding_dimension"],
        "matches": ranked[:top_k],
    }


def get_chroma_health(persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Return non-mutating ChromaDB collection counts and active backend state."""
    path = _resolve_dir(persist_dir)
    state = read_migration_state(path)
    counts: Dict[str, int] = {}
    client = get_chroma_client(path)
    existing_names = {c.name for c in client.list_collections()}
    for cname in COLLECTION_SPECS:
        if cname in existing_names:
            try:
                counts[cname] = client.get_collection(name=cname).count()
            except Exception:
                counts[cname] = -1
        else:
            counts[cname] = 0
    return {
        "persist_dir": str(path),
        "active_backend": get_active_vector_backend(path),
        "migration_state": state,
        "collections": counts,
    }
