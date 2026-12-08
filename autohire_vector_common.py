"""Shared backend-agnostic vector metadata, collection specs, deduplication, and job ranking helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from autohire_embeddings import (
    BGE_BASE_MODEL_NAME,
    BGE_DIMENSION,
    BGE_MODEL_NAME,
    BGE_SMALL_MODEL_NAME,
    CLOUDFLARE_BGE_BASE_MODEL_NAME,
    CLOUDFLARE_BGE_SMALL_MODEL_NAME,
    MINILM_DIMENSION,
    MINILM_MODEL_NAME,
    get_active_bge_model_name,
)

COLLECTION_MINILM_LEGACY = "autohire_minilm_v1"
COLLECTION_RAG_BGE = "autohire_rag_bge_base_v1"
COLLECTION_JOBS_BGE = "autohire_jobs_bge_base_v1"
COLLECTION_RESUMES_BGE = "autohire_resumes_bge_base_v1"

COLLECTION_RAG_BGE_SMALL = "autohire_rag_bge_small_v1"
COLLECTION_JOBS_BGE_SMALL = "autohire_jobs_bge_small_v1"
COLLECTION_RESUMES_BGE_SMALL = "autohire_resumes_bge_small_v1"

BGE_COLLECTION_KEY_MAP: Dict[str, str] = {
    "rag": COLLECTION_RAG_BGE,
    "jobs": COLLECTION_JOBS_BGE,
    "resumes": COLLECTION_RESUMES_BGE,
}
BGE_SMALL_COLLECTION_KEY_MAP: Dict[str, str] = {
    "rag": COLLECTION_RAG_BGE_SMALL,
    "jobs": COLLECTION_JOBS_BGE_SMALL,
    "resumes": COLLECTION_RESUMES_BGE_SMALL,
}


def get_bge_collection_key_map(model_name: Optional[str] = None) -> Dict[str, str]:
    """Return dedicated collection mapping matching the active BGE model without mixing dimensions."""
    target = (model_name or get_active_bge_model_name()).strip()
    if target in {BGE_SMALL_MODEL_NAME, CLOUDFLARE_BGE_SMALL_MODEL_NAME}:
        return dict(BGE_SMALL_COLLECTION_KEY_MAP)
    if target in {BGE_BASE_MODEL_NAME, CLOUDFLARE_BGE_BASE_MODEL_NAME}:
        return dict(BGE_COLLECTION_KEY_MAP)
    raise ValueError(
        f"No registered collection set for model '{target}'. "
        "Create dedicated versioned collections instead of mixing embeddings."
    )

DEFAULT_RAG_TOP_K = max(1, int(os.getenv("AUTOHIRE_RAG_TOP_K", "5")))
DEFAULT_BGE_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_RAG_MIN_SIMILARITY", "0.50"))
DEFAULT_MINILM_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_MINILM_MIN_SIMILARITY", "0.25"))
DEFAULT_JOB_TOP_K = max(1, int(os.getenv("AUTOHIRE_JOB_TOP_K", "6")))
DEFAULT_BGE_JOB_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_JOB_MIN_SIMILARITY", "0.48"))
DEFAULT_MINILM_JOB_MIN_SIMILARITY = float(os.getenv("AUTOHIRE_MINILM_JOB_MINILARITY", os.getenv("AUTOHIRE_MINILM_JOB_MIN_SIMILARITY", "0.22")))

VALID_VECTOR_STORES = {"chroma", "qdrant"}


def get_active_vector_store() -> str:
    """Return configured vector store ('chroma' by default, or opt-in 'qdrant')."""
    raw = (os.getenv("AUTOHIRE_VECTOR_STORE") or "chroma").strip().lower()
    if raw in VALID_VECTOR_STORES:
        return raw
    raise ValueError(f"Unsupported AUTOHIRE_VECTOR_STORE '{raw}'. Expected 'chroma' or 'qdrant'.")


def default_min_similarity(backend: str, collection_key: str = "rag") -> float:
    """Return benchmark-calibrated cosine similarity threshold for the selected model & task."""
    is_bge = (backend or "bge").lower() == "bge"
    if collection_key == "jobs":
        if is_bge:
            return float(os.getenv("AUTOHIRE_JOB_MIN_SIMILARITY", str(DEFAULT_BGE_JOB_MIN_SIMILARITY)))
        return float(
            os.getenv(
                "AUTOHIRE_MINILM_JOB_MIN_SIMILARITY",
                os.getenv("AUTOHIRE_MINILM_JOB_MINILARITY", str(DEFAULT_MINILM_JOB_MIN_SIMILARITY)),
            )
        )
    if is_bge:
        return float(os.getenv("AUTOHIRE_RAG_MIN_SIMILARITY", str(DEFAULT_BGE_MIN_SIMILARITY)))
    return float(os.getenv("AUTOHIRE_MINILM_MIN_SIMILARITY", str(DEFAULT_MINILM_MIN_SIMILARITY)))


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
        model_name=BGE_BASE_MODEL_NAME,
        dimension=768,
        backend="bge",
    ),
    COLLECTION_JOBS_BGE: CollectionSpec(
        name=COLLECTION_JOBS_BGE,
        model_name=BGE_BASE_MODEL_NAME,
        dimension=768,
        backend="bge",
    ),
    COLLECTION_RESUMES_BGE: CollectionSpec(
        name=COLLECTION_RESUMES_BGE,
        model_name=BGE_BASE_MODEL_NAME,
        dimension=768,
        backend="bge",
    ),
    COLLECTION_RAG_BGE_SMALL: CollectionSpec(
        name=COLLECTION_RAG_BGE_SMALL,
        model_name=BGE_SMALL_MODEL_NAME,
        dimension=384,
        backend="bge",
    ),
    COLLECTION_JOBS_BGE_SMALL: CollectionSpec(
        name=COLLECTION_JOBS_BGE_SMALL,
        model_name=BGE_SMALL_MODEL_NAME,
        dimension=384,
        backend="bge",
    ),
    COLLECTION_RESUMES_BGE_SMALL: CollectionSpec(
        name=COLLECTION_RESUMES_BGE_SMALL,
        model_name=BGE_SMALL_MODEL_NAME,
        dimension=384,
        backend="bge",
    ),
}


def sanitize_metadata(raw_meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Coerce arbitrary metadata into vector-store-safe scalar types without storing secrets."""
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
    if "category" in cleaned and cleaned["category"] and "category_lower" not in cleaned:
        cleaned["category_lower"] = str(cleaned["category"]).strip().lower()
    return cleaned


def content_sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:24]


def dedup_signature(text: str) -> str:
    return content_sha256(re.sub(r"\s+", " ", str(text or "").lower()).strip()[:260])


def validate_collection_vectors(collection_name: str, embeddings: Sequence[Sequence[float]]) -> None:
    spec = COLLECTION_SPECS[collection_name]
    for idx, vec in enumerate(embeddings):
        if len(vec) != spec.dimension:
            raise ValueError(
                f"Refused to mix vector dimensions in '{collection_name}': item {idx} has {len(vec)} dims, "
                f"expected {spec.dimension} ({spec.model_name})."
            )


def build_resume_chunk_records(
    chunks: Sequence[Dict[str, Any]],
    candidate_name: str = "",
    email: str = "",
    domain: str = "",
    skills: Sequence[str] = (),
    filename: str = "resume.pdf",
) -> List[Dict[str, Any]]:
    """Normalize resume text chunks into deduplicated vector records without sensitive fields."""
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
                    "category": domain or "General",
                    "category_lower": (domain or "general").strip().lower(),
                    "skills_csv": ", ".join(skills),
                    "filename": filename,
                },
            }
        )
    return records


def build_hybrid_job_query(
    raw_text: str,
    domain_name: str = "",
    detected_skills: Sequence[str] = (),
    company_skills: Sequence[str] = (),
    education: Optional[Sequence[Any]] = None,
    projects: Optional[Sequence[Any]] = None,
    experience: Optional[Sequence[Any]] = None,
) -> str:
    """Build structured + free-text semantic query string for BGE job recommendation."""
    cand_skills_norm = {str(s).strip().lower() for s in detected_skills if str(s).strip()}
    comp_skills_norm = {str(s).strip().lower() for s in company_skills if str(s).strip()}

    def _summarize_items(items: Optional[Sequence[Any]], limit: int = 3) -> str:
        if not items:
            return ""
        parts: List[str] = []
        for it in list(items)[:limit]:
            if isinstance(it, dict):
                vals = [
                    str(v)
                    for k, v in it.items()
                    if v and k not in {"confidence", "evidence"} and isinstance(v, (str, int))
                ]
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
    return "\n".join(p for p in query_parts if p).strip()


def rank_hybrid_job_matches(
    matches: Sequence[Dict[str, Any]],
    domain_name: str = "",
    detected_skills: Sequence[str] = (),
    company_skills: Sequence[str] = (),
    top_k: int = DEFAULT_JOB_TOP_K,
) -> List[Dict[str, Any]]:
    """Apply deterministic hybrid semantic + skill/domain scoring over vector search hits."""
    cand_skills_norm = {str(s).strip().lower() for s in detected_skills if str(s).strip()}
    comp_skills_norm = {str(s).strip().lower() for s in company_skills if str(s).strip()}

    ranked: List[Dict[str, Any]] = []
    seen_titles = set()
    for match in matches:
        meta = match.get("metadata") or {}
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
        domain_bonus = (
            0.12
            if (
                domain_name
                and domain_name.split("&")[0].strip().lower()
                in str(meta.get("domain") or meta.get("category") or "").lower()
            )
            else 0.0
        )

        sem_score = float(match["similarity"])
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
    return ranked[:top_k]
