"""Non-destructive ChromaDB (BGE 768-d / 384-d) -> Qdrant Cloud migration and validation tool."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

from autohire_chroma import _resolve_dir, get_chroma_client, write_json_atomic
from autohire_embeddings import (
    BGE_BASE_MODEL_NAME,
    BGE_SMALL_MODEL_NAME,
    CLOUDFLARE_BGE_BASE_MODEL_NAME,
    CLOUDFLARE_BGE_SMALL_MODEL_NAME,
    embed_bge_documents,
    get_active_bge_dimension,
    get_active_bge_model_name,
    get_embedding_provider,
)
from autohire_qdrant import (
    QDRANT_BGE_COLLECTIONS,
    QDRANT_BGE_SMALL_COLLECTIONS,
    doc_id_to_point_id,
    ensure_qdrant_collection,
    get_qdrant_client,
    upsert_qdrant_records,
)
from autohire_vector_common import (
    BGE_COLLECTION_KEY_MAP,
    BGE_SMALL_COLLECTION_KEY_MAP,
    COLLECTION_SPECS,
)

load_dotenv()

logger = logging.getLogger("autohire.qdrant_migration")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

FORBIDDEN_METADATA_KEYS = {"password", "passwordhash", "passwordsalt", "token", "secret", "otp"}

_MODEL_ALIASES: Dict[str, str] = {
    BGE_BASE_MODEL_NAME.lower(): BGE_BASE_MODEL_NAME,
    CLOUDFLARE_BGE_BASE_MODEL_NAME.lower(): BGE_BASE_MODEL_NAME,
    "bge-base": BGE_BASE_MODEL_NAME,
    "bge_base": BGE_BASE_MODEL_NAME,
    BGE_SMALL_MODEL_NAME.lower(): BGE_SMALL_MODEL_NAME,
    CLOUDFLARE_BGE_SMALL_MODEL_NAME.lower(): BGE_SMALL_MODEL_NAME,
    "bge-small": BGE_SMALL_MODEL_NAME,
    "bge_small": BGE_SMALL_MODEL_NAME,
    "cf-bge-small": BGE_SMALL_MODEL_NAME,
}

_BASE_TO_SMALL_MAP: Dict[str, str] = {
    BGE_COLLECTION_KEY_MAP[k]: BGE_SMALL_COLLECTION_KEY_MAP[k] for k in BGE_COLLECTION_KEY_MAP
}
_SMALL_TO_BASE_MAP: Dict[str, str] = {v: k for k, v in _BASE_TO_SMALL_MAP.items()}


def normalize_target_model(target_model: Optional[str] = None) -> str:
    """Resolve and validate the canonical target BGE model name."""
    raw = (target_model or get_active_bge_model_name() or BGE_BASE_MODEL_NAME).strip()
    canonical = _MODEL_ALIASES.get(raw.lower())
    if not canonical:
        raise ValueError(
            f"Unsupported target BGE model '{raw}'. Allowed: '{BGE_BASE_MODEL_NAME}', '{BGE_SMALL_MODEL_NAME}'."
        )
    return canonical


def _target_collections_for_model(
    target_model: str,
    collections: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Map requested collections or logical keys ('rag', 'jobs', 'resumes') to target Qdrant collection names."""
    key_map = BGE_SMALL_COLLECTION_KEY_MAP if target_model == BGE_SMALL_MODEL_NAME else BGE_COLLECTION_KEY_MAP
    allowed = tuple(key_map.values())
    if not collections:
        return allowed

    resolved: List[str] = []
    for item in collections:
        token = str(item or "").strip()
        if token in key_map:
            cname = key_map[token]
        elif token in allowed:
            cname = token
        elif target_model == BGE_SMALL_MODEL_NAME and token in _BASE_TO_SMALL_MAP:
            cname = _BASE_TO_SMALL_MAP[token]
        elif target_model == BGE_BASE_MODEL_NAME and token in _SMALL_TO_BASE_MAP:
            cname = _SMALL_TO_BASE_MAP[token]
        else:
            raise ValueError(f"Invalid target collection '{token}' for model '{target_model}'; allowed: {allowed}")
        if cname not in resolved:
            resolved.append(cname)
    return tuple(resolved)


def _checkpoint_path(persist_dir: Optional[str | Path] = None) -> Path:
    return _resolve_dir(persist_dir) / "qdrant_migration_checkpoint.json"


def _load_checkpoint(persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    path = _checkpoint_path(persist_dir)
    if not path.exists():
        return {"collections": {}, "targets": {}}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, dict):
                data.setdefault("collections", {})
                data.setdefault("targets", {})
                return data
    except Exception as exc:
        logger.warning("Could not read Qdrant checkpoint %s: %s", path, exc)
    return {"collections": {}, "targets": {}}


def _save_checkpoint(checkpoint: Dict[str, Any], persist_dir: Optional[str | Path] = None) -> None:
    write_json_atomic(_checkpoint_path(persist_dir), checkpoint)


def _get_target_checkpoint_bucket(checkpoint: Dict[str, Any], target_model: str) -> Dict[str, Any]:
    """Keep legacy top-level 'collections' for bge-base and isolate 'targets.bge_small' for bge-small."""
    if target_model == BGE_SMALL_MODEL_NAME:
        targets = checkpoint.setdefault("targets", {})
        bucket = targets.setdefault("bge_small", {"target_model": target_model, "collections": {}})
        return bucket.setdefault("collections", {})
    return checkpoint.setdefault("collections", {})


def read_chroma_bge_records(
    collection_name: str,
    persist_dir: Optional[str | Path] = None,
    read_batch_size: int = 200,
    include_embeddings: bool = True,
) -> List[Dict[str, Any]]:
    """Read existing BGE records from persistent ChromaDB without mutating Chroma."""
    spec = COLLECTION_SPECS.get(collection_name)
    if not spec or spec.backend != "bge":
        raise ValueError(f"Refused non-BGE collection '{collection_name}'; legacy 384-d MiniLM must stay local.")

    chroma_client = get_chroma_client(persist_dir)
    existing = {c.name for c in chroma_client.list_collections()}
    if collection_name not in existing:
        return []

    col = chroma_client.get_collection(name=collection_name)
    total = col.count()
    records: List[Dict[str, Any]] = []
    step = max(1, int(read_batch_size or 200))
    include_fields = ["documents", "metadatas", "embeddings"] if include_embeddings else ["documents", "metadatas"]

    for offset in range(0, total, step):
        chunk = None
        for attempt in range(2):
            try:
                chunk = col.get(
                    limit=step,
                    offset=offset,
                    include=include_fields,
                )
                break
            except Exception as get_exc:
                if attempt == 0 and "hnsw segment reader" in str(get_exc).lower():
                    time.sleep(0.1)
                    col = get_chroma_client(persist_dir).get_collection(name=collection_name)
                    continue
                raise
        assert chunk is not None
        ids = chunk.get("ids") or []
        docs = chunk.get("documents") or []
        metas = chunk.get("metadatas") or []
        embs = chunk.get("embeddings") if include_embeddings else []
        if embs is None:
            embs = []

        for idx, doc_id in enumerate(ids):
            text = str(docs[idx] or "").strip() if idx < len(docs) else ""
            if not text:
                continue
            meta = dict(metas[idx] or {}) if idx < len(metas) and metas[idx] is not None else {}
            vec = None
            if include_embeddings and idx < len(embs) and embs[idx] is not None:
                vec = [float(x) for x in embs[idx]]
                if len(vec) != spec.dimension:
                    raise ValueError(
                        f"Source ChromaDB record '{collection_name}:{doc_id}' has dim {len(vec)}, expected {spec.dimension}."
                    )
            records.append(
                {
                    "id": str(doc_id),
                    "text": text,
                    "metadata": meta,
                    "embedding": vec,
                }
            )

    return records


def _load_catalog_fallback_records(target_cname: str) -> List[Dict[str, Any]]:
    """Build catalog/KB seed records from migrate_chroma_bge when Chroma source collections are absent."""
    from migrate_chroma_bge import (
        build_job_records,
        build_rag_knowledge_records,
        build_resume_profile_records,
    )

    if target_cname in (BGE_COLLECTION_KEY_MAP["rag"], BGE_SMALL_COLLECTION_KEY_MAP["rag"]):
        raw = build_rag_knowledge_records()
    elif target_cname in (BGE_COLLECTION_KEY_MAP["jobs"], BGE_SMALL_COLLECTION_KEY_MAP["jobs"]):
        raw = build_job_records()
    else:
        raw = build_resume_profile_records()
    return [
        {
            "id": str(r["id"]),
            "text": str(r["text"]),
            "metadata": dict(r.get("metadata") or {}),
            "embedding": None,
        }
        for r in raw
        if str(r.get("text") or "").strip()
    ]


def _read_source_records_for_target(
    target_cname: str,
    target_model: str,
    persist_dir: Optional[str | Path] = None,
    from_catalog: bool = False,
) -> Tuple[str, List[Dict[str, Any]], bool]:
    """
    Resolve source records for target Qdrant collection.
    For BGE Small (384-d), read native 384-d Chroma if populated; otherwise read 768-d Chroma BGE Base
    texts/metadata with stale 768-d vectors stripped so they are cleanly re-embedded at 384-d.
    Returns (source_collection_name, records, needs_reembed).
    """
    native = read_chroma_bge_records(target_cname, persist_dir=persist_dir, include_embeddings=True)
    if native or target_model == BGE_BASE_MODEL_NAME:
        return target_cname, native, False

    base_cname = _SMALL_TO_BASE_MAP.get(target_cname)
    if base_cname:
        base_records = read_chroma_bge_records(base_cname, persist_dir=persist_dir, include_embeddings=False)
        if base_records:
            stripped = [
                {
                    "id": rec["id"],
                    "text": rec["text"],
                    "metadata": {
                        **{k: v for k, v in dict(rec["metadata"]).items() if k != "embedding_dim"},
                        "embedding_model": target_model,
                    },
                    "embedding": None,
                }
                for rec in base_records
            ]
            return base_cname, stripped, True

    if from_catalog:
        return "catalog_seed", _load_catalog_fallback_records(target_cname), True

    return target_cname, [], False


def _filter_missing_in_qdrant(
    qclient: Any,
    target_cname: str,
    batch: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split a batch into (missing_records, existing_records) before calling remote HF inference."""
    point_ids = [doc_id_to_point_id(target_cname, rec["id"]) for rec in batch]
    try:
        existing_pts = qclient.retrieve(
            collection_name=target_cname,
            ids=point_ids,
            with_payload=False,
            with_vectors=False,
        )
        existing_ids = {str(pt.id) for pt in (existing_pts or [])}
    except Exception:
        existing_ids = set()

    missing: List[Dict[str, Any]] = []
    present: List[Dict[str, Any]] = []
    for rec, pid in zip(batch, point_ids):
        if pid in existing_ids:
            present.append(rec)
        else:
            missing.append(rec)
    return missing, present


def migrate_chroma_to_qdrant(
    persist_dir: Optional[str | Path] = None,
    qdrant_client: Optional[Any] = None,
    collections: Optional[Sequence[str]] = None,
    batch_size: int = 32,
    reset_checkpoint: bool = False,
    dry_run: bool = False,
    target_model: Optional[str] = None,
    from_catalog: bool = False,
    provider: Optional[str] = None,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Non-destructively migrate BGE collections from persistent ChromaDB into Qdrant Cloud.
    - When target_model='BAAI/bge-base-en-v1.5': preserves 768-d vectors in *_bge_base_v1.
    - When target_model='BAAI/bge-small-en-v1.5' or '@cf/baai/bge-small-en-v1.5': targets dedicated 384-d
      *_bge_small_v1 collections, strips stale 768-d vectors, and re-embeds cleanly via active provider.
    """
    t0 = time.perf_counter()
    active_provider = get_embedding_provider()
    if provider is not None and active_provider != provider.strip().lower():
        raise ValueError(
            f"Requested migration provider '{provider}', but active AUTOHIRE_EMBEDDING_PROVIDER is '{active_provider}'. "
            "Set matching AUTOHIRE_EMBEDDING_PROVIDER explicitly instead of switching silently."
        )
    canonical_model = normalize_target_model(target_model)
    targets = _target_collections_for_model(canonical_model, collections)
    expected_dim = COLLECTION_SPECS[targets[0]].dimension

    checkpoint = {"collections": {}, "targets": {}} if reset_checkpoint else _load_checkpoint(persist_dir)
    bucket = _get_target_checkpoint_bucket(checkpoint, canonical_model)
    qclient = None if dry_run else (qdrant_client or get_qdrant_client())
    summary: Dict[str, Any] = {}
    bsize = max(1, min(int(batch_size or 32), 32))

    for cname in targets:
        source_cname, records, needs_reembed = _read_source_records_for_target(
            cname,
            canonical_model,
            persist_dir=persist_dir,
            from_catalog=from_catalog,
        )
        col_ckpt = bucket.setdefault(cname, {"completed_ids": [], "completed": False})
        done_ids = set(col_ckpt.get("completed_ids") or [])
        pending = [r for r in records if r["id"] not in done_ids]

        if dry_run:
            summary[cname] = {
                "source_collection": source_cname,
                "provider": active_provider,
                "target_model": canonical_model,
                "active_embedding_model": get_active_bge_model_name(),
                "target_dimension": expected_dim,
                "reembed_required": needs_reembed,
                "source_count": len(records),
                "pending_count": len(pending),
                "dry_run": True,
            }
            continue

        active_model = get_active_bge_model_name()
        active_canonical = _MODEL_ALIASES.get(active_model.lower())
        if any(r.get("embedding") is None for r in pending):
            active_dim = get_active_bge_dimension()
            if active_canonical != canonical_model or active_dim != expected_dim:
                raise ValueError(
                    f"Target migration model is '{canonical_model}' ({expected_dim}-d), but active embedder "
                    f"'{active_provider}' is configured as '{active_model}' ({active_dim}-d). Configure matching model env before re-embedding."
                )

        if qclient.collection_exists(cname):
            existing_cnt = int(getattr(qclient.count(collection_name=cname, exact=True), "count", 0) or 0)
            recorded_provider = col_ckpt.get("provider")
            if existing_cnt > 0 and not allow_overwrite:
                if recorded_provider and recorded_provider != active_provider:
                    raise ValueError(
                        f"Refused to mix/overwrite existing Qdrant collection '{cname}' ({existing_cnt} points from "
                        f"provider '{recorded_provider}') using '{active_provider}'. Pass --allow-overwrite to proceed."
                    )
                if reset_checkpoint:
                    raise ValueError(
                        f"Refused --reset-checkpoint against non-empty Qdrant collection '{cname}' ({existing_cnt} points) "
                        "without --allow-overwrite."
                    )

        ensure_qdrant_collection(cname, client=qclient)
        inserted = 0
        skipped = 0
        total_remote = 0

        for start in range(0, len(pending), bsize):
            batch = pending[start : start + bsize]
            missing_records, existing_records = _filter_missing_in_qdrant(qclient, cname, batch)
            skipped += len(existing_records)

            if missing_records:
                embed_targets = [r for r in missing_records if r.get("embedding") is None]
                if embed_targets:
                    vectors = embed_bge_documents([r["text"] for r in embed_targets], batch_size=bsize)
                    if len(vectors) != len(embed_targets):
                        raise RuntimeError(
                            f"Expected {len(embed_targets)} embeddings for {cname}, got {len(vectors)}."
                        )
                    for rec, vec in zip(embed_targets, vectors):
                        if len(vec) != expected_dim:
                            raise ValueError(
                                f"Refused {len(vec)}-d vector for {expected_dim}-d collection '{cname}'."
                            )
                        rec["embedding"] = vec

                res = upsert_qdrant_records(
                    cname,
                    missing_records,
                    client=qclient,
                    batch_size=bsize,
                    skip_existing=True,
                )
                inserted += res["inserted"]
                skipped += res["skipped"]
                total_remote = res["total"]

            done_ids.update(r["id"] for r in batch)
            col_ckpt["completed_ids"] = sorted(done_ids)
            col_ckpt["provider"] = active_provider
            col_ckpt["target_model"] = canonical_model
            col_ckpt["embedding_model"] = active_model
            col_ckpt["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _save_checkpoint(checkpoint, persist_dir=persist_dir)

        if len(pending) == 0 or total_remote == 0:
            cnt = qclient.count(collection_name=cname, exact=True)
            total_remote = int(getattr(cnt, "count", 0) or 0)

        col_ckpt["completed"] = True
        col_ckpt["provider"] = active_provider
        col_ckpt["embedding_model"] = active_model
        _save_checkpoint(checkpoint, persist_dir=persist_dir)

        summary[cname] = {
            "source_collection": source_cname,
            "provider": active_provider,
            "target_model": canonical_model,
            "embedding_model": active_model,
            "target_dimension": expected_dim,
            "reembedded": needs_reembed,
            "source_count": len(records),
            "inserted": inserted,
            "skipped": skipped,
            "qdrant_total": total_remote,
        }

    validation = (
        {"valid": True, "dry_run": True, "errors": [], "collections": summary}
        if dry_run
        else validate_qdrant_migration(
            persist_dir=persist_dir,
            qdrant_client=qclient,
            collections=targets,
            target_model=canonical_model,
            from_catalog=from_catalog,
        )
    )
    return {
        "success": validation["valid"],
        "dry_run": dry_run,
        "target_model": canonical_model,
        "target_dimension": expected_dim,
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "collections": summary,
        "validation": validation,
    }


def validate_qdrant_migration(
    persist_dir: Optional[str | Path] = None,
    qdrant_client: Optional[Any] = None,
    collections: Optional[Sequence[str]] = None,
    sample_limit: int = 25,
    target_model: Optional[str] = None,
    from_catalog: bool = False,
) -> Dict[str, Any]:
    """Verify Qdrant collection counts, target cosine dimension, ID preservation, norm/parity, and secret hygiene."""
    from qdrant_client import models

    if target_model:
        canonical_model = normalize_target_model(target_model)
    elif collections and all(c in QDRANT_BGE_SMALL_COLLECTIONS for c in collections):
        canonical_model = BGE_SMALL_MODEL_NAME
    elif collections and all(c in QDRANT_BGE_COLLECTIONS for c in collections):
        canonical_model = BGE_BASE_MODEL_NAME
    else:
        canonical_model = BGE_BASE_MODEL_NAME if collections is None else normalize_target_model(target_model)

    targets = _target_collections_for_model(canonical_model, collections)
    qclient = qdrant_client or get_qdrant_client()
    errors: List[str] = []
    details: Dict[str, Any] = {}

    for cname in targets:
        target_spec = COLLECTION_SPECS[cname]
        source_cname, source_records, _ = _read_source_records_for_target(
            cname,
            canonical_model,
            persist_dir=persist_dir,
            from_catalog=from_catalog,
        )
        expected_count = len(source_records)

        if not qclient.collection_exists(cname):
            errors.append(f"Missing Qdrant collection: {cname}")
            details[cname] = {"exists": False, "source_count": expected_count, "qdrant_count": 0}
            continue

        info = qclient.get_collection(cname)
        vectors_cfg = info.config.params.vectors
        size = getattr(vectors_cfg, "size", None)
        dist = getattr(vectors_cfg, "distance", None)
        q_count = int(getattr(qclient.count(collection_name=cname, exact=True), "count", 0) or 0)

        if size != target_spec.dimension:
            errors.append(f"Qdrant {cname} dimension is {size}, expected {target_spec.dimension}.")
        if dist != models.Distance.COSINE:
            errors.append(f"Qdrant {cname} distance is {dist}, expected Distance.COSINE.")
        if q_count < expected_count:
            errors.append(f"Qdrant {cname} count {q_count} < source {source_cname} count {expected_count}.")

        sample_slice = source_records[: max(1, min(sample_limit, len(source_records)))]
        matched_ids = 0
        if sample_slice:
            point_ids = [doc_id_to_point_id(cname, rec["id"]) for rec in sample_slice]
            fetched = qclient.retrieve(
                collection_name=cname,
                ids=point_ids,
                with_payload=True,
                with_vectors=True,
            )
            fetched_map = {str(pt.id): pt for pt in (fetched or [])}
            for rec, pid in zip(sample_slice, point_ids):
                pt = fetched_map.get(pid)
                if pt is None:
                    errors.append(f"Sample ID '{rec['id']}' missing from Qdrant {cname}.")
                    continue
                payload = pt.payload or {}
                if payload.get("doc_id") != rec["id"]:
                    errors.append(f"Qdrant {cname} doc_id mismatch for '{rec['id']}': got '{payload.get('doc_id')}'.")
                    continue
                bad_keys = {k for k in payload if str(k).lower() in FORBIDDEN_METADATA_KEYS}
                if bad_keys:
                    errors.append(f"Sensitive payload keys leaked in {cname}: {sorted(bad_keys)}")
                    continue
                vec = getattr(pt, "vector", None)
                if not isinstance(vec, list) or len(vec) != target_spec.dimension:
                    errors.append(
                        f"Sample point '{rec['id']}' in {cname} has invalid vector length "
                        f"{len(vec) if isinstance(vec, list) else type(vec).__name__} != {target_spec.dimension}."
                    )
                    continue
                norm = math.sqrt(sum(float(x) * float(x) for x in vec))
                if not (0.98 <= norm <= 1.02):
                    errors.append(f"Sample point '{rec['id']}' in {cname} not normalized: L2 norm={norm:.6f}")
                    continue
                src_vec = rec.get("embedding")
                if isinstance(src_vec, list) and len(src_vec) == target_spec.dimension:
                    dot = sum(float(a) * float(b) for a, b in zip(vec, src_vec))
                    if dot < 0.999:
                        errors.append(f"Vector parity drift on '{rec['id']}' in {cname}: dot={dot:.6f}")
                        continue
                matched_ids += 1

        details[cname] = {
            "exists": True,
            "source_collection": source_cname,
            "target_model": target_spec.model_name,
            "source_count": expected_count,
            "qdrant_count": q_count,
            "dimension": size,
            "distance": str(dist),
            "sample_verified": matched_ids,
        }

    return {"valid": len(errors) == 0, "target_model": canonical_model, "errors": errors, "collections": details}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AutoHire AI ChromaDB -> Qdrant Cloud Migration Tool")
    parser.add_argument("--chroma-dir", default=None, help="Path to local persistent ChromaDB directory")
    parser.add_argument(
        "--target-model",
        default=None,
        choices=[
            BGE_BASE_MODEL_NAME,
            BGE_SMALL_MODEL_NAME,
            CLOUDFLARE_BGE_SMALL_MODEL_NAME,
            CLOUDFLARE_BGE_BASE_MODEL_NAME,
            "bge-base",
            "bge-small",
            "cf-bge-small",
        ],
        help="Target BGE embedding model (defaults to active configured BGE model)",
    )
    parser.add_argument(
        "--provider",
        default=None,
        choices=["local", "hf-inference", "cloudflare"],
        help="Verify active AUTOHIRE_EMBEDDING_PROVIDER matches explicit target provider before re-embedding",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Explicit approval required to overwrite or reset non-empty Qdrant collections",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Migrate one collection name or logical key ('rag', 'jobs', 'resumes')",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding and upsert batch size (max 32)")
    parser.add_argument("--reset-checkpoint", action="store_true", help="Ignore prior Qdrant migration checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Inspect Chroma source counts without writing to Qdrant")
    parser.add_argument("--from-catalog", action="store_true", help="Seed from migrate_chroma_bge builders if Chroma is empty")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing Qdrant collections against ChromaDB")
    args = parser.parse_args(argv)

    canonical_model = normalize_target_model(args.target_model)
    targets = _target_collections_for_model(
        canonical_model, (args.collection,) if args.collection else None
    )
    if args.validate_only:
        report = validate_qdrant_migration(
            persist_dir=args.chroma_dir,
            collections=targets,
            target_model=canonical_model,
            from_catalog=args.from_catalog,
        )
    else:
        report = migrate_chroma_to_qdrant(
            persist_dir=args.chroma_dir,
            collections=targets,
            batch_size=args.batch_size,
            reset_checkpoint=args.reset_checkpoint,
            dry_run=args.dry_run,
            target_model=canonical_model,
            from_catalog=args.from_catalog,
            provider=args.provider,
            allow_overwrite=args.allow_overwrite,
        )
    print(json.dumps(report, indent=2))
    return 0 if report.get("valid", report.get("success", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
