"""Unit and integration tests for Qdrant Cloud adapter, Hugging Face InferenceClient BGE integration, and bge-small migration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from huggingface_hub.errors import HfHubHTTPError
from qdrant_client import QdrantClient, models

import autohire_chroma
import autohire_embeddings
import autohire_qdrant
from autohire_vector_common import (
    COLLECTION_JOBS_BGE,
    COLLECTION_JOBS_BGE_SMALL,
    COLLECTION_MINILM_LEGACY,
    COLLECTION_RAG_BGE,
    COLLECTION_RAG_BGE_SMALL,
    COLLECTION_RESUMES_BGE,
    COLLECTION_RESUMES_BGE_SMALL,
    COLLECTION_SPECS,
    CollectionSpec,
)
from migrate_chroma_to_qdrant import migrate_chroma_to_qdrant, validate_qdrant_migration


load_dotenv()


def _deterministic_unit_vec(text: str, dim: int = 768) -> list[float]:
    """Generate a deterministic normalized vector using keyword topic projection for semantic mock tests."""
    low = (text or "").lower()
    vec = np.zeros(dim, dtype=np.float32)
    topics = [
        ("rag", 0),
        ("retrieval", 1),
        ("fastapi", 2),
        ("python", 3),
        ("qdrant", 4),
        ("resume", 5),
        ("engineer", 6),
        ("designer", 7),
        ("figma", 8),
        ("logout", 9),
        ("redis", 10),
        ("kubernetes", 11),
        ("course", 12),
        ("machine", 13),
    ]
    for kw, idx in topics:
        if kw in low:
            vec[idx] += 3.0
    digest = hashlib.sha256(low.encode("utf-8")).digest()
    for i in range(16, min(48, dim)):
        vec[i] = (digest[i % len(digest)] - 128) / 255.0
    norm = float(np.linalg.norm(vec)) or 1.0
    return (vec / norm).tolist()


def _make_hf_http_error(status_code: int, message: str, retry_after: str | None = None) -> HfHubHTTPError:
    req = httpx.Request("POST", "https://router.huggingface.co/hf-inference/models/BAAI/bge-small-en-v1.5")
    headers = {"Retry-After": retry_after} if retry_after else {}
    resp = httpx.Response(status_code, headers=headers, json={"error": message}, request=req)
    return HfHubHTTPError(message, response=resp)


class _FakeHFClient:
    """Mock replacement for huggingface_hub.InferenceClient recording normalize/truncate calls."""

    def __init__(self, fn):
        self._fn = fn
        self.calls = []

    def feature_extraction(self, text, normalize=None, truncate=None, **_kwargs):
        items = [text] if isinstance(text, str) else list(text)
        self.calls.append({"inputs": items, "normalize": normalize, "truncate": truncate})
        return self._fn(items)


class _FakeAsyncHFClient:
    """Mock replacement for huggingface_hub.AsyncInferenceClient."""

    def __init__(self, fn):
        self._fn = fn
        self.calls = []

    async def feature_extraction(self, text, normalize=None, truncate=None, **_kwargs):
        items = [text] if isinstance(text, str) else list(text)
        self.calls.append({"inputs": items, "normalize": normalize, "truncate": truncate})
        return self._fn(items)


class TestExternalBGEInference(unittest.TestCase):
    def setUp(self):
        self._env_keys = (
            "AUTOHIRE_EMBEDDING_PROVIDER",
            "AUTOHIRE_EMBEDDING_MODEL",
            "HF_EMBEDDING_MODEL",
            "HF_PROVIDER",
            "AUTOHIRE_BGE_API_URL",
            "AUTOHIRE_BGE_API_KEY",
            "HF_TOKEN",
            "AUTOHIRE_BGE_MAX_RETRIES",
            "AUTOHIRE_BGE_RETRY_BACKOFF",
        )
        self._saved_env = {k: os.environ.get(k) for k in self._env_keys}
        autohire_embeddings.reset_external_http_clients()

    def tearDown(self):
        autohire_embeddings.reset_external_http_clients()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_hf_inference_client_bge_small_384d_sync_async_and_l2_normalization(self):
        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "hf-inference"
        os.environ["HF_PROVIDER"] = "hf-inference"
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
        os.environ["HF_TOKEN"] = "hf_dummy_test_secret_value"

        # Return deliberately scaled (norm=2.0) 384-d vectors to test defensive L2 normalization
        def fake_fn(items):
            return np.asarray([[x * 2.0 for x in _deterministic_unit_vec(item, 384)] for item in items], dtype=np.float32)

        sync_fake = _FakeHFClient(fake_fn)
        async_fake = _FakeAsyncHFClient(fake_fn)

        with patch("autohire_embeddings._get_hf_inference_client", return_value=sync_fake), patch(
            "autohire_embeddings._get_async_hf_inference_client", return_value=async_fake
        ):
            q_vec = autohire_embeddings.embed_bge_query("Python FastAPI RAG retrieval")
            doc_vecs = autohire_embeddings.embed_bge_documents(
                [
                    "Build FastAPI RAG pipelines with Qdrant",
                    "Brand guidelines and UI/UX Figma design",
                ]
            )
            async_q_vec = asyncio.run(autohire_embeddings.embed_bge_query_async("Python FastAPI RAG retrieval"))

        self.assertEqual(len(q_vec), 384)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in q_vec)), 1.0, places=3)
        self.assertEqual(len(doc_vecs), 2)
        for dv in doc_vecs:
            self.assertEqual(len(dv), 384)
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in dv)), 1.0, places=3)
        self.assertEqual(len(async_q_vec), 384)
        self.assertEqual(q_vec, async_q_vec)

        self.assertTrue(sync_fake.calls[0]["inputs"][0].startswith(autohire_embeddings.BGE_QUERY_INSTRUCTION))
        self.assertTrue(sync_fake.calls[0]["normalize"])
        self.assertTrue(sync_fake.calls[0]["truncate"])
        self.assertFalse(sync_fake.calls[1]["inputs"][0].startswith(autohire_embeddings.BGE_QUERY_INSTRUCTION))
        self.assertEqual(async_fake.calls[0]["normalize"], True)

        status = autohire_embeddings.get_embedding_readiness()
        self.assertEqual(status["provider"], "hf-inference")
        self.assertEqual(status["hf_provider"], "hf-inference")
        self.assertEqual(status["primary_model"], "BAAI/bge-small-en-v1.5")
        self.assertEqual(status["primary_dimension"], 384)
        self.assertTrue(status["external_configured"])
        self.assertTrue(status["external_ready"])
        self.assertTrue(status["primary_loaded"])
        self.assertIn("BAAI/bge-small-en-v1.5", status["external_endpoint"])

    def test_hf_inference_client_bge_base_768d_preserved(self):
        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "hf-inference"
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-base-en-v1.5"
        os.environ["HF_TOKEN"] = "hf_dummy_test_secret_value"

        sync_fake = _FakeHFClient(
            lambda items: np.asarray([_deterministic_unit_vec(item, 768) for item in items], dtype=np.float32)
        )
        with patch("autohire_embeddings._get_hf_inference_client", return_value=sync_fake):
            q_vec = autohire_embeddings.embed_bge_query("Python FastAPI")
            self.assertEqual(len(q_vec), 768)
            status = autohire_embeddings.get_embedding_readiness()
            self.assertEqual(status["primary_model"], "BAAI/bge-base-en-v1.5")
            self.assertEqual(status["primary_dimension"], 768)

    def test_hf_inference_retries_and_secret_safe_http_errors(self):
        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "hf-inference"
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
        os.environ["HF_TOKEN"] = "hf_super_secret_token_never_leak"
        os.environ["AUTOHIRE_BGE_MAX_RETRIES"] = "2"
        os.environ["AUTOHIRE_BGE_RETRY_BACKOFF"] = "0.01"

        attempts = {"count": 0}

        def retry_then_ok(items):
            attempts["count"] += 1
            if items[0] == "trigger_retry" and attempts["count"] == 1:
                raise _make_hf_http_error(429, "Rate limit exceeded", retry_after="0.01")
            if items[0] == "trigger_402":
                raise _make_hf_http_error(402, "Purchase pre-paid credits to continue hf_super_secret_token_never_leak")
            return np.asarray([_deterministic_unit_vec(x, 384) for x in items], dtype=np.float32)

        sync_fake = _FakeHFClient(retry_then_ok)
        with patch("autohire_embeddings._get_hf_inference_client", return_value=sync_fake):
            vecs = autohire_embeddings.embed_bge_documents(["trigger_retry", "second doc"])
            self.assertEqual(attempts["count"], 2)
            self.assertEqual(len(vecs), 2)
            self.assertEqual(len(vecs[0]), 384)

            with self.assertRaises(RuntimeError) as ctx:
                autohire_embeddings.embed_bge_document("trigger_402")
            err_msg = str(ctx.exception)
            self.assertIn("402", err_msg)
            self.assertNotIn("hf_super_secret_token_never_leak", err_msg)

    def test_openai_compatible_sorting_and_retry_and_secret_safe_errors(self):
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            body = json.loads(request.content.decode("utf-8"))
            if body["input"][0] == "trigger_retry" and attempts["count"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": "rate limited"})
            if body["input"][0] == "trigger_402":
                return httpx.Response(402, json={"error": "Payment required"})
            items = body["input"]
            rows = [
                {"index": idx, "embedding": _deterministic_unit_vec(text, 768)}
                for idx, text in reversed(list(enumerate(items)))
            ]
            return httpx.Response(200, json={"data": rows})

        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "openai_compatible"
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-base-en-v1.5"
        os.environ["AUTOHIRE_BGE_API_URL"] = "https://example.invalid/v1/embeddings"
        os.environ["AUTOHIRE_BGE_API_KEY"] = "secret_key_must_not_leak"
        os.environ["AUTOHIRE_BGE_MAX_RETRIES"] = "2"
        os.environ["AUTOHIRE_BGE_RETRY_BACKOFF"] = "0.01"

        sync_client = httpx.Client(transport=httpx.MockTransport(handler))
        with patch("autohire_embeddings._get_sync_http_client", return_value=sync_client):
            vecs = autohire_embeddings.embed_bge_documents(["trigger_retry", "second doc"])
            self.assertEqual(attempts["count"], 2)
            self.assertEqual(len(vecs), 2)
            self.assertEqual(vecs[1], _deterministic_unit_vec("second doc", 768))

            with self.assertRaises(RuntimeError) as ctx:
                autohire_embeddings.embed_bge_document("trigger_402")
            self.assertIn("402", str(ctx.exception))
            self.assertNotIn("secret_key_must_not_leak", str(ctx.exception))

    def test_dimension_and_unpooled_3d_rejection(self):
        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "hf-inference"
        os.environ["HF_TOKEN"] = "hf_dummy_token"

        # 1) Model=bge-small (384-d) receiving 768-d vectors -> reject
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
        fake_768 = _FakeHFClient(lambda items: np.asarray([[0.1] * 768 for _ in items], dtype=np.float32))
        with patch("autohire_embeddings._get_hf_inference_client", return_value=fake_768):
            with self.assertRaises(ValueError):
                autohire_embeddings.embed_bge_document("hello")

        # 2) Model=bge-base (768-d) receiving 384-d vectors -> reject
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-base-en-v1.5"
        fake_384 = _FakeHFClient(lambda items: np.asarray([[0.1] * 384 for _ in items], dtype=np.float32))
        with patch("autohire_embeddings._get_hf_inference_client", return_value=fake_384):
            with self.assertRaises(ValueError):
                autohire_embeddings.embed_bge_document("hello")

        # 3) Unpooled 3D token embeddings -> reject
        fake_3d = _FakeHFClient(lambda items: np.asarray([[[0.1] * 768, [0.2] * 768]], dtype=np.float32))
        with patch("autohire_embeddings._get_hf_inference_client", return_value=fake_3d):
            with self.assertRaises(ValueError):
                autohire_embeddings.embed_bge_document("hello")

    def test_external_bge_small_mode_never_imports_torch_or_sentence_transformers_and_stays_under_512mb(self):
        script = "\n".join(
            [
                "import json, os, sys, psutil, numpy as np",
                "from unittest.mock import patch",
                "import autohire_embeddings as emb",
                "import autohire_chroma, autohire_qdrant",
                "class FakeClient:",
                "  def feature_extraction(self, text, normalize=None, truncate=None):",
                "    return np.asarray([[1.0] + [0.0]*383], dtype=np.float32)",
                "with patch('autohire_embeddings._get_hf_inference_client', return_value=FakeClient()):",
                "  h = emb.get_bge_model()",
                "  v = emb.embed_bge_query('python backend')",
                "rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)",
                "print(json.dumps({",
                "  'dim': len(v),",
                "  'rss_mb': rss_mb,",
                "  'torch_loaded': 'torch' in sys.modules,",
                "  'st_loaded': 'sentence_transformers' in sys.modules,",
                "  'chromadb_loaded': 'chromadb' in sys.modules,",
                "  'faiss_loaded': 'faiss' in sys.modules,",
                "}))",
            ]
        )
        env = {
            **os.environ,
            "AUTOHIRE_EMBEDDING_PROVIDER": "hf-inference",
            "HF_PROVIDER": "hf-inference",
            "HF_EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
            "AUTOHIRE_VECTOR_STORE": "qdrant",
            "HF_TOKEN": "hf_dummy_test",
        }
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["dim"], 384)
        self.assertFalse(payload["torch_loaded"])
        self.assertFalse(payload["st_loaded"])
        self.assertFalse(payload["chromadb_loaded"])
        self.assertFalse(payload["faiss_loaded"])
        self.assertLess(payload["rss_mb"], 512.0)


class TestQdrantAdapterAndMigration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="autohire_qdrant_test_"))
        self.qclient = QdrantClient(location=":memory:")
        self._env_backup = {
            "AUTOHIRE_EMBEDDING_PROVIDER": os.environ.get("AUTOHIRE_EMBEDDING_PROVIDER"),
            "HF_EMBEDDING_MODEL": os.environ.get("HF_EMBEDDING_MODEL"),
            "AUTOHIRE_EMBEDDING_MODEL": os.environ.get("AUTOHIRE_EMBEDDING_MODEL"),
            "AUTOHIRE_VECTOR_STORE": os.environ.get("AUTOHIRE_VECTOR_STORE"),
            "HF_TOKEN": os.environ.get("HF_TOKEN"),
        }

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        autohire_qdrant.reset_qdrant_clients()

    def _mock_embedder(self, dim: int = 768):
        return (
            patch(
                "autohire_qdrant.embed_bge_documents",
                side_effect=lambda texts, batch_size=8: [_deterministic_unit_vec(t, dim) for t in texts],
            ),
            patch(
                "autohire_qdrant.embed_bge_query",
                side_effect=lambda q: _deterministic_unit_vec(q, dim),
            ),
        )

    def test_qdrant_collection_idempotence_filters_hygiene_and_hybrid_jobs_bge_small_384d(self):
        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "hf-inference"
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
        os.environ["HF_TOKEN"] = "hf_test_token"

        p_docs, p_query = self._mock_embedder(384)
        with p_docs, p_query:
            rag_records = [
                {
                    "id": "main::doc_logout",
                    "text": "User logout policy: clear device tokens cleanly on logout.",
                    "metadata": {
                        "source_group": "rag",
                        "category": "Policy",
                        "title": "Logout Policy",
                        "passwordHash": "MUST_BE_STRIPPED",
                        "token": "MUST_BE_STRIPPED",
                    },
                },
                {
                    "id": "kb::fastapi_rag",
                    "text": "Build Python FastAPI RAG search pipelines with Qdrant vector retrieval.",
                    "metadata": {"source_group": "rag", "category": "Engineering", "title": "FastAPI RAG Guide"},
                },
            ]
            first = autohire_qdrant.upsert_qdrant_records(
                COLLECTION_RAG_BGE_SMALL, rag_records, client=self.qclient, skip_existing=True
            )
            self.assertEqual(first["inserted"], 2)
            self.assertEqual(first["total"], 2)

            second = autohire_qdrant.upsert_qdrant_records(
                COLLECTION_RAG_BGE_SMALL, rag_records, client=self.qclient, skip_existing=True
            )
            self.assertEqual(second["inserted"], 0)
            self.assertEqual(second["skipped"], 2)

            rag_res = autohire_qdrant.retrieve_rag_context_qdrant(
                "Python FastAPI RAG Qdrant retrieval",
                collection_key="rag",
                category="Engineering",
                min_similarity=0.1,
                client=self.qclient,
            )
            self.assertEqual(rag_res["vector_store"], "qdrant")
            self.assertEqual(rag_res["collection"], COLLECTION_RAG_BGE_SMALL)
            self.assertEqual(rag_res["embedding_dimension"], 384)
            self.assertEqual(rag_res["matches"][0]["id"], "kb::fastapi_rag")

            fallback_res = autohire_qdrant.retrieve_rag_context_qdrant(
                "logging out device logout policy",
                collection_key="rag",
                category="NonExistentCategory",
                min_similarity=0.1,
                client=self.qclient,
            )
            self.assertEqual(fallback_res["matches"][0]["id"], "main::doc_logout")
            self.assertNotIn("passwordHash", fallback_res["matches"][0]["metadata"])
            self.assertNotIn("token", fallback_res["matches"][0]["metadata"])

            job_records = [
                {
                    "id": "catalog::rag_eng",
                    "text": "AI RAG Engineer building Python FastAPI and Qdrant retrieval systems.",
                    "metadata": {
                        "source_group": "jobs",
                        "category": "Engineering",
                        "domain": "Engineering & Computer Science",
                        "title": "AI RAG Engineer",
                        "company": "AutoHire Labs",
                        "skills_csv": "python, fastapi, qdrant, rag",
                    },
                },
                {
                    "id": "catalog::ui_designer",
                    "text": "UI/UX Designer focused on Figma prototyping.",
                    "metadata": {
                        "source_group": "jobs",
                        "category": "Design",
                        "domain": "Design",
                        "title": "UI/UX Designer",
                        "company": "Design Studio",
                        "skills_csv": "figma",
                    },
                },
            ]
            autohire_qdrant.upsert_qdrant_records(COLLECTION_JOBS_BGE_SMALL, job_records, client=self.qclient)
            hybrid = autohire_qdrant.recommend_jobs_hybrid_qdrant(
                raw_text="Built FastAPI Python RAG retrieval services with Qdrant.",
                domain_name="Engineering",
                detected_skills=["python", "fastapi", "qdrant", "rag"],
                top_k=2,
                min_similarity=0.1,
                client=self.qclient,
            )
            self.assertEqual(hybrid["vector_store"], "qdrant")
            self.assertEqual(hybrid["collection"], COLLECTION_JOBS_BGE_SMALL)
            self.assertEqual(hybrid["matches"][0]["id"], "catalog::rag_eng")

            chunk_res = autohire_qdrant.index_resume_chunks_to_qdrant(
                [{"chunk_id": "c1", "content": "Experienced Python FastAPI RAG engineer."}],
                candidate_name="Test Candidate",
                email="candidate@example.com",
                domain="Engineering",
                skills=["python", "fastapi"],
                client=self.qclient,
            )
            self.assertEqual(chunk_res["indexed"], 1)
            self.assertEqual(chunk_res["collection"], COLLECTION_RESUMES_BGE_SMALL)
            self.assertEqual(chunk_res["embedding_dimension"], 384)

            health = autohire_qdrant.get_qdrant_health(client=self.qclient)
            self.assertTrue(health["connected"])
            self.assertEqual(health["collections"][COLLECTION_RAG_BGE_SMALL], 2)
            self.assertEqual(health["collections"][COLLECTION_JOBS_BGE_SMALL], 2)
            self.assertEqual(health["collections"][COLLECTION_RESUMES_BGE_SMALL], 1)

    def test_dimension_mismatch_guard_in_qdrant_both_models(self):
        self.qclient.create_collection(
            collection_name=COLLECTION_RAG_BGE,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )
        with self.assertRaises(ValueError):
            autohire_qdrant.ensure_qdrant_collection(COLLECTION_RAG_BGE, client=self.qclient)

        self.qclient.create_collection(
            collection_name=COLLECTION_RAG_BGE_SMALL,
            vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
        )
        with self.assertRaises(ValueError):
            autohire_qdrant.ensure_qdrant_collection(COLLECTION_RAG_BGE_SMALL, client=self.qclient)

    def test_non_destructive_chroma_to_qdrant_migration_both_768d_and_384d_reembed(self):
        with patch(
            "autohire_chroma.embed_bge_documents",
            side_effect=lambda docs, batch_size=8: [_deterministic_unit_vec(d, 768) for d in docs],
        ), patch(
            "autohire_chroma.embed_minilm_documents",
            side_effect=lambda docs, batch_size=8: [_deterministic_unit_vec(d, 384) for d in docs],
        ):
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_RAG_BGE,
                [
                    {
                        "id": "main::doc_0",
                        "text": "User policy requires clean logout and security hygiene.",
                        "metadata": {"source_group": "rag", "category": "General", "title": "User Policy"},
                    }
                ],
                persist_dir=self.tmp_dir,
            )
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_JOBS_BGE,
                [
                    {
                        "id": "catalog::sde",
                        "text": "Software Development Engineer using Python and FastAPI.",
                        "metadata": {"source_group": "jobs", "category": "Engineering", "title": "SDE", "company": "AutoHire"},
                    }
                ],
                persist_dir=self.tmp_dir,
            )
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_RESUMES_BGE,
                [
                    {
                        "id": "user::u1",
                        "text": "Candidate skilled in Python, FastAPI, Qdrant.",
                        "metadata": {"source_group": "resumes", "category": "ai", "candidate": "Test User"},
                    }
                ],
                persist_dir=self.tmp_dir,
            )
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_MINILM_LEGACY,
                [{"id": "legacy::1", "text": "Legacy MiniLM doc", "metadata": {"source_group": "rag", "category": "General"}}],
                persist_dir=self.tmp_dir,
            )

        # 1) Legacy 768-d base migration preserves existing 768-d collections
        dry_base = migrate_chroma_to_qdrant(persist_dir=self.tmp_dir, dry_run=True, target_model="BAAI/bge-base-en-v1.5")
        self.assertTrue(dry_base["success"])
        self.assertEqual(dry_base["collections"][COLLECTION_RAG_BGE]["source_count"], 1)

        report_base = migrate_chroma_to_qdrant(
            persist_dir=self.tmp_dir, qdrant_client=self.qclient, target_model="BAAI/bge-base-en-v1.5"
        )
        self.assertTrue(report_base["success"])
        self.assertEqual(report_base["collections"][COLLECTION_RAG_BGE]["qdrant_total"], 1)

        # 2) Unified BGE-small (384-d) migration creates separate *_bge_small_v1 collections,
        # strips stale 768-d embeddings, re-embeds cleanly at 384-d, and uses an isolated checkpoint
        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "hf-inference"
        os.environ["HF_EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
        os.environ["HF_TOKEN"] = "hf_test_token"

        dry_small = migrate_chroma_to_qdrant(persist_dir=self.tmp_dir, dry_run=True, target_model="BAAI/bge-small-en-v1.5")
        self.assertTrue(dry_small["success"])
        self.assertTrue(dry_small["collections"][COLLECTION_RAG_BGE_SMALL]["reembed_required"])

        with patch(
            "migrate_chroma_to_qdrant.embed_bge_documents",
            side_effect=lambda texts, batch_size=32: [_deterministic_unit_vec(t, 384) for t in texts],
        ):
            report_small = migrate_chroma_to_qdrant(
                persist_dir=self.tmp_dir,
                qdrant_client=self.qclient,
                target_model="BAAI/bge-small-en-v1.5",
            )
        self.assertTrue(report_small["success"])
        self.assertEqual(report_small["target_dimension"], 384)
        self.assertTrue(report_small["validation"]["valid"])
        self.assertEqual(report_small["collections"][COLLECTION_RAG_BGE_SMALL]["qdrant_total"], 1)
        self.assertEqual(report_small["collections"][COLLECTION_JOBS_BGE_SMALL]["qdrant_total"], 1)
        self.assertEqual(report_small["collections"][COLLECTION_RESUMES_BGE_SMALL]["qdrant_total"], 1)

        # Ensure 384-d legacy MiniLM stays out of Qdrant and local ChromaDB remains untouched
        self.assertFalse(self.qclient.collection_exists(COLLECTION_MINILM_LEGACY))
        chroma_health = autohire_chroma.get_chroma_health(self.tmp_dir)
        self.assertEqual(chroma_health["collections"][COLLECTION_MINILM_LEGACY], 1)

        # Both 768-d and 384-d validation remain independently green
        self.assertTrue(
            validate_qdrant_migration(persist_dir=self.tmp_dir, qdrant_client=self.qclient, target_model="BAAI/bge-base-en-v1.5")[
                "valid"
            ]
        )
        self.assertTrue(
            validate_qdrant_migration(persist_dir=self.tmp_dir, qdrant_client=self.qclient, target_model="BAAI/bge-small-en-v1.5")[
                "valid"
            ]
        )


class TestOptInBackendrealQdrantExternalBGE(unittest.TestCase):
    def test_fastapi_routes_end_to_end_under_unified_bge_small_qdrant_and_hf_client(self):
        import backendreal

        qclient = QdrantClient(location=":memory:")
        sync_fake = _FakeHFClient(
            lambda items: np.asarray([_deterministic_unit_vec(text, 384) for text in items], dtype=np.float32)
        )
        async_fake = _FakeAsyncHFClient(
            lambda items: np.asarray([_deterministic_unit_vec(text, 384) for text in items], dtype=np.float32)
        )

        env_patch = {
            "AUTOHIRE_VECTOR_STORE": "qdrant",
            "QDRANT_URL": "https://qdrant-test.invalid:6333",
            "QDRANT_API_KEY": "qdrant_test_key",
            "AUTOHIRE_EMBEDDING_PROVIDER": "hf-inference",
            "HF_PROVIDER": "hf-inference",
            "HF_EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
            "HF_TOKEN": "hf_test_token",
            "AUTOHIRE_RAG_MIN_SIMILARITY": "0.1",
            "AUTOHIRE_JOB_MIN_SIMILARITY": "0.1",
            "AUTOHIRE_DB_BACKEND": "json",
        }
        tmp_users = Path(tempfile.mkdtemp(prefix="autohire_users_qdrant_")) / "users.json"
        shutil.copy2(Path(__file__).resolve().parent / "users.json", tmp_users)
        orig_users = backendreal.USERS_JSON_PATH
        backendreal.USERS_JSON_PATH = tmp_users

        try:
            with patch.dict(os.environ, env_patch), patch(
                "autohire_qdrant.get_qdrant_client", return_value=qclient
            ), patch("autohire_embeddings._get_hf_inference_client", return_value=sync_fake), patch(
                "autohire_embeddings._get_async_hf_inference_client", return_value=async_fake
            ):
                autohire_qdrant.upsert_qdrant_records(
                    COLLECTION_RAG_BGE_SMALL,
                    [
                        {
                            "id": "kb::rag_qdrant",
                            "text": "Python FastAPI RAG vector retrieval powered by Qdrant Cloud and BGE small embeddings.",
                            "metadata": {"source_group": "rag", "category": "Engineering", "title": "Qdrant RAG Architecture"},
                        },
                        {
                            "id": "course::rag_course",
                            "text": "Course: Applied Python FastAPI RAG Engineering with Vector Databases.",
                            "metadata": {"source_group": "course", "category": "Computer Science", "title": "Applied RAG Engineering"},
                        },
                    ],
                    client=qclient,
                )
                autohire_qdrant.upsert_qdrant_records(
                    COLLECTION_JOBS_BGE_SMALL,
                    [
                        {
                            "id": "catalog::qdrant_dev",
                            "text": "Backend Engineer working on Python, FastAPI, RAG, and Qdrant vector databases.",
                            "metadata": {
                                "source_group": "jobs",
                                "category": "Engineering",
                                "domain": "Engineering & Computer Science",
                                "title": "Backend AI Engineer",
                                "company": "AutoHire Cloud",
                                "skills_csv": "python, fastapi, qdrant, rag",
                            },
                        }
                    ],
                    client=qclient,
                )

                client = TestClient(backendreal.app)
                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                hdata = r_health.json()
                self.assertEqual(hdata["vector_store"], "qdrant")
                self.assertEqual(hdata["active_vector_backend"], "bge")
                self.assertEqual(hdata["embedding_model"], "BAAI/bge-small-en-v1.5")
                self.assertEqual(hdata["embedding_dimension"], 384)
                self.assertTrue(hdata["qdrant"]["connected"])
                self.assertEqual(hdata["readiness"]["provider"], "hf-inference")

                r_chat = client.post("/api/chat", json={"query": "Python FastAPI RAG Qdrant retrieval", "top_k": 3})
                self.assertEqual(r_chat.status_code, 200)
                cdata = r_chat.json()
                self.assertEqual(cdata["backend"], "bge")
                self.assertEqual(cdata["embedding_dimension"], 384)
                self.assertTrue(len(cdata["retrieved_context"]) >= 1)

                r_search = client.get("/api/rag/search?q=Python%20FastAPI%20Qdrant&category=Engineering")
                self.assertEqual(r_search.status_code, 200)
                self.assertEqual(r_search.json()["results"][0]["id"], "kb::rag_qdrant")

                r_opp = client.get("/api/opportunities/search?q=Python%20FastAPI%20Qdrant&category=Engineering")
                self.assertEqual(r_opp.status_code, 200)
                self.assertGreaterEqual(r_opp.json().get("total", 0), 1)

                r_courses_sem = client.get("/api/courses/semantic-search?q=Python%20FastAPI%20RAG%20Course")
                self.assertEqual(r_courses_sem.status_code, 200)
                sem_data = r_courses_sem.json()
                self.assertEqual(sem_data["vector_store"], "qdrant")
                self.assertEqual(sem_data["embedding_dimension"], 384)
                self.assertTrue(any(m["id"] == "course::rag_course" for m in sem_data["matches"]))

                r_courses_kw_and_sem = client.get("/api/courses?query=Python&semantic=true")
                self.assertEqual(r_courses_kw_and_sem.status_code, 200)
                c_payload = r_courses_kw_and_sem.json()
                self.assertEqual(c_payload.get("embedding_dimension"), 384)
                self.assertIsInstance(c_payload.get("semantic_matches"), list)

                r_analyzer = client.post(
                    "/api/analyzer",
                    data={
                        "resume_text": (
                            "Jane Doe\njane@example.com\nSUMMARY\n"
                            "Senior Python and FastAPI backend engineer experienced in Qdrant, RAG, SQL, and Docker.\n"
                            "SKILLS\nPython, FastAPI, Qdrant, PostgreSQL, Docker\n"
                            "EXPERIENCE\nBackend Engineer - AutoHire Labs (2022 - Present)\n"
                        )
                    },
                )
                self.assertEqual(r_analyzer.status_code, 200)
                self.assertTrue(r_analyzer.json().get("semantic_jobs_ready", True) or "domain" in r_analyzer.json())
        finally:
            backendreal.USERS_JSON_PATH = orig_users
            shutil.rmtree(tmp_users.parent, ignore_errors=True)
            autohire_embeddings.reset_external_http_clients()


class TestLiveHFAndQdrantIntegration(unittest.TestCase):
    """Non-destructive live verification against real .env HF_TOKEN and Qdrant Cloud when configured."""

    @unittest.skipUnless(bool(os.getenv("HF_TOKEN")), "HF_TOKEN not configured")
    def test_live_hf_whoami_and_inference_probe(self):
        with patch.dict(
            os.environ,
            {
                "AUTOHIRE_EMBEDDING_PROVIDER": "hf-inference",
                "HF_PROVIDER": os.getenv("HF_PROVIDER") or "hf-inference",
                "HF_EMBEDDING_MODEL": os.getenv("HF_EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5",
                "AUTOHIRE_BGE_MAX_RETRIES": "0",
            },
        ):
            autohire_embeddings.reset_external_http_clients()
            auth = autohire_embeddings.verify_hf_authentication()
            self.assertTrue(auth["authenticated"], f"Live HF auth failed: {auth}")
            self.assertNotIn(os.environ["HF_TOKEN"], json.dumps(auth))

            try:
                vec = autohire_embeddings.embed_bge_query("Python FastAPI developer with Qdrant RAG experience")
                self.assertEqual(len(vec), 384)
                self.assertAlmostEqual(math.sqrt(sum(x * x for x in vec)), 1.0, places=2)
            except RuntimeError as exc:
                # Expected on free HF accounts until prepaid Inference Providers credits / PRO are active
                msg = str(exc)
                self.assertTrue("402" in msg or "credits" in msg.lower(), f"Unexpected live HF error: {msg}")
                self.assertNotIn(os.environ["HF_TOKEN"], msg)
            finally:
                autohire_embeddings.reset_external_http_clients()

    @unittest.skipUnless(autohire_qdrant.is_qdrant_configured(), "Qdrant Cloud credentials not configured")
    def test_live_qdrant_cloud_384d_collection_upsert_query_and_cleanup(self):
        suffix = uuid.uuid4().hex[:10]
        temp_rag = f"autohire_live_rag_test_{suffix}"
        temp_jobs = f"autohire_live_jobs_test_{suffix}"
        temp_resumes = f"autohire_live_resumes_test_{suffix}"
        qclient = autohire_qdrant.get_qdrant_client()

        test_specs = {
            temp_rag: CollectionSpec(
                name=temp_rag,
                model_name="BAAI/bge-small-en-v1.5",
                dimension=384,
                backend="bge",
                space="cosine",
            ),
            temp_jobs: CollectionSpec(
                name=temp_jobs,
                model_name="BAAI/bge-small-en-v1.5",
                dimension=384,
                backend="bge",
                space="cosine",
            ),
            temp_resumes: CollectionSpec(
                name=temp_resumes,
                model_name="BAAI/bge-small-en-v1.5",
                dimension=384,
                backend="bge",
                space="cosine",
            ),
        }

        try:
            with patch.dict(
                os.environ,
                {
                    "AUTOHIRE_EMBEDDING_PROVIDER": "hf-inference",
                    "HF_EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
                },
            ), patch.dict(COLLECTION_SPECS, test_specs), patch(
                "autohire_qdrant.get_bge_collection_key_map",
                return_value={"rag": temp_rag, "jobs": temp_jobs, "resumes": temp_resumes},
            ), patch(
                "autohire_qdrant.embed_bge_documents",
                side_effect=lambda texts, batch_size=8: [_deterministic_unit_vec(t, 384) for t in texts],
            ), patch(
                "autohire_qdrant.embed_bge_query",
                side_effect=lambda q: _deterministic_unit_vec(q, 384),
            ):
                up_rag = autohire_qdrant.upsert_qdrant_records(
                    temp_rag,
                    [
                        {
                            "id": "course::live_smoke",
                            "text": "Python FastAPI RAG course using Qdrant Cloud.",
                            "metadata": {"source_group": "course", "category": "Engineering", "title": "Live RAG Smoke"},
                        }
                    ],
                    client=qclient,
                )
                self.assertEqual(up_rag["inserted"], 1)

                up_jobs = autohire_qdrant.upsert_qdrant_records(
                    temp_jobs,
                    [
                        {
                            "id": "catalog::live_smoke",
                            "text": "Python FastAPI Backend Engineer on Qdrant Cloud.",
                            "metadata": {
                                "source_group": "jobs",
                                "category": "Engineering",
                                "domain": "Engineering",
                                "title": "Python Qdrant Engineer",
                                "company": "AutoHire Smoke",
                                "skills_csv": "python, fastapi, qdrant",
                            },
                        }
                    ],
                    client=qclient,
                )
                self.assertEqual(up_jobs["inserted"], 1)

                rag_hits = autohire_qdrant.retrieve_rag_context_qdrant(
                    "Python FastAPI Qdrant RAG",
                    collection_key="rag",
                    min_similarity=0.1,
                    client=qclient,
                )
                self.assertEqual(rag_hits["embedding_dimension"], 384)
                self.assertEqual(rag_hits["matches"][0]["id"], "course::live_smoke")

                job_hits = autohire_qdrant.recommend_jobs_hybrid_qdrant(
                    raw_text="Python FastAPI Qdrant engineer",
                    domain_name="Engineering",
                    detected_skills=["python", "fastapi", "qdrant"],
                    min_similarity=0.1,
                    client=qclient,
                )
                self.assertEqual(job_hits["matches"][0]["id"], "catalog::live_smoke")

                resume_res = autohire_qdrant.index_resume_chunks_to_qdrant(
                    [{"chunk_id": "c1", "content": "Python FastAPI developer"}],
                    candidate_name="Live Smoke",
                    email="smoke@example.com",
                    domain="Engineering",
                    skills=["python"],
                    client=qclient,
                )
                self.assertEqual(resume_res["indexed"], 1)
                self.assertEqual(resume_res["embedding_dimension"], 384)
        finally:
            for cname in (temp_rag, temp_jobs, temp_resumes):
                try:
                    if qclient.collection_exists(cname):
                        qclient.delete_collection(cname)
                except Exception:
                    pass
            autohire_qdrant.reset_qdrant_clients()


if __name__ == "__main__":
    unittest.main()
