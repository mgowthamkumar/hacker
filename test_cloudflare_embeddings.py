"""Unit, integration, peak-RSS, and optional live tests for Cloudflare Workers AI BGE-small embeddings."""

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
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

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
    get_bge_collection_key_map,
)
from migrate_chroma_to_qdrant import migrate_chroma_to_qdrant, validate_qdrant_migration

load_dotenv()


def _cf_unit_vec(text: str, dim: int = 384) -> list[float]:
    """Deterministic unit vector generator for isolated Cloudflare mock semantic tests."""
    low = (text or "").lower()
    vec = np.zeros(dim, dtype=np.float32)
    topics = [
        ("rag", 0),
        ("fastapi", 1),
        ("python", 2),
        ("qdrant", 3),
        ("cloudflare", 4),
        ("resume", 5),
        ("engineer", 6),
        ("course", 7),
        ("sql", 8),
        ("docker", 9),
    ]
    for kw, idx in topics:
        if kw in low:
            vec[idx] += 3.0
    digest = hashlib.sha256(low.encode("utf-8")).digest()
    for i in range(16, min(48, dim)):
        vec[i] = (digest[i % len(digest)] - 128) / 255.0
    norm = float(np.linalg.norm(vec)) or 1.0
    return (vec / norm).tolist()


class TestCloudflareEmbeddingsUnit(unittest.TestCase):
    def setUp(self):
        self._keys = (
            "AUTOHIRE_EMBEDDING_PROVIDER",
            "AUTOHIRE_EMBEDDING_MODEL",
            "HF_EMBEDDING_MODEL",
            "HF_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
            "CLOUDFLARE_API_TOKEN",
            "CLOUDFLARE_EMBEDDING_MODEL",
            "CLOUDFLARE_EMBEDDING_POOLING",
            "AUTOHIRE_CF_MAX_CHARS",
            "AUTOHIRE_BGE_API_URL",
            "AUTOHIRE_BGE_MAX_RETRIES",
            "AUTOHIRE_BGE_RETRY_BACKOFF",
        )
        self._saved = {k: os.environ.get(k) for k in self._keys}
        autohire_embeddings.reset_external_http_clients()
        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "cloudflare"
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = "0123456789abcdef0123456789abcdef"
        os.environ["CLOUDFLARE_API_TOKEN"] = "cf_dummy_secret_token_never_log"
        os.environ.pop("CLOUDFLARE_EMBEDDING_MODEL", None)
        os.environ.pop("AUTOHIRE_BGE_API_URL", None)

    def tearDown(self):
        autohire_embeddings.reset_external_http_clients()
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_provider_routing_model_id_and_missing_credentials(self):
        # AUTOHIRE_EMBEDDING_MODEL=BAAI/bge-base-en-v1.5 must NOT override Cloudflare default @cf/baai/bge-small-en-v1.5
        os.environ["AUTOHIRE_EMBEDDING_MODEL"] = "BAAI/bge-base-en-v1.5"
        self.assertEqual(autohire_embeddings.get_embedding_provider(), "cloudflare")
        self.assertEqual(autohire_embeddings.get_active_bge_model_name(), "@cf/baai/bge-small-en-v1.5")
        self.assertEqual(autohire_embeddings.get_active_bge_dimension(), 384)
        self.assertEqual(
            get_bge_collection_key_map(),
            {
                "rag": COLLECTION_RAG_BGE_SMALL,
                "jobs": COLLECTION_JOBS_BGE_SMALL,
                "resumes": COLLECTION_RESUMES_BGE_SMALL,
            },
        )

        # Provider readiness hides account ID & tokens cleanly
        status = autohire_embeddings.get_embedding_readiness()
        self.assertEqual(status["provider"], "cloudflare")
        self.assertEqual(status["primary_model"], "@cf/baai/bge-small-en-v1.5")
        self.assertEqual(status["primary_dimension"], 384)
        self.assertIn("/accounts/***/ai/run/@cf/baai/bge-small-en-v1.5", status["external_endpoint"])
        self.assertNotIn("0123456789abcdef0123456789abcdef", json.dumps(status))
        self.assertNotIn("cf_dummy_secret_token_never_log", json.dumps(status))

        # Missing credentials raise cleanly
        os.environ.pop("CLOUDFLARE_API_TOKEN", None)
        with self.assertRaises(RuntimeError):
            autohire_embeddings.get_bge_model()
        with self.assertRaises(RuntimeError):
            autohire_embeddings.embed_bge_query("hello")

    def test_sync_async_pooling_truncation_batch_cap_32_and_l2_normalization(self):
        captured = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(
                {
                    "url": str(request.url),
                    "auth": request.headers.get("authorization"),
                    "body": body,
                }
            )
            texts = body["text"]
            # Return non-unit scaled (x3.0) 384-d vectors to verify defensive L2 normalization
            data = [[x * 3.0 for x in _cf_unit_vec(t, 384)] for t in texts]
            return httpx.Response(
                200,
                json={"success": True, "errors": [], "messages": [], "result": {"shape": [len(texts), 384], "data": data}},
            )

        os.environ["AUTOHIRE_CF_MAX_CHARS"] = "300"
        transport = httpx.MockTransport(handler)
        sync_client = httpx.Client(transport=transport)
        async_client = httpx.AsyncClient(transport=transport)

        long_doc = "python fastapi cloudflare " * 40  # > 300 chars, tests word-boundary truncation
        many_docs = [f"document sample number {i} python qdrant" for i in range(40)]

        with patch("autohire_embeddings._get_sync_http_client", return_value=sync_client), patch(
            "autohire_embeddings._get_async_http_client", return_value=async_client
        ):
            # Empty lists short-circuit with zero HTTP requests
            self.assertEqual(autohire_embeddings.embed_bge_documents([]), [])
            self.assertEqual(asyncio.run(autohire_embeddings.embed_bge_documents_async([])), [])
            self.assertEqual(len(captured), 0)

            # Query & truncated doc
            q_vec = autohire_embeddings.embed_bge_query("Python backend engineer")
            d_vec = autohire_embeddings.embed_bge_document(long_doc)
            # 40 texts with requested batch_size=64 must still clamp to <= 32 per HTTP request (32 + 8)
            batch_vecs = autohire_embeddings.embed_bge_documents(many_docs, batch_size=64)
            async_q = asyncio.run(autohire_embeddings.embed_bge_query_async("Python backend engineer"))
            async_docs = asyncio.run(autohire_embeddings.embed_bge_documents_async(many_docs, batch_size=64))

        self.assertEqual(len(q_vec), 384)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in q_vec)), 1.0, places=3)
        self.assertEqual(len(d_vec), 384)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in d_vec)), 1.0, places=3)
        self.assertEqual(len(batch_vecs), 40)
        self.assertEqual(len(async_docs), 40)
        self.assertEqual(q_vec, async_q)

        # Verify endpoint URL, Bearer auth, query instruction, CLS pooling, word-boundary truncation, and batch cap <= 32
        self.assertTrue(captured[0]["url"].endswith("/accounts/0123456789abcdef0123456789abcdef/ai/run/@cf/baai/bge-small-en-v1.5"))
        self.assertEqual(captured[0]["auth"], "Bearer cf_dummy_secret_token_never_log")
        self.assertEqual(captured[0]["body"]["pooling"], "cls")
        self.assertTrue(captured[0]["body"]["text"][0].startswith(autohire_embeddings.BGE_QUERY_INSTRUCTION))
        self.assertFalse(captured[1]["body"]["text"][0].startswith(autohire_embeddings.BGE_QUERY_INSTRUCTION))
        self.assertLessEqual(len(captured[1]["body"]["text"][0]), 300)
        self.assertEqual(len(captured[2]["body"]["text"]), 32)
        self.assertEqual(len(captured[3]["body"]["text"]), 8)
        self.assertEqual(len(captured[5]["body"]["text"]), 32)
        self.assertEqual(len(captured[6]["body"]["text"]), 8)

    def test_auth_errors_401_403_402_no_retry_and_429_5xx_retries_redact_secrets(self):
        os.environ["AUTOHIRE_BGE_MAX_RETRIES"] = "2"
        os.environ["AUTOHIRE_BGE_RETRY_BACKOFF"] = "0.01"

        # 1) 401, 403, and 402 NEVER retry
        for status_code in (401, 402, 403):
            calls = {"count": 0}

            def fail_once(request: httpx.Request, code=status_code) -> httpx.Response:
                calls["count"] += 1
                return httpx.Response(
                    code,
                    json={
                        "success": False,
                        "errors": [{"code": 10000, "message": "secret cf_dummy_secret_token_never_log 0123456789abcdef0123456789abcdef"}],
                    },
                )

            c = httpx.Client(transport=httpx.MockTransport(fail_once))
            with patch("autohire_embeddings._get_sync_http_client", return_value=c):
                with self.assertRaises(RuntimeError) as ctx:
                    autohire_embeddings.embed_bge_document("hello")
            self.assertEqual(calls["count"], 1, f"HTTP {status_code} must not retry")
            msg = str(ctx.exception)
            self.assertIn(str(status_code), msg)
            self.assertNotIn("cf_dummy_secret_token_never_log", msg)
            self.assertNotIn("0123456789abcdef0123456789abcdef", msg)

        # 2) 429 & 503 transient errors retry up to bounded max_retries and succeed
        retry_calls = {"count": 0}

        def retry_handler(request: httpx.Request) -> httpx.Response:
            retry_calls["count"] += 1
            if retry_calls["count"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"success": False, "errors": [{"code": 429, "message": "Rate limited"}]})
            if retry_calls["count"] == 2:
                return httpx.Response(503, json={"success": False, "errors": [{"code": 503, "message": "Upstream busy"}]})
            return httpx.Response(200, json={"success": True, "result": {"shape": [1, 384], "data": [_cf_unit_vec("ok", 384)]}})

        c_retry = httpx.Client(transport=httpx.MockTransport(retry_handler))
        with patch("autohire_embeddings._get_sync_http_client", return_value=c_retry):
            vec = autohire_embeddings.embed_bge_document("ok")
        self.assertEqual(retry_calls["count"], 3)
        self.assertEqual(len(vec), 384)

    def test_empty_invalid_responses_wrong_dim_and_unpooled_3d_rejected(self):
        with self.assertRaises(ValueError):
            autohire_embeddings.embed_bge_document("   ")
        with self.assertRaises(ValueError):
            autohire_embeddings.embed_bge_documents(["valid", ""])

        bad_payloads = [
            ["not_a_dict"],
            {"success": False, "errors": [{"code": 5000, "message": "Failure"}]},
            {"success": True, "result": {}},
            {"success": True, "result": {"shape": [1, 768], "data": [[0.1] * 768]}},
            {"success": True, "result": {"shape": [1, 384], "data": [[0.1] * 768]}},
            {"success": True, "result": {"data": [[[0.1] * 384, [0.2] * 384]]}},
            {"success": True, "result": {"data": [[0.0] * 384]}},
        ]
        for idx, payload in enumerate(bad_payloads):
            client = httpx.Client(transport=httpx.MockTransport(lambda req, p=payload: httpx.Response(200, json=p)))
            with patch("autohire_embeddings._get_sync_http_client", return_value=client):
                with self.assertRaises((ValueError, RuntimeError), msg=f"Payload #{idx} should fail validation"):
                    autohire_embeddings.embed_bge_document("hello")


class TestCloudflareQdrantChromaAndMigrationSafety(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="autohire_cf_mig_"))
        self.qclient = QdrantClient(location=":memory:")
        self._keys = (
            "AUTOHIRE_EMBEDDING_PROVIDER",
            "CLOUDFLARE_ACCOUNT_ID",
            "CLOUDFLARE_API_TOKEN",
            "CLOUDFLARE_EMBEDDING_MODEL",
            "AUTOHIRE_VECTOR_STORE",
        )
        self._saved = {k: os.environ.get(k) for k in self._keys}

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        autohire_embeddings.reset_external_http_clients()
        autohire_qdrant.reset_qdrant_clients()

    def test_cloudflare_migration_preserves_chroma_prevents_silent_overwrite_and_resumes(self):
        # Seed local Chroma 768-d BGE base & 384-d MiniLM rollback collections first
        with patch.dict(os.environ, {"AUTOHIRE_EMBEDDING_PROVIDER": "local"}), patch(
            "autohire_chroma.embed_bge_documents",
            side_effect=lambda docs, batch_size=8: [_cf_unit_vec(d, 768) for d in docs],
        ), patch(
            "autohire_chroma.embed_minilm_documents",
            side_effect=lambda docs, batch_size=8: [_cf_unit_vec(d, 384) for d in docs],
        ):
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_RAG_BGE,
                [
                    {"id": "rag::1", "text": "Cloudflare Workers AI RAG passage", "metadata": {"source_group": "rag", "category": "Engineering"}},
                    {"id": "rag::2", "text": "Resume formatting best practices", "metadata": {"source_group": "rag", "category": "General"}},
                ],
                persist_dir=self.tmp_dir,
            )
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_JOBS_BGE,
                [{"id": "job::1", "text": "Python FastAPI Qdrant Engineer", "metadata": {"source_group": "jobs", "category": "Engineering"}}],
                persist_dir=self.tmp_dir,
            )
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_RESUMES_BGE,
                [{"id": "res::1", "text": "Candidate resume python sql", "metadata": {"source_group": "resumes", "category": "Engineering"}}],
                persist_dir=self.tmp_dir,
            )
            autohire_chroma.upsert_records_with_embeddings(
                COLLECTION_MINILM_LEGACY,
                [{"id": "minilm::1", "text": "Legacy rollback record", "metadata": {"source_group": "rag", "category": "General"}}],
                persist_dir=self.tmp_dir,
            )

        os.environ["AUTOHIRE_EMBEDDING_PROVIDER"] = "cloudflare"
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = "0123456789abcdef0123456789abcdef"
        os.environ["CLOUDFLARE_API_TOKEN"] = "cf_dummy_secret"
        os.environ["CLOUDFLARE_EMBEDDING_MODEL"] = "@cf/baai/bge-small-en-v1.5"

        # 1) Provider mismatch refuses silent provider switching
        with self.assertRaises(ValueError):
            migrate_chroma_to_qdrant(persist_dir=self.tmp_dir, dry_run=True, target_model="@cf/baai/bge-small-en-v1.5", provider="hf-inference")

        # 2) Dry run inspects counts cleanly
        dry = migrate_chroma_to_qdrant(persist_dir=self.tmp_dir, dry_run=True, target_model="@cf/baai/bge-small-en-v1.5", provider="cloudflare")
        self.assertTrue(dry["success"])
        self.assertEqual(dry["collections"][COLLECTION_RAG_BGE_SMALL]["source_count"], 2)

        # 3) Resumable migration via mocked Cloudflare HTTP client
        cf_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "success": True,
                        "result": {
                            "shape": [len(json.loads(req.content.decode())["text"]), 384],
                            "data": [_cf_unit_vec(t, 384) for t in json.loads(req.content.decode())["text"]],
                        },
                    },
                )
            )
        )
        with patch("autohire_embeddings._get_sync_http_client", return_value=cf_client):
            report = migrate_chroma_to_qdrant(
                persist_dir=self.tmp_dir,
                qdrant_client=self.qclient,
                target_model="@cf/baai/bge-small-en-v1.5",
                provider="cloudflare",
                batch_size=1,
            )

        self.assertTrue(report["success"])
        self.assertTrue(report["validation"]["valid"])
        self.assertEqual(report["collections"][COLLECTION_RAG_BGE_SMALL]["provider"], "cloudflare")
        self.assertEqual(report["collections"][COLLECTION_RAG_BGE_SMALL]["qdrant_total"], 2)
        self.assertEqual(report["collections"][COLLECTION_JOBS_BGE_SMALL]["qdrant_total"], 1)
        self.assertEqual(report["collections"][COLLECTION_RESUMES_BGE_SMALL]["qdrant_total"], 1)

        # 4) Dedicated 384-d collections isolated: 768-d base and 384-d MiniLM not created in Qdrant, Chroma intact
        self.assertFalse(self.qclient.collection_exists(COLLECTION_RAG_BGE))
        self.assertFalse(self.qclient.collection_exists(COLLECTION_MINILM_LEGACY))
        chroma_health = autohire_chroma.get_chroma_health(self.tmp_dir)
        self.assertEqual(chroma_health["collections"][COLLECTION_RAG_BGE], 2)
        self.assertEqual(chroma_health["collections"][COLLECTION_MINILM_LEGACY], 1)

        # 5) Attempting to overwrite non-empty collection from different provider without allow_overwrite fails
        with patch.dict(os.environ, {"AUTOHIRE_EMBEDDING_PROVIDER": "hf-inference", "HF_EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5", "HF_TOKEN": "hf_x"}):
            with self.assertRaises(ValueError):
                migrate_chroma_to_qdrant(
                    persist_dir=self.tmp_dir,
                    qdrant_client=self.qclient,
                    target_model="BAAI/bge-small-en-v1.5",
                    provider="hf-inference",
                )

        # Validate-only succeeds
        val = validate_qdrant_migration(persist_dir=self.tmp_dir, qdrant_client=self.qclient, target_model="@cf/baai/bge-small-en-v1.5")
        self.assertTrue(val["valid"])


class TestCloudflareFastAPIAndPeakRSS(unittest.TestCase):
    def test_fastapi_e2e_routes_under_cloudflare_and_qdrant(self):
        import backendreal

        qclient = QdrantClient(location=":memory:")
        cf_sync = httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"success": True, "result": {"data": [_cf_unit_vec(t, 384) for t in json.loads(req.content.decode())["text"]]}},
                )
            )
        )
        cf_async = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"success": True, "result": {"data": [_cf_unit_vec(t, 384) for t in json.loads(req.content.decode())["text"]]}},
                )
            )
        )
        tmp_users = Path(tempfile.mkdtemp(prefix="autohire_cf_users_")) / "users.json"
        shutil.copy2(Path(__file__).resolve().parent / "users.json", tmp_users)
        orig_users = backendreal.USERS_JSON_PATH
        backendreal.USERS_JSON_PATH = tmp_users

        env_patch = {
            "AUTOHIRE_VECTOR_STORE": "qdrant",
            "QDRANT_URL": "https://qdrant-cf-test.invalid:6333",
            "QDRANT_API_KEY": "qdrant_test_key",
            "AUTOHIRE_EMBEDDING_PROVIDER": "cloudflare",
            "CLOUDFLARE_ACCOUNT_ID": "0123456789abcdef0123456789abcdef",
            "CLOUDFLARE_API_TOKEN": "cf_test_token",
            "CLOUDFLARE_EMBEDDING_MODEL": "@cf/baai/bge-small-en-v1.5",
            "AUTOHIRE_RAG_MIN_SIMILARITY": "0.1",
            "AUTOHIRE_JOB_MIN_SIMILARITY": "0.1",
            "AUTOHIRE_DB_BACKEND": "json",
            "AUTOHIRE_REDIS_ENABLED": "false",
        }
        try:
            autohire_embeddings.reset_external_http_clients()
            with patch.dict(os.environ, env_patch), patch(
                "autohire_qdrant.get_qdrant_client", return_value=qclient
            ), patch("autohire_embeddings._get_sync_http_client", return_value=cf_sync), patch(
                "autohire_embeddings._get_async_http_client", return_value=cf_async
            ):
                autohire_qdrant.upsert_qdrant_records(
                    COLLECTION_RAG_BGE_SMALL,
                    [
                        {
                            "id": "kb::cf_rag",
                            "text": "Cloudflare Workers AI bge-small-en-v1.5 RAG with FastAPI and Qdrant.",
                            "metadata": {"source_group": "rag", "category": "Engineering", "title": "CF RAG Guide"},
                        }
                    ],
                    client=qclient,
                )
                autohire_qdrant.upsert_qdrant_records(
                    COLLECTION_JOBS_BGE_SMALL,
                    [
                        {
                            "id": "catalog::cf_eng",
                            "text": "Backend Python FastAPI Engineer deploying Cloudflare AI and Qdrant.",
                            "metadata": {
                                "source_group": "jobs",
                                "category": "Engineering",
                                "domain": "Engineering",
                                "title": "Cloudflare AI Backend Engineer",
                                "company": "AutoHire Cloud",
                                "skills_csv": "python, fastapi, qdrant, cloudflare",
                            },
                        }
                    ],
                    client=qclient,
                )

                client = TestClient(backendreal.app)
                h = client.get("/health").json()
                self.assertEqual(h["embedding_model"], "@cf/baai/bge-small-en-v1.5")
                self.assertEqual(h["embedding_dimension"], 384)
                self.assertEqual(h["readiness"]["provider"], "cloudflare")
                self.assertIsNone(h["readiness"]["hf_provider"])

                chat = client.post("/api/chat", json={"query": "Cloudflare FastAPI Qdrant RAG"})
                self.assertEqual(chat.status_code, 200)
                self.assertEqual(chat.json()["embedding_dimension"], 384)
                self.assertGreaterEqual(len(chat.json()["retrieved_context"]), 1)

                opp = client.get("/api/opportunities/search?q=Cloudflare%20FastAPI%20Qdrant")
                self.assertEqual(opp.status_code, 200)
                self.assertGreaterEqual(opp.json().get("total", 0), 1)
        finally:
            backendreal.USERS_JSON_PATH = orig_users
            shutil.rmtree(tmp_users.parent, ignore_errors=True)
            autohire_embeddings.reset_external_http_clients()

    def test_realistic_workload_peak_rss_stays_under_512mb_without_torch(self):
        script = "\n".join(
            [
                "import json, os, sys, tempfile, psutil, httpx",
                "from pathlib import Path",
                "from unittest.mock import patch",
                "from fastapi.testclient import TestClient",
                "from qdrant_client import QdrantClient",
                "import backendreal, autohire_embeddings, autohire_qdrant",
                "from autohire_vector_common import COLLECTION_JOBS_BGE_SMALL, COLLECTION_RAG_BGE_SMALL",
                "qclient = QdrantClient(location=':memory:')",
                "cf_client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={'success': True, 'result': {'data': [[1.0] + [0.0]*383 for _ in json.loads(req.content.decode())['text']]}})))",
                "tmp_u = Path(tempfile.mkdtemp()) / 'users.json'",
                "tmp_u.write_text('[]', encoding='utf-8')",
                "backendreal.USERS_JSON_PATH = tmp_u",
                "with patch('autohire_qdrant.get_qdrant_client', return_value=qclient), patch('autohire_embeddings._get_sync_http_client', return_value=cf_client):",
                "  autohire_qdrant.upsert_qdrant_records(COLLECTION_RAG_BGE_SMALL, [{'id':'kb::1','text':'Python FastAPI RAG Qdrant guide','metadata':{'source_group':'rag','category':'Engineering'}}], client=qclient)",
                "  autohire_qdrant.upsert_qdrant_records(COLLECTION_JOBS_BGE_SMALL, [{'id':'job::1','text':'Python Backend Engineer Qdrant','metadata':{'source_group':'jobs','category':'Engineering','skills_csv':'python,fastapi'}}], client=qclient)",
                "  c = TestClient(backendreal.app)",
                "  assert c.get('/health').status_code == 200",
                "  assert c.get('/api/jobs').status_code == 200",
                "  assert c.post('/api/chat', json={'query': 'Python FastAPI RAG'}).status_code == 200",
                "  assert c.get('/api/opportunities/search?q=Python%20Backend').status_code == 200",
                "  assert c.post('/api/analyzer', data={'resume_text': 'Jane Doe\\njane@example.com\\nSKILLS\\nPython, FastAPI, SQL\\nEXPERIENCE\\nSoftware Engineer (2023 - Present)'}).status_code == 200",
                "rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)",
                "print(json.dumps({'peak_rss_mb': rss_mb, 'torch_loaded': 'torch' in sys.modules, 'st_loaded': 'sentence_transformers' in sys.modules, 'chromadb_loaded': 'chromadb' in sys.modules, 'faiss_loaded': 'faiss' in sys.modules}))",
            ]
        )
        env = {
            **os.environ,
            "AUTOHIRE_EMBEDDING_PROVIDER": "cloudflare",
            "CLOUDFLARE_ACCOUNT_ID": "0123456789abcdef0123456789abcdef",
            "CLOUDFLARE_API_TOKEN": "cf_dummy_test",
            "CLOUDFLARE_EMBEDDING_MODEL": "@cf/baai/bge-small-en-v1.5",
            "AUTOHIRE_VECTOR_STORE": "qdrant",
            "QDRANT_URL": "https://qdrant-cf.invalid:6333",
            "QDRANT_API_KEY": "dummy",
            "AUTOHIRE_DB_BACKEND": "json",
            "AUTOHIRE_REDIS_ENABLED": "false",
        }
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertFalse(payload["torch_loaded"])
        self.assertFalse(payload["st_loaded"])
        self.assertFalse(payload["chromadb_loaded"])
        self.assertFalse(payload["faiss_loaded"])
        self.assertLess(payload["peak_rss_mb"], 512.0)


class TestLiveCloudflareWorkersAI(unittest.TestCase):
    """Optional live Cloudflare Workers AI verification using real .env credentials."""

    @unittest.skipUnless(
        bool(os.getenv("CLOUDFLARE_API_TOKEN") and os.getenv("CLOUDFLARE_ACCOUNT_ID")),
        "CLOUDFLARE_API_TOKEN or CLOUDFLARE_ACCOUNT_ID not configured",
    )
    def test_live_cloudflare_token_and_embedding_probe(self):
        with patch.dict(
            os.environ,
            {
                "AUTOHIRE_EMBEDDING_PROVIDER": "cloudflare",
                "CLOUDFLARE_EMBEDDING_MODEL": "@cf/baai/bge-small-en-v1.5",
                "AUTOHIRE_BGE_MAX_RETRIES": "1",
            },
        ):
            autohire_embeddings.reset_external_http_clients()
            auth = autohire_embeddings.verify_cloudflare_authentication()
            self.assertTrue(auth["authenticated"], f"Cloudflare token verify failed: {auth}")

            if auth["account_id_valid_format"]:
                vec = autohire_embeddings.embed_bge_query("Python FastAPI developer with Qdrant RAG experience")
                self.assertEqual(len(vec), 384)
                self.assertAlmostEqual(math.sqrt(sum(x * x for x in vec)), 1.0, places=2)
            else:
                with self.assertRaises(RuntimeError) as ctx:
                    autohire_embeddings.embed_bge_query("Python FastAPI probe")
                msg = str(ctx.exception)
                self.assertIn("404", msg)
                self.assertNotIn(os.environ["CLOUDFLARE_API_TOKEN"], msg)
                self.assertNotIn(os.environ["CLOUDFLARE_ACCOUNT_ID"], msg)


if __name__ == "__main__":
    unittest.main()
