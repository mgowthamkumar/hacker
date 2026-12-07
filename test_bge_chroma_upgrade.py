"""Comprehensive tests for BGE Base embeddings, persistent ChromaDB, RAG retrieval, rollback, and FastAPI endpoints."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from autohire_chroma import (
    COLLECTION_JOBS_BGE,
    COLLECTION_MINILM_LEGACY,
    COLLECTION_RAG_BGE,
    COLLECTION_RESUMES_BGE,
    get_active_vector_backend,
    get_chroma_client,
    get_chroma_health,
    get_or_create_collection,
    index_resume_chunks_to_chroma,
    query_collection,
    recommend_jobs_hybrid,
    retrieve_rag_context,
    switch_active_backend,
    upsert_records_with_embeddings,
)
from autohire_embeddings import (
    BGE_DIMENSION,
    BGE_MODEL_NAME,
    BGE_QUERY_INSTRUCTION,
    MINILM_DIMENSION,
    embed_bge_document,
    embed_bge_documents,
    embed_bge_query,
    embed_minilm_document,
    format_bge_query,
    get_bge_model,
    get_embedding_readiness,
)
from migrate_chroma_bge import run_migration, validate_migration


class BGEEmbeddingTests(unittest.TestCase):
    def test_singleton_reuse_and_caching(self):
        m1 = get_bge_model()
        m2 = get_bge_model()
        self.assertIs(m1, m2)
        status = get_embedding_readiness()
        self.assertTrue(status["primary_loaded"])
        self.assertEqual(status["primary_model"], BGE_MODEL_NAME)
        self.assertEqual(status["primary_dimension"], 768)

    def test_document_and_query_embeddings_768_normalized(self):
        doc_vecs = embed_bge_documents(
            [
                "Senior Python backend engineer building FastAPI and ChromaDB pipelines.",
                "UI/UX Designer skilled in Figma, Illustrator, and WCAG accessibility.",
            ]
        )
        self.assertEqual(len(doc_vecs), 2)
        for vec in doc_vecs:
            self.assertEqual(len(vec), BGE_DIMENSION)
            norm = math.sqrt(sum(x * x for x in vec))
            self.assertAlmostEqual(norm, 1.0, places=3)

        formatted = format_bge_query("Python FastAPI vector search")
        self.assertTrue(formatted.startswith(BGE_QUERY_INSTRUCTION))
        self.assertEqual(format_bge_query(formatted), formatted)

        q_vec = embed_bge_query("Python FastAPI vector search")
        self.assertEqual(len(q_vec), BGE_DIMENSION)
        q_norm = math.sqrt(sum(x * x for x in q_vec))
        self.assertAlmostEqual(q_norm, 1.0, places=3)

    def test_empty_and_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            embed_bge_document("")
        with self.assertRaises(ValueError):
            embed_bge_document("   \n\t  ")
        with self.assertRaises(ValueError):
            embed_bge_query("")
        with self.assertRaises(ValueError):
            embed_bge_documents(None)  # type: ignore[arg-type]
        self.assertEqual(embed_bge_documents([]), [])


class ChromaDBIsolationAndMigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="autohire_chroma_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_collection_creation_dedup_dimension_guard_and_rollback(self):
        rag_col = get_or_create_collection(COLLECTION_RAG_BGE, persist_dir=self.tmp_dir)
        legacy_col = get_or_create_collection(COLLECTION_MINILM_LEGACY, persist_dir=self.tmp_dir)
        self.assertEqual((rag_col.metadata or {}).get("hnsw:space"), "cosine")
        self.assertEqual((legacy_col.metadata or {}).get("hnsw:space"), "cosine")

        sample_docs = [
            {
                "id": "policy::logout",
                "text": "The system logout policy requires clearing local storage and invalidating session tokens.",
                "metadata": {"category": "Security", "category_lower": "security", "password": "MUST_BE_STRIPPED"},
            },
            {
                "id": "guide::rag",
                "text": "Build Retrieval-Augmented Generation pipelines with Python, FastAPI, ChromaDB, and BGE embeddings.",
                "metadata": {"category": "Engineering", "category_lower": "engineering"},
            },
        ]
        res1 = upsert_records_with_embeddings(COLLECTION_RAG_BGE, sample_docs, persist_dir=self.tmp_dir)
        self.assertEqual(res1["inserted"], 2)
        self.assertEqual(res1["total"], 2)

        # Duplicate ID + identical content must skip cleanly
        res2 = upsert_records_with_embeddings(COLLECTION_RAG_BGE, sample_docs, persist_dir=self.tmp_dir)
        self.assertEqual(res2["inserted"], 0)
        self.assertEqual(res2["skipped"], 2)
        self.assertEqual(res2["total"], 2)

        # Verify sensitive metadata keys were stripped before persistence
        stored = rag_col.get(ids=["policy::logout"], include=["metadatas", "embeddings"])
        meta = (stored.get("metadatas") or [{}])[0]
        self.assertNotIn("password", meta)
        self.assertEqual(meta.get("embedding_dimension"), 768)
        embs = stored.get("embeddings")
        self.assertIsNotNone(embs)
        self.assertEqual(len(embs[0]), 768)

        # Dimension mixing refusal: 384-d vector must fail on 768-d collection and vice versa
        from autohire_chroma import _validate_collection_vectors

        v384 = embed_minilm_document("Sample text")
        self.assertEqual(len(v384), MINILM_DIMENSION)
        with self.assertRaises(ValueError):
            _validate_collection_vectors(COLLECTION_RAG_BGE, [v384])

        # Also test legacy collection + rollback switch without touching BGE records
        legacy_docs = [
            {**d, "metadata": {**d["metadata"], "source_group": "rag"}}
            for d in sample_docs
        ]
        legacy_res = upsert_records_with_embeddings(COLLECTION_MINILM_LEGACY, legacy_docs, persist_dir=self.tmp_dir)
        self.assertEqual(legacy_res["total"], 2)

        switch_active_backend("bge", persist_dir=self.tmp_dir, verified=True)
        bge_hits = retrieve_rag_context(
            "How does user session logout work?",
            collection_key="rag",
            top_k=2,
            min_similarity=0.30,
            persist_dir=self.tmp_dir,
        )
        self.assertEqual(bge_hits["backend"], "bge")
        self.assertEqual(bge_hits["collection"], COLLECTION_RAG_BGE)
        self.assertEqual(bge_hits["matches"][0]["id"], "policy::logout")

        # Irrelevant query filtered cleanly by similarity threshold
        irr = retrieve_rag_context(
            "best chocolate chip pancake breakfast syrup recipe",
            collection_key="rag",
            top_k=2,
            min_similarity=0.50,
            persist_dir=self.tmp_dir,
        )
        self.assertEqual(irr["matches"], [])

        # Rollback preserves BGE collection count and routes retrieval to autohire_minilm_v1
        switch_active_backend("minilm", persist_dir=self.tmp_dir, verified=False)
        minilm_hits = retrieve_rag_context(
            "How does user session logout work?",
            collection_key="rag",
            top_k=2,
            min_similarity=0.15,
            persist_dir=self.tmp_dir,
        )
        self.assertEqual(minilm_hits["backend"], "minilm")
        self.assertEqual(minilm_hits["collection"], COLLECTION_MINILM_LEGACY)
        self.assertEqual(rag_col.count(), 2)

    def test_resume_chunk_indexing_and_hybrid_job_matching(self):
        jobs = [
            {
                "id": "job::ai_rag",
                "text": "Role: AI RAG Engineer. Skills: python, fastapi, chromadb, langchain, pytorch. Build semantic search and resume intelligence.",
                "metadata": {
                    "source_group": "jobs",
                    "title": "AI RAG Engineer",
                    "company": "AutoHire",
                    "category": "Engineering",
                    "domain": "Engineering & Computer Science",
                    "skills_csv": "python, fastapi, chromadb, langchain, pytorch",
                },
            },
            {
                "id": "job::ui_ux",
                "text": "Role: UI/UX Product Designer. Skills: figma, illustrator, photoshop. Design accessible mobile interfaces.",
                "metadata": {
                    "source_group": "jobs",
                    "title": "UI/UX Product Designer",
                    "company": "StudioX",
                    "category": "Arts",
                    "domain": "Arts, Design & Humanities",
                    "skills_csv": "figma, illustrator, photoshop",
                },
            },
        ]
        upsert_records_with_embeddings(COLLECTION_JOBS_BGE, jobs, persist_dir=self.tmp_dir)
        idx_res = index_resume_chunks_to_chroma(
            [{"chunk_id": "c1", "content": "Built RAG pipelines with Python, FastAPI, ChromaDB, PyTorch, and LangChain."}],
            candidate_name="Alex Candidate",
            email="alex@example.com",
            domain="Engineering & Computer Science",
            skills=["python", "fastapi", "chromadb"],
            persist_dir=self.tmp_dir,
        )
        self.assertEqual(idx_res["indexed"], 1)

        switch_active_backend("bge", persist_dir=self.tmp_dir, verified=True)
        rec = recommend_jobs_hybrid(
            raw_text="Engineered BGE embeddings and FastAPI RAG retrieval with Python and ChromaDB.",
            domain_name="Engineering & Computer Science",
            detected_skills=["python", "fastapi", "chromadb", "pytorch"],
            top_k=2,
            min_similarity=0.35,
            persist_dir=self.tmp_dir,
        )
        self.assertGreaterEqual(len(rec["matches"]), 1)
        self.assertEqual(rec["matches"][0]["title"], "AI RAG Engineer")
        self.assertIn("python", rec["matches"][0]["matched_skills"])

    def test_persistent_recovery_across_subprocesses(self):
        write_code = (
            "import os\n"
            "from autohire_chroma import COLLECTION_RAG_BGE, upsert_records_with_embeddings, switch_active_backend\n"
            "upsert_records_with_embeddings(COLLECTION_RAG_BGE, [{'id': 'persist::1', 'text': 'FastAPI BGE vector persistence survives process restart.', 'metadata': {'source_group': 'rag', 'category': 'Engineering', 'category_lower': 'engineering', 'title': 'Persistence Check'}}])\n"
            "switch_active_backend('bge', verified=True)\n"
        )
        read_code = (
            "import json\n"
            "from autohire_chroma import COLLECTION_RAG_BGE, get_chroma_health, retrieve_rag_context\n"
            "h = get_chroma_health()\n"
            "res = retrieve_rag_context('FastAPI BGE persistence restart', collection_key='rag', top_k=2, min_similarity=0.35)\n"
            "print(json.dumps({'health': h, 'ids': [m['id'] for m in res['matches']]}))\n"
        )
        env = {**os.environ, "AUTOHIRE_CHROMA_DIR": str(self.tmp_dir)}
        p1 = subprocess.run([sys.executable, "-c", write_code], env=env, capture_output=True, text=True, check=True)
        self.assertEqual(p1.returncode, 0)
        p2 = subprocess.run([sys.executable, "-c", read_code], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(p2.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["health"]["active_backend"], "bge")
        self.assertEqual(payload["health"]["collections"][COLLECTION_RAG_BGE], 1)
        self.assertEqual(payload["ids"][0], "persist::1")

    def test_railway_volume_data_dir_persists_users_and_chroma_across_restarts(self):
        vol_dir = self.tmp_dir / "railway_vol"
        chroma_dir = vol_dir / "chroma_db"
        boot1 = (
            "from fastapi.testclient import TestClient\n"
            "import backendreal\n"
            "with TestClient(backendreal.app) as c:\n"
            "    r1 = c.post('/api/auth/register', json={'fullName': 'Volume Persist User', 'emailAddress': 'vol.persist@example.com', 'password': 'VolPass123!'})\n"
            "    assert r1.status_code == 200, r1.text\n"
            "    r2 = c.post('/api/track_apply', json={'company': 'AutoHire', 'title': 'AI Engineer', 'apply_link': 'https://example.com'})\n"
            "    assert r2.status_code == 200, r2.text\n"
            "    r3 = c.post('/api/resume/parse-autofill', data={'resume_text': 'Name: Volume Persist User\\nEmail: vol.persist@example.com\\nPhone: +91 9876500000\\nSkills: Python, FastAPI, ChromaDB\\nEducation: B.Tech Computer Science\\nExperience: Built production RAG search.'})\n"
            "    assert r3.status_code == 200, r3.text\n"
        )
        boot2 = (
            "import json\n"
            "from fastapi.testclient import TestClient\n"
            "import backendreal\n"
            "with TestClient(backendreal.app) as c:\n"
            "    h = c.get('/health').json()\n"
            "    l = c.post('/api/auth/login', json={'email': 'vol.persist@example.com', 'password': 'VolPass123!'})\n"
            "    assert l.status_code == 200, l.text\n"
            "    apps = json.loads(backendreal.APPLICATIONS_JSON_PATH.read_text(encoding='utf-8'))\n"
            "    print(json.dumps({'health_resumes': h['chroma']['collections']['autohire_resumes_bge_base_v1'], 'health_jobs': h['chroma']['collections']['autohire_jobs_bge_base_v1'], 'apps': len(apps), 'login_ok': l.json()['success']}))\n"
        )
        env = {
            **os.environ,
            "AUTOHIRE_DATA_DIR": str(vol_dir),
            "AUTOHIRE_CHROMA_DIR": str(chroma_dir),
            "AUTOHIRE_PRELOAD_MODEL": "false",
            "AUTOHIRE_DB_BACKEND": "json",
        }
        subprocess.run([sys.executable, "-c", boot1], env=env, capture_output=True, text=True, check=True)
        p2 = subprocess.run([sys.executable, "-c", boot2], env=env, capture_output=True, text=True, check=True)
        res = json.loads(p2.stdout.strip().splitlines()[-1])
        self.assertTrue(res["login_ok"])
        self.assertGreaterEqual(res["health_jobs"], 1200)
        self.assertGreaterEqual(res["health_resumes"], 16)
        self.assertEqual(res["apps"], 1)


class ProductionChromaAndFastAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Verify production ChromaDB exists cleanly without mutating user files
        cls.chroma_health = get_chroma_health()

    def test_production_collections_exist_with_bge_and_rollback(self):
        cols = self.chroma_health["collections"]
        self.assertGreaterEqual(cols.get(COLLECTION_MINILM_LEGACY, 0), 1400)
        self.assertGreaterEqual(cols.get(COLLECTION_RAG_BGE, 0), 230)
        self.assertGreaterEqual(cols.get(COLLECTION_JOBS_BGE, 0), 1100)
        self.assertGreaterEqual(cols.get(COLLECTION_RESUMES_BGE, 0), 8)

    def test_fastapi_main_app_app1_and_backendreal_endpoints(self):
        # Test only when active backend is switched cleanly to bge (or validate dynamic active dimension)
        active = get_active_vector_backend()
        expected_dim = 768 if active == "bge" else 384

        import main as main_mod
        import app1 as app1_mod
        import backendreal as backend_mod
        import app as app_mod

        main_client = TestClient(main_mod.app)
        h_main = main_client.get("/health")
        self.assertEqual(h_main.status_code, 200)
        self.assertEqual(h_main.json()["status"], "healthy")
        self.assertEqual(h_main.json()["embedding_dimension"], expected_dim)

        chat_res = main_client.post("/api/chat", json={"query": "logout policy session", "user_email": "alice@example.com"})
        self.assertEqual(chat_res.status_code, 200)
        self.assertTrue(len(chat_res.json()["retrieved_context"]) >= 1)
        self.assertEqual(chat_res.json()["embedding_dimension"], expected_dim)

        irr_res = main_client.post("/api/chat", json={"query": "chocolate pancake syrup recipe", "user_email": "alice@example.com"})
        self.assertEqual(irr_res.status_code, 200)
        if active == "bge":
            self.assertEqual(irr_res.json()["retrieved_context"], [])

        app1_client = TestClient(app1_mod.app)
        h_app1 = app1_client.get("/health")
        self.assertEqual(h_app1.status_code, 200)
        rag_q = app1_client.get("/api/rag/query", params={"q": "Docker Redis sharding microservices"})
        self.assertEqual(rag_q.status_code, 200)
        self.assertTrue(rag_q.json()["success"])
        self.assertGreaterEqual(len(rag_q.json()["matches"]), 1)

        sample_resume = (
            "Candidate Name: Priya Sharma\n"
            "Email: priya.sharma.dev@example.com\n"
            "Phone: +91 9876543210\n"
            "GitHub: https://github.com/priyasharma\n"
            "Career Objective: AI Software Engineer building RAG search with Python, FastAPI, ChromaDB, and PyTorch.\n"
            "Technical Skills: Python, FastAPI, ChromaDB, LangChain, PyTorch, SQL, Git, Docker\n"
            "Education: B.Tech Computer Science and Engineering\n"
            "Experience: Built scalable vector search services reducing retrieval latency by 35%.\n"
        )
        an_res = app1_client.post("/api/analyzer", data={"resume_text": sample_resume, "company_skills": "Python, FastAPI"})
        self.assertEqual(an_res.status_code, 200)
        an_data = an_res.json()
        self.assertTrue(an_data["is_valid_resume"])
        self.assertGreater(len(an_data["suggested_jobs"]), 0)

        # Isolate backendreal USERS_JSON_PATH and AUTOHIRE_CHROMA_DIR during write tests
        orig_users_path = backend_mod.USERS_JSON_PATH
        prev_chroma_env = os.environ.get("AUTOHIRE_CHROMA_DIR")
        tmp_users_dir = Path(tempfile.mkdtemp(prefix="autohire_users_test_"))
        try:
            tmp_users_file = tmp_users_dir / "users.json"
            shutil.copyfile(orig_users_path, tmp_users_file)
            backend_mod.USERS_JSON_PATH = tmp_users_file

            tmp_chroma_dir = tmp_users_dir / "chroma_tmp"
            sample_kb_doc = [{
                "id": "kb::logout",
                "text": "The system logout policy requires clearing local storage and invalidating session tokens.",
                "metadata": {"source_group": "rag", "title": "Logout Policy", "category": "Security", "category_lower": "security"},
            }]
            upsert_records_with_embeddings(COLLECTION_RAG_BGE, sample_kb_doc, persist_dir=tmp_chroma_dir)
            upsert_records_with_embeddings(COLLECTION_MINILM_LEGACY, sample_kb_doc, persist_dir=tmp_chroma_dir)
            switch_active_backend(active, persist_dir=tmp_chroma_dir, verified=(active == "bge"))
            os.environ["AUTOHIRE_CHROMA_DIR"] = str(tmp_chroma_dir)

            b_client = TestClient(backend_mod.app)
            h_back = b_client.get("/health")
            self.assertEqual(h_back.status_code, 200)
            self.assertIn("model_ready", h_back.json())

            b_chat = b_client.post("/api/chat", json={"query": "logout policy session", "user_email": "alice@example.com"})
            self.assertEqual(b_chat.status_code, 200)
            self.assertTrue(len(b_chat.json()["retrieved_context"]) >= 1)
            self.assertEqual(b_chat.json()["embedding_dimension"], expected_dim)

            b_search = b_client.get("/api/rag/search", params={"q": "logout policy session", "k": 2})
            self.assertEqual(b_search.status_code, 200)
            self.assertTrue(b_search.json()["success"])
            self.assertGreaterEqual(b_search.json()["count"], 1)

            b_courses = b_client.get("/api/courses", params={"query": "Computer"})
            self.assertEqual(b_courses.status_code, 200)
            self.assertGreater(b_courses.json()["total_courses"], 0)

            b_an = b_client.post("/api/analyzer", data={"resume_text": sample_resume, "company_skills": "Python, FastAPI"})
            self.assertEqual(b_an.status_code, 200)
            self.assertTrue(b_an.json()["is_valid_resume"])
            self.assertIn("curriculum_alignment", b_an.json())

            pf_res = b_client.post("/api/resume/parse-autofill", data={"resume_text": sample_resume})
            self.assertEqual(pf_res.status_code, 200)
            self.assertEqual(pf_res.json()["telemetry"]["vector_dimension"], expected_dim)

            app_client = TestClient(app_mod.app)
            aq = app_client.post("/api/rag/query", json={"query": "System logout policy", "top_k": 2})
            self.assertEqual(aq.status_code, 200)
            self.assertGreaterEqual(aq.json()["match_count"], 1)
        finally:
            backend_mod.USERS_JSON_PATH = orig_users_path
            if prev_chroma_env is None:
                os.environ.pop("AUTOHIRE_CHROMA_DIR", None)
            else:
                os.environ["AUTOHIRE_CHROMA_DIR"] = prev_chroma_env
            shutil.rmtree(tmp_users_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
