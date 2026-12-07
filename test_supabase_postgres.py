"""Integration and unit tests for Supabase PostgreSQL (SQLAlchemy + psycopg 3), session lifecycle, persistence, and failure handling."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv
from fastapi.testclient import TestClient
from sqlalchemy import text

import database
import migrate_json_to_supabase
from database import (
    SessionLocal,
    check_database_health,
    get_db,
    is_database_configured,
    parse_database_url,
    reset_db_engine,
    sanitize_db_error,
    session_scope,
)
from models import AnalysisHistory, JobApplication, ResumeRecord, UserAccount
from repositories import AnalysisRepository, ResumeRepository, UserRepository

load_dotenv()


class TestDatabaseConfigAndFailureHandling(unittest.TestCase):
    def tearDown(self):
        reset_db_engine()

    def test_url_normalization_ssl_and_secret_redaction(self):
        url_obj, c_args, meta = parse_database_url(
            "postgresql://postgres.proj:p%40ss%23word@aws-0-ap-northeast-2.pooler.supabase.com:5432/postgres"
        )
        self.assertEqual(url_obj.drivername, "postgresql+psycopg")
        self.assertEqual(url_obj.password, "p@ss#word")
        self.assertEqual(c_args["sslmode"], "require")
        self.assertTrue(meta["ssl_required"])
        self.assertTrue(meta["session_pooler"])

        redacted = sanitize_db_error(RuntimeError("failed postgresql+psycopg://user:SuperSecretPass@db.host:5432/postgres"))
        self.assertNotIn("SuperSecretPass", redacted)
        self.assertIn("://***@", redacted)

    def test_database_failure_handling_and_health_diagnostics(self):
        import backendreal

        bad_dsn = "postgresql://postgres:VerySecretPassword123@127.0.0.1:59999/postgres"
        reset_db_engine()
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": bad_dsn,
                "AUTOHIRE_DB_BACKEND": "postgres",
                "AUTOHIRE_DB_CONNECT_TIMEOUT": "2",
                "AUTOHIRE_DIAGNOSTICS_TOKEN": "diag_secret_token",
            },
        ):
            reset_db_engine()
            health = check_database_health()
            self.assertFalse(health["connected"])
            self.assertIsNotNone(health["error"])
            self.assertNotIn("VerySecretPassword123", str(health))

            client = TestClient(backendreal.app)
            r_unauth = client.get("/health/db")
            self.assertEqual(r_unauth.status_code, 403)

            r_diag = client.get("/health/db", headers={"X-Diagnostics-Token": "diag_secret_token"})
            self.assertEqual(r_diag.status_code, 503)
            diag_json = r_diag.json()
            self.assertEqual(diag_json["status"], "unavailable")
            self.assertNotIn("VerySecretPassword123", json.dumps(diag_json))

            r_login = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "pw"})
            self.assertEqual(r_login.status_code, 503)
            self.assertNotIn("VerySecretPassword123", r_login.text)
        reset_db_engine()

    def test_isolated_sqlite_migration_dry_run_and_roundtrip(self):
        tmp_dir = Path(tempfile.mkdtemp(prefix="autohire_sql_mig_"))
        try:
            users_file = tmp_dir / "users.json"
            apps_file = tmp_dir / "applications.json"
            users_payload = [
                {
                    "id": "u_test_1",
                    "name": "Migration Tester",
                    "email": "mig.tester@example.com",
                    "passwordSalt": "abcd",
                    "passwordHash": "1234",
                    "profile": {"fullName": "Migration Tester", "emailAddress": "mig.tester@example.com", "preferredDomain": "ai"},
                }
            ]
            apps_payload = [{"company": "AutoHire", "title": "SDE", "apply_link": "https://example.com"}]
            users_file.write_text(json.dumps(users_payload), encoding="utf-8")
            apps_file.write_text(json.dumps(apps_payload), encoding="utf-8")

            dry = migrate_json_to_supabase.migrate_json_to_postgres(
                users_path=users_file, applications_path=apps_file, dry_run=True
            )
            self.assertTrue(dry["success"])
            self.assertEqual(dry["source_users_count"], 1)

            db_path = tmp_dir / "local_test.db"
            reset_db_engine()
            with patch.dict(os.environ, {"DATABASE_URL": f"sqlite:///{db_path.as_posix()}", "AUTOHIRE_DB_BACKEND": "postgres"}):
                reset_db_engine()
                res1 = migrate_json_to_supabase.migrate_json_to_postgres(users_path=users_file, applications_path=apps_file)
                self.assertTrue(res1["success"])
                self.assertEqual(res1["users_upserted"], 1)
                self.assertEqual(res1["applications_inserted"], 1)

                # Re-running migration must remain idempotent and never mutate source JSON
                res2 = migrate_json_to_supabase.migrate_json_to_postgres(users_path=users_file, applications_path=apps_file)
                self.assertTrue(res2["success"])
                self.assertEqual(res2["applications_inserted"], 0)
                self.assertEqual(res2["applications_skipped"], 1)
                self.assertEqual(json.loads(users_file.read_text(encoding="utf-8")), users_payload)
        finally:
            reset_db_engine()
            shutil.rmtree(tmp_dir, ignore_errors=True)


@unittest.skipUnless(is_database_configured(), "Live Supabase DATABASE_URL required for PostgreSQL tests")
class TestLiveSupabasePostgreSQL(unittest.TestCase):
    def setUp(self):
        reset_db_engine()
        self.test_tag = uuid.uuid4().hex[:10]
        self.test_email = f"pg_verify_{self.test_tag}@example.com"
        # Ensure idempotent DDL exists cleanly without altering existing tables/data
        migrate_json_to_supabase.apply_sql_migration()

    def tearDown(self):
        try:
            with session_scope() as db:
                db.query(AnalysisHistory).filter(AnalysisHistory.email == self.test_email).delete(synchronize_session=False)
                db.query(ResumeRecord).filter(ResumeRecord.email == self.test_email).delete(synchronize_session=False)
                db.query(JobApplication).filter(JobApplication.candidate_email == self.test_email).delete(synchronize_session=False)
                db.query(UserAccount).filter(UserAccount.email == self.test_email).delete(synchronize_session=False)
        except Exception:
            pass
        reset_db_engine()

    def test_01_live_postgresql_connectivity_and_health_endpoint(self):
        import backendreal

        health = check_database_health()
        self.assertTrue(health["connected"], f"Database health failed: {health}")
        self.assertEqual(health["dialect"], "postgresql+psycopg")
        self.assertTrue(health["ssl_required"])

        client = TestClient(backendreal.app)
        res = client.get("/health/db")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["database"]["connected"])
        self.assertIn("users", body["table_counts"])
        # Guarantee zero credentials appear anywhere in /health/db output
        serialized = json.dumps(body)
        self.assertNotIn("postgresql://", serialized)
        self.assertNotIn("postgres.", serialized)

    def test_02_session_creation_closure_and_rollback(self):
        db = SessionLocal()
        try:
            val = db.execute(text("SELECT 1")).scalar_one()
            self.assertEqual(val, 1)
        finally:
            db.close()

        # Verify FastAPI get_db() yields, handles exception rollback cleanly, and closes
        gen = get_db()
        session_obj = next(gen)
        self.assertTrue(session_obj.is_active)
        with self.assertRaises(RuntimeError):
            gen.throw(RuntimeError("simulated failure"))

        pool = database.get_engine().pool
        self.assertEqual(pool.checkedout(), 0)

    def test_03_user_resume_analysis_and_application_persistence_end_to_end(self):
        import backendreal

        # Avoid loading local PyTorch BGE model during DB persistence verification tests
        with patch.dict(os.environ, {"AUTOHIRE_DB_BACKEND": "postgres"}), patch(
            "backendreal.index_resume_chunks_to_chroma",
            return_value={"indexed": 1, "skipped": 0, "collection": "autohire_resumes_bge_base_v1"},
        ), patch(
            "backendreal.recommend_jobs_hybrid",
            return_value={"backend": "bge", "matches": [{"id": "job_1", "title": "Python AI Engineer", "match_score": 88}]},
        ):
            client = TestClient(backendreal.app)

            # 1. User registration & retrieval
            reg_res = client.post(
                "/api/auth/register",
                json={
                    "fullName": "Supabase Verify Candidate",
                    "emailAddress": self.test_email,
                    "mobileNumber": "9876543210",
                    "password": "PgTestPassword!99",
                    "userType": "student",
                    "experienceLevel": "fresher",
                    "preferredDomain": "ai",
                    "skills": "Python, FastAPI, PostgreSQL, SQLAlchemy",
                },
            )
            self.assertEqual(reg_res.status_code, 200)
            reg_body = reg_res.json()
            self.assertTrue(reg_body["success"])
            self.assertNotIn("passwordHash", json.dumps(reg_body["user"]))

            # Verify public profile list includes registered user cleanly
            prof_res = client.get("/api/auth/profiles")
            self.assertEqual(prof_res.status_code, 200)
            matched = [p for p in prof_res.json()["profiles"] if p["email"] == self.test_email]
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0]["name"], "Supabase Verify Candidate")

            # Verify wrong password rejected & valid password authenticated
            self.assertEqual(
                client.post("/api/auth/login", json={"email": self.test_email, "password": "wrong"}).status_code,
                401,
            )
            login_res = client.post("/api/auth/login", json={"email": self.test_email, "password": "PgTestPassword!99"})
            self.assertEqual(login_res.status_code, 200)
            self.assertEqual(login_res.json()["user"]["email"], self.test_email)

            # 2. Resume metadata persistence
            sample_resume = (
                f"SUPABASE VERIFY CANDIDATE\n"
                f"Email: {self.test_email}\n"
                f"Phone: +91 9876543210\n"
                f"Skills: Python, FastAPI, PostgreSQL, SQLAlchemy, Git\n"
                f"Education: B.Tech Computer Science\n"
                f"Experience: Built resilient FastAPI services backed by PostgreSQL reducing latency by 35%.\n"
            )
            parse_res = client.post(
                "/api/resume/parse-autofill",
                data={"resume_text": sample_resume},
            )
            self.assertEqual(parse_res.status_code, 200)
            parse_data = parse_res.json()
            self.assertTrue(parse_data["allow_autofill"])
            self.assertIn("resume_record_id", parse_data["telemetry"])

            with session_scope() as db:
                stored_resumes = ResumeRepository.list_by_email(db, self.test_email)
                self.assertGreaterEqual(len(stored_resumes), 1)
                self.assertIsNotNone(stored_resumes[0]["user_id"])

            # 3. Analysis history persistence & retrieval endpoint
            analyze_res = client.post(
                "/api/analyzer",
                data={"resume_text": sample_resume, "candidate_email": self.test_email},
            )
            self.assertEqual(analyze_res.status_code, 200)
            analyze_json = analyze_res.json()
            self.assertTrue(analyze_json["success"])
            self.assertIn("analysis_id", analyze_json)

            hist_res = client.get(f"/api/analysis/history?email={self.test_email}")
            self.assertEqual(hist_res.status_code, 200)
            hist_body = hist_res.json()
            self.assertGreaterEqual(hist_body["total"], 1)
            self.assertEqual(hist_body["history"][0]["ats_score"], analyze_json["ats_score"])

            # 4. Job application persistence
            apply_res = client.post(
                "/api/applications/apply",
                json={
                    "opportunity_id": f"opp_{self.test_tag}",
                    "opportunity_title": "Backend Engineer",
                    "organization": "AutoHire",
                    "candidate_name": "Supabase Verify Candidate",
                    "candidate_email": self.test_email,
                },
            )
            self.assertEqual(apply_res.status_code, 200)
            status_res = client.get(f"/api/applications/status?email={self.test_email}")
            self.assertEqual(status_res.status_code, 200)
            self.assertGreaterEqual(status_res.json()["total"], 1)


if __name__ == "__main__":
    unittest.main()
