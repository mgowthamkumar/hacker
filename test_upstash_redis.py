"""Unit and integration tests for Upstash Redis integration, caching, OTP, sessions, rate limiting, and RAM."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv
from fastapi.testclient import TestClient

import autohire_redis

load_dotenv()


class _FakePipeline:
    """In-memory pipeline emulating redis-py transaction pipeline calls."""

    def __init__(self, fake_redis: "_FakeRedis"):
        self._r = fake_redis
        self._ops = []

    def incr(self, key: str):
        self._ops.append(lambda: self._r.incr(key))
        return self

    def expire(self, key: str, seconds: int):
        self._ops.append(lambda: self._r.expire(key, seconds))
        return self

    def pexpire(self, key: str, ms: int):
        self._ops.append(lambda: self._r.pexpire(key, ms))
        return self

    def delete(self, *keys: str):
        self._ops.append(lambda: self._r.delete(*keys))
        return self

    def set(self, key: str, value: str, ex: int | None = None):
        self._ops.append(lambda: self._r.set(key, value, ex=ex))
        return self

    def zremrangebyscore(self, key: str, min_score: float, max_score: float):
        self._ops.append(lambda: self._r.zremrangebyscore(key, min_score, max_score))
        return self

    def zcard(self, key: str):
        self._ops.append(lambda: self._r.zcard(key))
        return self

    def zadd(self, key: str, mapping: dict):
        self._ops.append(lambda: self._r.zadd(key, mapping))
        return self

    def execute(self):
        return [op() for op in self._ops]


class _FakeRedis:
    """Lightweight deterministic mock of redis.Redis for isolated unit tests."""

    def __init__(self):
        self.kv: dict[str, str] = {}
        self.expiries: dict[str, float] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.fail_ops: bool = False
        self.fail_reads: bool = False

    def _purge_if_expired(self, key: str):
        exp = self.expiries.get(key)
        if exp is not None and time.monotonic() >= exp:
            self.kv.pop(key, None)
            self.zsets.pop(key, None)
            self.expiries.pop(key, None)

    def _guard(self, is_read: bool = False):
        if self.fail_ops or (is_read and self.fail_reads):
            raise ConnectionError("Simulated Redis outage")

    def ping(self) -> bool:
        self._guard()
        return True

    def close(self) -> None:
        return None

    def get(self, key: str):
        self._guard(is_read=True)
        self._purge_if_expired(key)
        return self.kv.get(key)

    def mget(self, keys):
        self._guard(is_read=True)
        return [self.get(k) for k in keys]

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._guard()
        self.kv[key] = str(value)
        if ex is not None:
            self.expiries[key] = time.monotonic() + float(ex)
        return True

    def delete(self, *keys: str) -> int:
        self._guard()
        removed = 0
        for k in keys:
            if k in self.kv or k in self.zsets:
                removed += 1
            self.kv.pop(k, None)
            self.zsets.pop(k, None)
            self.expiries.pop(k, None)
        return removed

    def incr(self, key: str) -> int:
        self._guard()
        self._purge_if_expired(key)
        val = int(self.kv.get(key) or 0) + 1
        self.kv[key] = str(val)
        return val

    def expire(self, key: str, seconds: int) -> bool:
        self._guard()
        if key in self.kv or key in self.zsets:
            self.expiries[key] = time.monotonic() + float(seconds)
            return True
        return False

    def pexpire(self, key: str, ms: int) -> bool:
        return self.expire(key, ms / 1000.0)

    def ttl(self, key: str) -> int:
        self._guard(is_read=True)
        self._purge_if_expired(key)
        if key not in self.kv and key not in self.zsets:
            return -2
        exp = self.expiries.get(key)
        if exp is None:
            return -1
        return max(1, int(exp - time.monotonic() + 0.99))

    def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        self._guard()
        self._purge_if_expired(key)
        z = self.zsets.setdefault(key, {})
        drop = [m for m, s in z.items() if min_score <= s <= max_score]
        for m in drop:
            del z[m]
        return len(drop)

    def zcard(self, key: str) -> int:
        self._guard(is_read=True)
        self._purge_if_expired(key)
        return len(self.zsets.get(key, {}))

    def zadd(self, key: str, mapping: dict) -> int:
        self._guard()
        z = self.zsets.setdefault(key, {})
        added = 0
        for m, s in mapping.items():
            if m not in z:
                added += 1
            z[m] = float(s)
        return added

    def zrange(self, key: str, start: int, end: int, withscores: bool = False):
        self._guard(is_read=True)
        self._purge_if_expired(key)
        items = sorted(self.zsets.get(key, {}).items(), key=lambda x: x[1])
        sl = items[start : (None if end == -1 else end + 1)]
        return sl if withscores else [x[0] for x in sl]

    def pipeline(self, transaction: bool = True):
        return _FakePipeline(self)


class TestRedisConfigAndPooling(unittest.TestCase):
    def setUp(self):
        autohire_redis.reset_redis_client()
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "REDIS_URL",
                "AUTOHIRE_REDIS_ENABLED",
                "AUTOHIRE_CACHE_ENABLED",
                "AUTOHIRE_RATE_LIMIT_ENABLED",
            )
        }

    def tearDown(self):
        autohire_redis.reset_redis_client()
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_tls_validation_and_secret_redaction(self):
        with self.assertRaises(ValueError):
            autohire_redis.parse_redis_url_metadata("redis://default:top_secret_pw@demo.upstash.io:6379")

        with self.assertRaises(ValueError):
            autohire_redis.parse_redis_url_metadata("http://localhost:6379")

        meta = autohire_redis.parse_redis_url_metadata("rediss://default:top_secret_pw@demo.upstash.io:6379")
        self.assertTrue(meta["configured"])
        self.assertTrue(meta["tls"])
        self.assertEqual(meta["host"], "demo.upstash.io")
        self.assertEqual(meta["port"], 6379)

        err = autohire_redis.sanitize_redis_error("Connection failed to rediss://default:top_secret_pw@demo.upstash.io:6379")
        self.assertNotIn("top_secret_pw", err)
        self.assertIn("rediss://***@demo.upstash.io:6379", err)

    def test_singleton_connection_pool_reused_across_requests(self):
        os.environ["REDIS_URL"] = "rediss://default:secret_pw@unit-test.upstash.io:6379"
        os.environ["AUTOHIRE_REDIS_ENABLED"] = "true"

        created_pools = []

        class _MockPool:
            def disconnect(self):
                return None

        def fake_from_url(url, **kwargs):
            created_pools.append((url, kwargs))
            return _MockPool()

        with patch("redis.ConnectionPool.from_url", side_effect=fake_from_url), patch(
            "redis.Redis", side_effect=lambda connection_pool: object()
        ):
            c1 = autohire_redis.get_redis_client()
            c2 = autohire_redis.get_redis_client()
            c3 = autohire_redis.get_redis_client()

        self.assertIsNotNone(c1)
        self.assertIs(c1, c2)
        self.assertIs(c2, c3)
        self.assertEqual(len(created_pools), 1)
        self.assertEqual(created_pools[0][1]["ssl_cert_reqs"], "required")
        self.assertEqual(created_pools[0][1]["max_connections"], 10)

    def test_slim_backend_with_redis_stays_under_512mb(self):
        script = "\n".join(
            [
                "import json, os, sys, psutil",
                "import backendreal, autohire_redis",
                "rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)",
                "print(json.dumps({",
                "  'rss_mb': rss_mb,",
                "  'torch_loaded': 'torch' in sys.modules,",
                "  'st_loaded': 'sentence_transformers' in sys.modules,",
                "  'chromadb_loaded': 'chromadb' in sys.modules,",
                "  'redis_loaded': 'redis' in sys.modules or hasattr(autohire_redis, 'get_redis_client'),",
                "}))",
            ]
        )
        env = {
            **os.environ,
            "AUTOHIRE_EMBEDDING_PROVIDER": "hf-inference",
            "HF_PROVIDER": "hf-inference",
            "HF_EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
            "AUTOHIRE_VECTOR_STORE": "qdrant",
            "AUTOHIRE_DB_BACKEND": "json",
            "AUTOHIRE_REDIS_ENABLED": "true",
        }
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertFalse(payload["torch_loaded"])
        self.assertFalse(payload["st_loaded"])
        self.assertFalse(payload["chromadb_loaded"])
        self.assertLess(payload["rss_mb"], 512.0)


class TestRedisCacheOTPAndRateLimits(unittest.TestCase):
    def setUp(self):
        autohire_redis.reset_redis_client()
        self.fake = _FakeRedis()
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "REDIS_URL",
                "AUTOHIRE_REDIS_ENABLED",
                "AUTOHIRE_CACHE_ENABLED",
                "AUTOHIRE_RATE_LIMIT_ENABLED",
                "AUTOHIRE_OTP_TTL_SECONDS",
                "AUTOHIRE_OTP_COOLDOWN_SECONDS",
                "AUTOHIRE_OTP_MAX_ATTEMPTS",
            )
        }
        os.environ["REDIS_URL"] = "rediss://default:secret@mock.upstash.io:6379"
        os.environ["AUTOHIRE_REDIS_ENABLED"] = "true"
        os.environ["AUTOHIRE_CACHE_ENABLED"] = "true"
        os.environ["AUTOHIRE_RATE_LIMIT_ENABLED"] = "true"

    def tearDown(self):
        autohire_redis.reset_redis_client()
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_cache_strips_secrets_caps_size_invalidates_and_handles_outages(self):
        with patch("autohire_redis.get_redis_client", return_value=self.fake):
            ok = autohire_redis.cache_set_json(
                "analyzer",
                "doc1",
                {
                    "ats_score": 88,
                    "password": "secret",
                    "raw_resume_text": "SENSITIVE FULL RESUME TEXT",
                    "nested": {"token": "jwt_secret", "safe": "kept"},
                },
                60,
            )
            self.assertTrue(ok)
            got = autohire_redis.cache_get_json("analyzer", "doc1")
            self.assertEqual(got["ats_score"], 88)
            self.assertEqual(got["nested"], {"safe": "kept"})
            self.assertNotIn("password", got)
            self.assertNotIn("raw_resume_text", got)
            self.assertNotIn("token", got["nested"])

            # Oversized payload rejected without storing in Redis
            big_ok = autohire_redis.cache_set_json("analyzer", "big", {"blob": "x" * 300_000}, 60)
            self.assertFalse(big_ok)
            self.assertIsNone(autohire_redis.cache_get_json("analyzer", "big"))

            # Namespace invalidation bumps version cleanly without SCAN
            autohire_redis.invalidate_cache_namespace("analyzer")
            self.assertIsNone(autohire_redis.cache_get_json("analyzer", "doc1"))

            # Re-cache, simulate Redis outage during invalidation -> stale bypass blocks old read
            autohire_redis.cache_set_json("profiles", "p1", {"profiles": ["old"]}, 60)
            self.fake.fail_ops = True
            self.assertIsNone(autohire_redis.cache_get_json("profiles", "p1"))
            self.assertFalse(autohire_redis.invalidate_cache_namespace("profiles"))
            self.fake.fail_ops = False
            self.assertIsNone(autohire_redis.cache_get_json("profiles", "p1"))

    def test_otp_hashing_cooldown_single_use_attempts_and_fail_closed_on_outage(self):
        os.environ["AUTOHIRE_OTP_COOLDOWN_SECONDS"] = "30"
        os.environ["AUTOHIRE_OTP_MAX_ATTEMPTS"] = "3"

        with patch("autohire_redis.get_redis_client", return_value=self.fake):
            ch = autohire_redis.create_otp_challenge("Candidate@Example.com", purpose="login")
            self.assertTrue(ch["created"])
            self.assertEqual(ch["storage"], "redis")
            otp = ch["otp"]
            tok = ch["challenge_token"]

            # Ensure plaintext OTP is NEVER stored in Redis
            raw_stored = self.fake.kv[f"ah:v1:otp:ch:{tok}"]
            self.assertNotIn(otp, raw_stored)
            self.assertNotIn("candidate@example.com", raw_stored)

            # Resend cooldown blocks rapid repeat
            cd = autohire_redis.create_otp_challenge("candidate@example.com", purpose="login")
            self.assertFalse(cd["created"])
            self.assertTrue(cd["rate_limited"])

            # Wrong attempts count down and lock out on attempt 3
            r1 = autohire_redis.verify_otp_challenge("000000", challenge_token=tok, email="candidate@example.com")
            self.assertFalse(r1["valid"])
            self.assertEqual(r1["status_code"], 400)

            # Valid verification succeeds ONCE and deletes challenge
            ok = autohire_redis.verify_otp_challenge(otp, challenge_token=tok, email="candidate@example.com")
            self.assertTrue(ok["valid"])
            reuse = autohire_redis.verify_otp_challenge(otp, challenge_token=tok, email="candidate@example.com")
            self.assertFalse(reuse["valid"])

            # Exceeding max attempts locks challenge cleanly
            self.fake.kv.clear()
            ch2 = autohire_redis.create_otp_challenge("lockout@example.com", purpose="login")
            for _ in range(3):
                last = autohire_redis.verify_otp_challenge("999999", challenge_token=ch2["challenge_token"])
            self.assertFalse(last["valid"])
            self.assertEqual(last["status_code"], 429)

            # Fail closed on Redis outage (never bypasses OTP!)
            self.fake.fail_ops = True
            with self.assertRaises(autohire_redis.RedisUnavailableError):
                autohire_redis.create_otp_challenge("outage@example.com", purpose="login")
            with self.assertRaises(autohire_redis.RedisUnavailableError):
                autohire_redis.verify_otp_challenge("123456", challenge_token="any")

    def test_sessions_and_sliding_window_rate_limit_with_non_bypass_fallback(self):
        with patch("autohire_redis.get_redis_client", return_value=self.fake):
            tok = autohire_redis.create_session_token("u1", "user@example.com", "Test User", ttl_seconds=600)
            self.assertIsNotNone(tok)
            info = autohire_redis.get_session_data(tok)
            self.assertEqual(info["email"], "user@example.com")
            self.assertTrue(autohire_redis.revoke_session_token(tok))
            self.assertIsNone(autohire_redis.get_session_data(tok))

            # Rate limiting in Redis mode
            for i in range(3):
                r = autohire_redis.check_rate_limit("auth", "1.2.3.4", limit=3, window_seconds=60)
                self.assertTrue(r["allowed"])
                self.assertEqual(r["mode"], "redis")
            blocked = autohire_redis.check_rate_limit("auth", "1.2.3.4", limit=3, window_seconds=60)
            self.assertFalse(blocked["allowed"])
            self.assertGreaterEqual(blocked["retry_after"], 1)

            # Redis error falls back to bounded in-memory sliding window (never silently bypassed!)
            self.fake.fail_ops = True
            for _ in range(2):
                m = autohire_redis.check_rate_limit("search", "5.6.7.8", limit=2, window_seconds=60)
                self.assertTrue(m["allowed"])
                self.assertEqual(m["mode"], "memory-fallback")
            m_blocked = autohire_redis.check_rate_limit("search", "5.6.7.8", limit=2, window_seconds=60)
            self.assertFalse(m_blocked["allowed"])
            self.assertEqual(m_blocked["mode"], "memory-fallback")


class TestFastAPIRedisIntegration(unittest.TestCase):
    def test_fastapi_caching_invalidation_otp_sessions_health_and_rate_limit(self):
        import backendreal

        fake = _FakeRedis()
        tmp_users = Path(tempfile.mkdtemp(prefix="autohire_redis_users_")) / "users.json"
        shutil.copy2(Path(__file__).resolve().parent / "users.json", tmp_users)
        orig_users = backendreal.USERS_JSON_PATH
        backendreal.USERS_JSON_PATH = tmp_users

        env_patch = {
            "REDIS_URL": "rediss://default:secret@mock.upstash.io:6379",
            "AUTOHIRE_REDIS_ENABLED": "true",
            "AUTOHIRE_CACHE_ENABLED": "true",
            "AUTOHIRE_RATE_LIMIT_ENABLED": "true",
            "AUTOHIRE_RL_AUTH_PER_MIN": "50",
            "AUTOHIRE_RL_SEARCH_PER_MIN": "4",
            "AUTOHIRE_RL_OTP_LIMIT": "10",
            "AUTOHIRE_EMBEDDING_PROVIDER": "local",
            "AUTOHIRE_VECTOR_STORE": "chroma",
            "AUTOHIRE_DB_BACKEND": "json",
            "AUTOHIRE_DIAGNOSTICS_TOKEN": "diag_secret_token",
            "AUTOHIRE_EXPOSE_DEV_OTP": "true",
            "AUTOHIRE_ALLOW_DEV_OTP_WITHOUT_SMTP": "false",
        }

        rag_calls = {"count": 0}

        def fake_rag(query, collection_key="rag", top_k=5, min_similarity=None, category=None):
            rag_calls["count"] += 1
            return {
                "backend": "bge",
                "collection": "autohire_rag_bge_small_v1",
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "embedding_dimension": 384,
                "vector_store": "qdrant",
                "retrieved_context": [f"Chunk for {query}"],
                "matches": [
                    {
                        "id": "course::python_rag",
                        "text": f"Course passage for {query}",
                        "similarity": 0.92,
                        "metadata": {"category": category or "Engineering", "title": "Applied RAG"},
                    }
                ],
            }

        try:
            with patch.dict(os.environ, env_patch), patch(
                "autohire_redis.get_redis_client", return_value=fake
            ), patch("backendreal.retrieve_rag_context", side_effect=fake_rag), patch(
                "backendreal._send_otp_email_sync", return_value=(True, "sent")
            ):
                client = TestClient(backendreal.app)

                # 1. Health endpoints (/health & protected /health/redis)
                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertTrue(r_health.json()["redis"]["connected"])

                self.assertEqual(client.get("/health/redis").status_code, 403)
                r_rhealth = client.get("/health/redis", headers={"X-Diagnostics-Token": "diag_secret_token"})
                self.assertEqual(r_rhealth.status_code, 200)
                self.assertEqual(r_rhealth.json()["status"], "ok")

                # 2. RAG Chat caches response cleanly WITHOUT leaking caller email across users
                c1 = client.post("/api/chat", json={"query": "Redis caching guide", "user_email": "alice@example.com"})
                c2 = client.post("/api/chat", json={"query": "Redis caching guide", "user_email": "bob@example.com"})
                self.assertEqual(c1.status_code, 200)
                self.assertEqual(c2.status_code, 200)
                self.assertEqual(c1.json()["user"], "alice@example.com")
                self.assertEqual(c2.json()["user"], "bob@example.com")
                self.assertEqual(rag_calls["count"], 1)

                # 3. Course semantic search & analyzer cache cleanly
                s1 = client.get("/api/courses/semantic-search?q=Python%20Vector%20Course")
                s2 = client.get("/api/courses/semantic-search?q=Python%20Vector%20Course")
                self.assertEqual(s1.status_code, 200)
                self.assertEqual(s2.status_code, 200)
                self.assertEqual(rag_calls["count"], 2)

                # Rate limit kicks in cleanly on search route (limit=4 above)
                r_rl = client.get("/api/courses/semantic-search?q=Python%20Vector%20Course")
                self.assertEqual(r_rl.status_code, 429)
                self.assertIn("Retry-After", r_rl.headers)

                # 4. Profiles cache hits, then write invalidation clears stale cache after registration
                p1 = client.get("/api/auth/profiles").json()
                before_total = p1["total"]
                reg = client.post(
                    "/api/auth/register",
                    json={
                        "fullName": "Redis Cache Tester",
                        "email": "redis.tester@example.com",
                        "password": "StrongPassword123!",
                    },
                )
                self.assertEqual(reg.status_code, 200)
                p2 = client.get("/api/auth/profiles").json()
                self.assertEqual(p2["total"], before_total + 1)

                # 5. Analyzer caches without storing raw resume text in Redis
                resume_body = (
                    "Redis Cache Tester\nredis.tester@example.com\n"
                    "SUMMARY\nSenior Python FastAPI engineer with Upstash Redis and Qdrant experience.\n"
                    "SKILLS\nPython, FastAPI, Redis, Qdrant, PostgreSQL\n"
                    "EXPERIENCE\nBackend Engineer - AutoHire Labs (2023 - Present)\n"
                )
                a1 = client.post("/api/analyzer", data={"resume_text": resume_body})
                a2 = client.post("/api/analyzer", data={"resume_text": resume_body})
                self.assertEqual(a1.status_code, 200)
                self.assertEqual(a1.json()["total_score"], a2.json()["total_score"])
                all_redis_text = " ".join(fake.kv.values())
                self.assertNotIn("Senior Python FastAPI engineer with Upstash", all_redis_text)
                self.assertNotIn("StrongPassword123!", all_redis_text)

                # 6. Login issues sessionToken -> /api/auth/session -> /api/auth/logout revokes it
                login_res = client.post(
                    "/api/auth/login",
                    json={"email": "redis.tester@example.com", "password": "StrongPassword123!"},
                )
                self.assertEqual(login_res.status_code, 200)
                stoken = login_res.json().get("sessionToken")
                self.assertTrue(bool(stoken))
                self.assertEqual(
                    client.get("/api/auth/session", headers={"Authorization": f"Bearer {stoken}"}).status_code,
                    200,
                )
                self.assertEqual(
                    client.post("/api/auth/logout", headers={"Authorization": f"Bearer {stoken}"}).status_code,
                    200,
                )
                self.assertEqual(
                    client.get("/api/auth/session", headers={"Authorization": f"Bearer {stoken}"}).status_code,
                    401,
                )

                # 7. OTP challenge send -> verify -> single-use enforcement -> fail-closed 503 on outage
                otp_req = client.post("/api/auth/send-otp", json={"email": "redis.tester@example.com"})
                self.assertEqual(otp_req.status_code, 200)
                dev_otp = otp_req.json()["devOtp"]
                ctok = otp_req.json()["challengeToken"]

                ver = client.post(
                    "/api/auth/verify-otp",
                    json={"email": "redis.tester@example.com", "otp": dev_otp, "challengeToken": ctok},
                )
                self.assertEqual(ver.status_code, 200)
                self.assertTrue(ver.json()["verified"])
                self.assertTrue(bool(ver.json().get("sessionToken")))

                fake.fail_ops = True
                self.assertEqual(
                    client.post("/api/auth/verify-otp", json={"otp": dev_otp, "challengeToken": ctok}).status_code,
                    503,
                )
        finally:
            backendreal.USERS_JSON_PATH = orig_users
            shutil.rmtree(tmp_users.parent, ignore_errors=True)
            autohire_redis.reset_redis_client()


class TestLiveUpstashRedis(unittest.TestCase):
    """Non-destructive live Upstash Redis TLS connectivity & round-trip test."""

    @unittest.skipUnless(bool(os.getenv("REDIS_URL")), "REDIS_URL not configured")
    def test_live_upstash_tls_ping_and_temp_key_cleanup(self):
        autohire_redis.reset_redis_client()
        ns = "live_unit_test_ns"
        key = autohire_redis.make_cache_key("probe", time.time())
        try:
            health = autohire_redis.check_redis_health(force_ping=True)
            self.assertTrue(health["connected"], f"Upstash PING failed: {health}")
            self.assertTrue(health["tls"])

            ok = autohire_redis.cache_set_json(ns, key, {"status": "ok", "password": "strip_me"}, 30)
            self.assertTrue(ok)
            got = autohire_redis.cache_get_json(ns, key)
            self.assertEqual(got, {"status": "ok"})
            autohire_redis.invalidate_cache_namespace(ns)
            self.assertIsNone(autohire_redis.cache_get_json(ns, key))
        finally:
            client = autohire_redis.get_redis_client()
            if client is not None:
                try:
                    client.delete(autohire_redis._ns_ver_key(ns), autohire_redis._cache_data_key(ns, key))
                except Exception:
                    pass
            autohire_redis.reset_redis_client()


if __name__ == "__main__":
    unittest.main()
