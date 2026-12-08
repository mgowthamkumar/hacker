import importlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parent


class RenderMigrationStaticTests(unittest.TestCase):
    def test_no_railway_deployment_files_or_urls_remain(self):
        for obsolete in ("railway.json", "railway.toml", "Procfile"):
            self.assertFalse((ROOT / obsolete).exists(), f"{obsolete} should not exist")

        checked_files = [
            "backendreal.py",
            "app.py",
            "main.py",
            "server.js",
            "api-config.js",
            "Dockerfile",
            "render.yaml",
            ".env.example",
            "sign-in.html",
            "chatbot.html",
            "analyzer.html",
            "dashboard.html",
            "register.html",
            "profile.html",
        ]
        for rel_path in checked_files:
            text = (ROOT / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("up.railway.app", text.lower(), f"{rel_path} still references railway domain")
            self.assertNotIn("railway", text.lower(), f"{rel_path} still contains railway deployment reference")

    def test_render_yaml_and_dockerfile_configuration(self):
        render_yaml = (ROOT / "render.yaml").read_text(encoding="utf-8")
        self.assertIn("type: web", render_yaml)
        self.assertIn("runtime: python", render_yaml)
        self.assertIn("plan: free", render_yaml)
        self.assertIn("buildCommand: pip install -r requirements-render-slim.txt", render_yaml)
        self.assertIn("startCommand: uvicorn backendreal:app --host 0.0.0.0 --port $PORT --workers 1", render_yaml)
        self.assertIn("healthCheckPath: /health", render_yaml)
        self.assertIn("AUTOHIRE_EMBEDDING_MODEL", render_yaml)
        self.assertIn("BAAI/bge-small-en-v1.5", render_yaml)
        self.assertIn("AUTOHIRE_VECTOR_STORE", render_yaml)
        self.assertIn("qdrant", render_yaml)

        for secret_key in (
            "DATABASE_URL",
            "REDIS_URL",
            "QDRANT_URL",
            "QDRANT_API_KEY",
            "HF_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
            "CLOUDFLARE_API_TOKEN",
            "SMTP_USER",
            "SMTP_PASS",
            "AUTOHIRE_DIAGNOSTICS_TOKEN",
            "CORS_ORIGINS",
        ):
            pattern = rf"-\s*key:\s*{re.escape(secret_key)}\s*\n\s*sync:\s*false"
            self.assertRegex(render_yaml, pattern, f"Secret/env {secret_key} must use sync: false in render.yaml")

        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("uvicorn backendreal:app", dockerfile)
        self.assertIn("--host ${HOST:-0.0.0.0}", dockerfile)
        self.assertIn("--port ${PORT:-5501}", dockerfile)
        self.assertIn("--workers 1", dockerfile)

    def test_env_example_documents_render_and_external_services_without_secrets(self):
        env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
        for key in (
            "PORT=",
            "HOST=",
            "RENDER_BACKEND_URL",
            "FRONTEND_URL",
            "CORS_ORIGINS",
            "DATABASE_URL",
            "REDIS_URL",
            "QDRANT_URL",
            "QDRANT_API_KEY",
            "HF_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
            "CLOUDFLARE_API_TOKEN",
        ):
            self.assertIn(key, env_example)


class RenderRuntimeConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="autohire_render_test_"))
        self.env_patch = patch.dict(
            os.environ,
            {
                "AUTOHIRE_DATA_DIR": str(self.tmp_dir / "data"),
                "AUTOHIRE_CHROMA_DIR": str(self.tmp_dir / "chroma"),
                "AUTOHIRE_PRELOAD_MODEL": "false",
                "AUTOHIRE_DB_BACKEND": "json",
                "AUTOHIRE_REDIS_ENABLED": "false",
                "AUTOHIRE_VECTOR_STORE": "chroma",
                "AUTOHIRE_EMBEDDING_PROVIDER": "local",
            },
            clear=False,
        )
        self.env_patch.start()
        import backendreal

        self.backendreal = importlib.reload(backendreal)

    def tearDown(self):
        self.env_patch.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_resolve_server_bind_supports_render_port_and_local_defaults(self):
        with patch.dict(os.environ, {"PORT": "10000", "RENDER": "true"}, clear=False):
            os.environ.pop("HOST", None)
            self.assertEqual(self.backendreal.resolve_server_bind(), ("0.0.0.0", 10000))

        with patch.dict(os.environ, {"PORT": "8765"}, clear=False):
            os.environ.pop("HOST", None)
            os.environ.pop("RENDER", None)
            self.assertEqual(self.backendreal.resolve_server_bind(), ("0.0.0.0", 8765))

        with patch.dict(os.environ, {}, clear=False):
            for k in ("HOST", "PORT", "RENDER"):
                os.environ.pop(k, None)
            self.assertEqual(self.backendreal.resolve_server_bind(), ("127.0.0.1", 5501))

        with patch.dict(os.environ, {"PORT": "invalid", "HOST": "0.0.0.0"}, clear=False):
            self.assertEqual(self.backendreal.resolve_server_bind(), ("0.0.0.0", 5501))

    def test_resolve_external_backend_url_and_cors_origins(self):
        with patch.dict(os.environ, {"RENDER_BACKEND_URL": "https://service.example.com/"}, clear=False):
            self.assertEqual(self.backendreal.resolve_external_backend_url(), "https://service.example.com")

        with patch.dict(os.environ, {}, clear=False):
            for k in ("RENDER_BACKEND_URL", "RENDER_EXTERNAL_URL", "EXTERNAL_BACKEND_URL", "BACKEND_URL"):
                os.environ.pop(k, None)
            self.assertEqual(self.backendreal.resolve_external_backend_url(), "")

        with patch.dict(
            os.environ,
            {
                "FRONTEND_URL": "https://hacker-eofcjpx5n-aihack.vercel.app/",
                "CORS_ORIGINS": "https://custom-preview.example.com",
            },
            clear=False,
        ):
            os.environ.pop("CORS_ORIGIN_REGEX", None)
            origins, regex, creds = self.backendreal._resolve_cors_settings()
            self.assertIn("https://hacker-eofcjpx5n-aihack.vercel.app", origins)
            self.assertIn("https://custom-preview.example.com", origins)
            self.assertTrue(creds)
            self.assertIsNone(regex)

        with patch.dict(os.environ, {}, clear=False):
            for k in ("FRONTEND_URL", "CORS_ORIGINS", "CORS_ORIGIN_REGEX"):
                os.environ.pop(k, None)
            origins, regex, creds = self.backendreal._resolve_cors_settings()
            self.assertEqual(origins, ["*"])
            self.assertFalse(creds)
            self.assertIsNone(regex)

    def test_health_and_legacy_platform_endpoints(self):
        with patch.dict(
            os.environ,
            {
                "RENDER": "true",
                "RENDER_SERVICE_NAME": "autohire-ai-backend",
                "RENDER_EXTERNAL_URL": "https://autohire-test.example.com",
                "FRONTEND_URL": "https://hacker-eofcjpx5n-aihack.vercel.app",
            },
            clear=False,
        ):
            import backendreal
            backendreal = importlib.reload(backendreal)
            with TestClient(backendreal.app) as client:
                res = client.get("/health")
                self.assertEqual(res.status_code, 200)
                payload = res.json()
                self.assertEqual(payload["status"], "healthy")
                self.assertEqual(payload["platform"], "Render")
                self.assertTrue(payload["render"]["detected"])
                self.assertEqual(payload["render"]["service_name"], "autohire-ai-backend")
                self.assertEqual(payload["render"]["workers"], 1)

                preflight = client.options(
                    "/health",
                    headers={
                        "Origin": "https://hacker-eofcjpx5n-aihack.vercel.app",
                        "Access-Control-Request-Method": "GET",
                    },
                )
                self.assertEqual(preflight.status_code, 200)
                self.assertEqual(
                    preflight.headers.get("access-control-allow-origin"),
                    "https://hacker-eofcjpx5n-aihack.vercel.app",
                )
                self.assertEqual(preflight.headers.get("access-control-allow-credentials"), "true")

        import app as legacy_app
        import main as legacy_main

        with TestClient(legacy_app.app) as client:
            r_app = client.get("/")
            self.assertEqual(r_app.status_code, 200)
            self.assertEqual(r_app.json()["platform"], "Render")

        with TestClient(legacy_main.app) as client:
            r_main = client.get("/")
            self.assertEqual(r_main.status_code, 200)
            self.assertEqual(r_main.json()["platform"], "Render")


if __name__ == "__main__":
    unittest.main()
