from contextlib import asynccontextmanager
import hashlib
import json
import logging
import random
import secrets
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple
from fastapi import FastAPI, Request, HTTPException, Form, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path
import anyio
from urllib.parse import quote
import os
import re

from dotenv import load_dotenv

load_dotenv()

from autohire_chroma import (
    _resolve_dir,
    get_active_vector_backend,
    get_chroma_health,
    index_resume_chunks_to_chroma,
    recommend_jobs_hybrid,
    retrieve_rag_context,
    write_json_atomic,
)
from autohire_qdrant import get_qdrant_health, is_qdrant_configured
from autohire_vector_common import get_active_vector_store
from autohire_embeddings import (
    BGE_DIMENSION,
    BGE_MODEL_NAME,
    MINILM_DIMENSION,
    MINILM_MODEL_NAME,
    get_active_bge_dimension,
    get_active_bge_model_name,
    get_bge_model,
    get_embedding_readiness,
    get_minilm_model,
)
from context_resume_parser.parser import parse_resume_context_aware
from course_curriculum_engine import curriculum_engine
from database import (
    check_database_health,
    get_db_backend_mode,
    is_database_configured,
    sanitize_db_error,
    session_scope,
)
from repositories import (
    AnalysisRepository,
    ApplicationRepository,
    ResumeRepository,
    UserRepository,
)
from autohire_redis import (
    RedisUnavailableError,
    cache_get_json,
    cache_set_json,
    cache_ttl_for,
    check_rate_limit,
    check_redis_health,
    create_otp_challenge,
    create_session_token,
    get_session_data,
    hash_identity,
    invalidate_cache_namespace,
    make_cache_key,
    rate_limit_config_for_path,
    reset_redis_client,
    revoke_session_token,
    verify_otp_challenge,
)

logger = logging.getLogger("autohire.backendreal")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("AUTOHIRE_DATA_DIR") or str(BASE_DIR)).resolve()
USERS_JSON_PATH = Path(os.getenv("AUTOHIRE_USERS_FILE") or str(DATA_DIR / "users.json")).resolve()
APPLICATIONS_JSON_PATH = Path(os.getenv("AUTOHIRE_APPLICATIONS_FILE") or str(DATA_DIR / "applications.json")).resolve()
_DEFAULT_USERS_JSON_PATH = USERS_JSON_PATH
_DEFAULT_APPLICATIONS_JSON_PATH = APPLICATIONS_JSON_PATH


def _use_sql_db() -> bool:
    """Use Supabase PostgreSQL via SQLAlchemy unless rolled back to JSON or isolated by unit tests."""
    import tempfile

    mode = get_db_backend_mode()
    if mode == "json":
        return False
    if mode == "postgres":
        return True
    temp_root = Path(tempfile.gettempdir()).resolve()
    in_temp_dir = temp_root == DATA_DIR or temp_root in DATA_DIR.parents
    test_isolated = (
        USERS_JSON_PATH != _DEFAULT_USERS_JSON_PATH
        or APPLICATIONS_JSON_PATH != _DEFAULT_APPLICATIONS_JSON_PATH
    )
    if in_temp_dir or (test_isolated and not os.getenv("AUTOHIRE_DATA_DIR")):
        return False
    return is_database_configured()


def _bootstrap_persistent_storage() -> None:
    """Seed persistent data directory (/app/data or local dir) once without overwriting existing data."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        bundled_users = (BASE_DIR / "users.json").resolve()
        if USERS_JSON_PATH != bundled_users and not USERS_JSON_PATH.exists():
            USERS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
            if bundled_users.exists():
                shutil.copy2(bundled_users, USERS_JSON_PATH)
                logger.info("Seeded persistent users store at %s", USERS_JSON_PATH)
            else:
                write_json_atomic(USERS_JSON_PATH, [])

        bundled_apps = (BASE_DIR / "applications.json").resolve()
        if APPLICATIONS_JSON_PATH != bundled_apps and not APPLICATIONS_JSON_PATH.exists() and bundled_apps.exists():
            APPLICATIONS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bundled_apps, APPLICATIONS_JSON_PATH)

        target_chroma = _resolve_dir()
        if not (target_chroma / "migration_state.json").exists():
            seed_chroma = (BASE_DIR / "chroma_db").resolve()
            if seed_chroma != target_chroma and (seed_chroma / "migration_state.json").exists():
                shutil.copytree(seed_chroma, target_chroma, dirs_exist_ok=True)
                logger.info("Seeded persistent ChromaDB volume from %s to %s", seed_chroma, target_chroma)
            else:
                logger.info("ChromaDB volume at %s has no migration_state.json yet; automatic cold re-embedding skipped to keep RAM bounded.", target_chroma)
    except Exception as exc:
        logger.warning("Persistent storage bootstrap warning: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize persistent storage once and load single shared embedding model lazily or per env."""
    await anyio.to_thread.run_sync(_bootstrap_persistent_storage)
    preload = os.getenv("AUTOHIRE_PRELOAD_MODEL", "false").lower() in {"1", "true", "yes"}
    if preload:
        backend = get_active_vector_backend()
        try:
            if backend == "bge":
                await anyio.to_thread.run_sync(get_bge_model)
            else:
                await anyio.to_thread.run_sync(get_minilm_model)
        except Exception as exc:
            logger.error("Startup embedding warmup failed (continuing lazy): %s", exc)
    try:
        yield
    finally:
        await anyio.to_thread.run_sync(reset_redis_client)


app = FastAPI(title="AutoHire AI Unified Production Backend", lifespan=lifespan)


def _client_ip_from_request(request: Request) -> str:
    forwarded = (request.headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    client = getattr(request, "client", None)
    return str(getattr(client, "host", "") or "unknown")


def _vector_cache_signature() -> Tuple[Any, ...]:
    return (
        get_active_vector_store(),
        get_active_vector_backend(),
        get_active_bge_model_name(),
        get_active_bge_dimension(),
        (os.getenv("QDRANT_URL") or "").strip(),
        str(_resolve_dir()),
        (os.getenv("AUTOHIRE_RAG_MIN_SIMILARITY") or "").strip(),
        (os.getenv("AUTOHIRE_JOB_MIN_SIMILARITY") or "").strip(),
    )


def _extract_session_token(request: Request) -> str:
    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    header_tok = (request.headers.get("x-session-token") or "").strip()
    if header_tok:
        return header_tok
    return str(request.cookies.get("autohire_session") or "").strip()


def _send_otp_email_sync(recipient_email: str, otp_code: str) -> Tuple[bool, str]:
    """Deliver 6-digit OTP email via stdlib smtplib when SMTP_USER and SMTP_PASS are configured."""
    import smtplib
    from email.message import EmailMessage

    smtp_user = (os.getenv("SMTP_USER") or os.getenv("SMTP_USERNAME") or os.getenv("EMAIL_USER") or "").strip()
    smtp_pass = (os.getenv("SMTP_PASS") or os.getenv("SMTP_PASSWORD") or os.getenv("EMAIL_PASS") or "").replace(" ", "").strip()
    if not smtp_user or not smtp_pass:
        return False, "SMTP credentials not configured"

    smtp_host = (os.getenv("SMTP_HOST") or "smtp.gmail.com").strip()
    smtp_port = int(os.getenv("SMTP_PORT") or 465)
    smtp_from = (os.getenv("SMTP_FROM") or smtp_user).strip()

    msg = EmailMessage()
    msg["Subject"] = f"AutoHire AI Verification Code: {otp_code}"
    msg["From"] = smtp_from
    msg["To"] = recipient_email
    msg.set_content(
        f"Your AutoHire AI verification code is {otp_code}.\n"
        "This code expires in 5 minutes and can only be used once.\n"
        "If you did not request this login, please ignore this email."
    )

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        return True, "sent"
    except Exception as exc:
        return False, type(exc).__name__


@app.middleware("http")
async def redis_rate_limit_middleware(request: Request, call_next):
    cfg = rate_limit_config_for_path(request.url.path, request.method)
    if cfg is None:
        return await call_next(request)

    scope, limit, window_sec = cfg
    client_ip = _client_ip_from_request(request)
    rl = await anyio.to_thread.run_sync(check_rate_limit, scope, client_ip, limit, window_sec)
    headers = {
        "X-RateLimit-Limit": str(rl["limit"]),
        "X-RateLimit-Remaining": str(rl["remaining"]),
        "X-RateLimit-Mode": str(rl["mode"]),
    }
    if not rl["allowed"]:
        headers["Retry-After"] = str(rl["retry_after"])
        return JSONResponse(
            status_code=429,
            content={
                "success": False,
                "detail": "Rate limit exceeded. Please wait before retrying.",
                "retry_after": rl["retry_after"],
                "scope": scope,
            },
            headers=headers,
        )

    response = await call_next(request)
    for hk, hv in headers.items():
        response.headers[hk] = hv
    return response

def _resolve_cors_settings() -> tuple[list[str], str | None, bool]:
    """Resolve CORS origins for Vercel frontend, local dev, and Render deployments."""
    raw_origins = (os.getenv("CORS_ORIGINS") or "").strip()
    frontend_url = (os.getenv("FRONTEND_URL") or "").strip().rstrip("/")
    origins: list[str] = []
    if raw_origins:
        for item in raw_origins.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
    if frontend_url and frontend_url not in origins:
        origins.append(frontend_url)
    origin_regex = (os.getenv("CORS_ORIGIN_REGEX") or "").strip() or None
    if not origins or "*" in origins:
        return ["*"], origin_regex, False
    for local_origin in (
        "http://127.0.0.1:8800",
        "http://localhost:8800",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ):
        if local_origin not in origins:
            origins.append(local_origin)
    allow_creds = os.getenv("CORS_ALLOW_CREDENTIALS", "true").lower() in {"1", "true", "yes"}
    return origins, origin_regex, allow_creds


_CORS_ORIGINS, _CORS_ORIGIN_REGEX, _CORS_ALLOW_CREDENTIALS = _resolve_cors_settings()

# Allow your HTML file and Vercel frontend to communicate with this Python server
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_origin_regex=_CORS_ORIGIN_REGEX,
    allow_credentials=_CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)

ADZUNA_APP_ID = "d1f4b68d"
ADZUNA_APP_KEY = "e5ffc11dd8e1b50c11a3b48cfa7149b7"
COUNTRY_CODE = "in"


def resolve_external_backend_url() -> str:
    """Resolve externally reachable backend URL configured for Render deployments."""
    for env_key in ("RENDER_BACKEND_URL", "RENDER_EXTERNAL_URL", "EXTERNAL_BACKEND_URL", "BACKEND_URL"):
        value = (os.getenv(env_key) or "").strip().rstrip("/")
        if value:
            return value
    return ""


# Deployed Render backend URL (set RENDER_BACKEND_URL / EXTERNAL_BACKEND_URL in Render or env)
RENDER_BACKEND_URL = resolve_external_backend_url()
EXTERNAL_BACKEND_URL = RENDER_BACKEND_URL

COMPANY_CAREER_LINKS = [
    ("Google", "https://careers.google.com/"),
    ("Microsoft", "https://careers.microsoft.com/"),
    ("Amazon", "https://www.amazon.jobs/"),
    ("Apple", "https://www.apple.com/careers/"),
    ("Meta", "https://www.metacareers.com/"),
    ("Netflix", "https://jobs.netflix.com/"),
    ("NVIDIA", "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite"),
    ("Intel", "https://jobs.intel.com/"),
    ("IBM", "https://www.ibm.com/careers/"),
    ("Oracle", "https://www.oracle.com/careers/"),
    ("Adobe", "https://careers.adobe.com/"),
    ("Salesforce", "https://www.salesforce.com/company/careers/"),
    ("Cisco", "https://jobs.cisco.com/"),
    ("Dell Technologies", "https://jobs.dell.com/"),
    ("HP", "https://jobs.hp.com/"),
    ("Qualcomm", "https://www.qualcomm.com/company/careers"),
    ("AMD", "https://careers.amd.com/"),
    ("Broadcom", "https://www.broadcom.com/company/careers"),
    ("VMware", "https://careers.vmware.com/"),
    ("SAP", "https://www.sap.com/about/careers.html"),
    ("ServiceNow", "https://careers.servicenow.com/"),
    ("Workday", "https://www.workday.com/en-us/company/careers.html"),
    ("Atlassian", "https://www.atlassian.com/company/careers"),
    ("Shopify", "https://www.shopify.com/careers"),
    ("HubSpot", "https://www.hubspot.com/careers"),
    ("Slack", "https://slack.com/careers"),
    ("Zoom", "https://careers.zoom.us/"),
    ("Dropbox", "https://jobs.dropbox.com/"),
    ("GitHub", "https://www.github.careers/"),
    ("GitLab", "https://about.gitlab.com/handbook/hiring/"),
    ("Red Hat", "https://www.redhat.com/en/jobs"),
    ("Docker", "https://www.docker.com/careers/"),
    ("Cloudflare", "https://www.cloudflare.com/careers/"),
    ("Datadog", "https://careers.datadoghq.com/"),
    ("Snowflake", "https://careers.snowflake.com/"),
    ("Databricks", "https://www.databricks.com/company/careers"),
    ("Palantir", "https://www.palantir.com/careers/"),
    ("Stripe", "https://stripe.com/jobs"),
    ("PayPal", "https://www.paypal.com/us/brc/"),
    ("Block", "https://block.xyz/careers"),
    ("Coinbase", "https://www.coinbase.com/careers"),
    ("Uber", "https://www.uber.com/us/en/careers/"),
    ("Lyft", "https://www.lyft.com/careers"),
    ("Airbnb", "https://careers.airbnb.com/"),
    ("DoorDash", "https://careers.doordash.com/"),
    ("LinkedIn", "https://www.linkedin.com/jobs/"),
    ("Indeed", "https://www.indeed.jobs/"),
    ("X", "https://careers.x.com/"),
    ("Spotify", "https://www.lifeatspotify.com/jobs"),
    ("Discord", "https://discord.com/jobs"),
    ("Twitch", "https://www.twitch.tv/jobs/"),
    ("Electronic Arts", "https://www.ea.com/careers"),
    ("Riot Games", "https://www.riotgames.com/en/work-with-us"),
    ("Walmart Global Tech", "https://careers.walmart.com/us/en/teams/technology"),
    ("Target", "https://corporate.target.com/careers"),
    ("JPMorgan Chase", "https://www.jpmorganchase.com/careers"),
    ("Goldman Sachs", "https://www.goldmansachs.com/careers"),
    ("Morgan Stanley", "https://www.morganstanley.com/people-opportunities"),
    ("Deloitte", "https://www.deloitte.com/global/en/careers.html"),
    ("Accenture", "https://www.accenture.com/us-en/careers"),
    ("TCS", "https://www.tcs.com/careers"),
    ("Infosys", "https://www.infosys.com/careers.html"),
    ("Wipro", "https://careers.wipro.com/"),
    ("HCLTech", "https://www.hcltech.com/careers"),
    ("Flipkart", "https://www.flipkartcareers.com/"),
    ("Razorpay", "https://razorpay.com/jobs/"),
    ("Swiggy", "https://careers.swiggy.com/"),
    ("Zomato", "https://www.zomato.com/careers"),
]


def get_company_links():
    return [
        {
            "id": f"company-{index}",
            "company": company.upper(),
            "title": f"Explore {company} careers",
            "type": "companies",
            "domain": "technology",
            "isRemote": True,
            "ribbonText": "Company Link",
            "ribbonClass": "",
            "typeTag": "🏢 Company Careers",
            "domainTag": "⚙️ Technology",
            "packageTag": "🔗 Official Careers Page",
            "extraTag": "🌐 Global Opportunities",
            "location": "📍 Global / Online",
            "buttonText": "View Careers",
            "apply_link": link,
        }
        for index, (company, link) in enumerate(COMPANY_CAREER_LINKS, start=1)
    ]


@app.post("/api/track_apply")
async def track_apply(request: Request):
    """Receive application tracking events from the frontend and persist them to PostgreSQL or applications.json"""
    try:
        payload = await request.json()
    except Exception:
        return {"status": "error", "message": "invalid json"}

    if _use_sql_db():
        try:
            def _save_event():
                with session_scope() as db:
                    ev = ApplicationRepository.record_track_apply(
                        db,
                        company=str(payload.get("company") or ""),
                        title=str(payload.get("title") or ""),
                        apply_link=str(payload.get("apply_link") or ""),
                        email=str(payload.get("email") or ""),
                    )
                    return {
                        "id": ev.id,
                        "company": ev.company,
                        "title": ev.title,
                        "apply_link": ev.apply_link,
                        "timestamp": ev.recorded_at.timestamp() if ev.recorded_at else time.time(),
                    }

            entry = await anyio.to_thread.run_sync(_save_event)
            await anyio.to_thread.run_sync(invalidate_cache_namespace, "applications")
            return {"status": "ok", "entry": entry}
        except Exception as exc:
            logger.error("Failed to record apply tracking event in PostgreSQL: %s", sanitize_db_error(exc))
            return {"status": "error", "message": sanitize_db_error(exc)}

    out_file = APPLICATIONS_JSON_PATH
    try:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if out_file.exists():
            import json
            existing = json.loads(out_file.read_text(encoding="utf-8") or "[]")

        entry = {
            "company": payload.get("company"),
            "title": payload.get("title"),
            "apply_link": payload.get("apply_link"),
            "timestamp": __import__("time").time(),
        }
        existing.append(entry)
        write_json_atomic(out_file, existing)
        await anyio.to_thread.run_sync(invalidate_cache_namespace, "applications")
        return {"status": "ok", "entry": entry}
    except Exception as e:
        return {"status": "error", "message": str(e)}


COMPANY_SIGNIN_PORTALS = {
    "GOOGLE": "https://careers.google.com/",
    "MICROSOFT": "https://careers.microsoft.com/",
    "AMAZON": "https://www.amazon.jobs/",
    "APPLE": "https://www.apple.com/careers/",
    "META": "https://www.metacareers.com/",
    "NETFLIX": "https://jobs.netflix.com/",
    "NVIDIA": "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite",
    "OPENAI": "https://openai.com/careers/",
    "IBM": "https://www.ibm.com/careers/",
    "ORACLE": "https://www.oracle.com/careers/",
    "ADOBE": "https://careers.adobe.com/",
    "SALESFORCE": "https://www.salesforce.com/company/careers/",
    "SPOTIFY": "https://lifeatspotify.com/jobs",
    "UBER": "https://www.uber.com/us/en/careers/",
    "AIRBNB": "https://careers.airbnb.com/",
    "LINKEDIN": "https://www.linkedin.com/jobs/",
    "INDEED": "https://www.indeed.com/",
    "MLH": "https://mlh.io/users/sign_in",
    "DEVPOST": "https://devpost.com/login"
}

def resolve_signin_link(company_name: str, redirect_url: str = "") -> str:
    upper = (company_name or "").upper()
    for name, portal in COMPANY_SIGNIN_PORTALS.items():
        if name in upper:
            return portal
    if redirect_url and redirect_url != "#":
        return redirect_url
    return f"https://www.google.com/search?q={quote(company_name + ' career sign in portal')}"


@app.get("/health")
async def backendreal_health():
    vector_store = get_active_vector_store()
    backend = get_active_vector_backend()
    readiness = get_embedding_readiness()
    model_ready = readiness["primary_loaded"] if backend == "bge" else readiness["legacy_loaded"]
    qdrant_status = get_qdrant_health() if vector_store == "qdrant" else {"configured": is_qdrant_configured(), "active": False}
    db_enabled = _use_sql_db()
    db_status = (
        await anyio.to_thread.run_sync(check_database_health)
        if db_enabled
        else {
            "mode": get_db_backend_mode(),
            "configured": is_database_configured(),
            "connected": False,
            "active": False,
        }
    )
    redis_status = await anyio.to_thread.run_sync(check_redis_health)
    if db_enabled and db_status.get("connected"):
        def _count_db_users() -> int:
            with session_scope() as db:
                return UserRepository.count_users(db)

        try:
            users_count = await anyio.to_thread.run_sync(_count_db_users)
        except Exception:
            users_count = len(_load_persisted_users())
    else:
        users_count = len(_load_persisted_users())

    return {
        "status": "healthy",
        "platform": os.getenv("AUTOHIRE_PLATFORM", "Render" if os.getenv("RENDER") else "local"),
        "render": {
            "detected": bool(os.getenv("RENDER")),
            "service_name": os.getenv("RENDER_SERVICE_NAME"),
            "external_url": os.getenv("RENDER_EXTERNAL_URL") or RENDER_BACKEND_URL or None,
            "workers": int(os.getenv("WEB_CONCURRENCY", "1") or "1"),
        },
        "vector_store": vector_store,
        "active_vector_backend": backend,
        "embedding_model": get_active_bge_model_name() if backend == "bge" else MINILM_MODEL_NAME,
        "embedding_dimension": get_active_bge_dimension() if backend == "bge" else MINILM_DIMENSION,
        "model_ready": model_ready,
        "data_dir": str(DATA_DIR),
        "users_count": users_count,
        "readiness": readiness,
        "database": db_status,
        "redis": redis_status,
        "qdrant": qdrant_status,
        "chroma": (
            {"active": False, "persist_dir": str(_resolve_dir()), "active_backend": backend}
            if vector_store == "qdrant"
            else get_chroma_health()
        ),
    }


@app.get("/health/redis")
async def redis_diagnostic_health(request: Request, token: Optional[str] = None):
    """Sanitized Upstash Redis TLS connectivity check (never exposes credentials or tokens)."""
    expected_token = (os.getenv("AUTOHIRE_DIAGNOSTICS_TOKEN") or "").strip()
    if expected_token:
        supplied = (request.headers.get("X-Diagnostics-Token") or token or "").strip()
        if supplied != expected_token:
            raise HTTPException(status_code=403, detail="Diagnostics token missing or invalid.")

    health = await anyio.to_thread.run_sync(check_redis_health)
    status_ok = bool(health.get("connected"))
    return JSONResponse(
        status_code=200 if status_ok else 503,
        content={"status": "ok" if status_ok else "unavailable", "redis": health},
    )


@app.get("/health/db")
async def database_diagnostic_health(request: Request, token: Optional[str] = None):
    """Sanitized PostgreSQL connectivity diagnostic endpoint (never exposes credentials or DSNs)."""
    expected_token = (os.getenv("AUTOHIRE_DIAGNOSTICS_TOKEN") or "").strip()
    if expected_token:
        supplied = (request.headers.get("X-Diagnostics-Token") or token or "").strip()
        if supplied != expected_token:
            raise HTTPException(status_code=403, detail="Diagnostics token missing or invalid.")

    health = await anyio.to_thread.run_sync(check_database_health)
    counts = None
    if health.get("connected"):
        def _fetch_counts() -> Dict[str, int]:
            with session_scope() as db:
                return {
                    "users": UserRepository.count_users(db),
                    "resumes": ResumeRepository.count_resumes(db),
                    "analysis_history": AnalysisRepository.count_analyses(db),
                }

        try:
            counts = await anyio.to_thread.run_sync(_fetch_counts)
        except Exception as exc:
            health["table_check_warning"] = sanitize_db_error(exc)

    payload = {
        "status": "ok" if health.get("connected") else "unavailable",
        "database": health,
        "table_counts": counts,
    }
    return JSONResponse(status_code=200 if health.get("connected") else 503, content=payload)


@app.get("/")
def serve_homepage():
    return FileResponse(BASE_DIR / "getstarted.html")


def get_all_opportunities_response(prompt: str = "", q: str = "", category: str = "all", page: int = 1, limit: int = 12):
    user_query = (prompt or q or "").lower().strip()
    cat_query = (category or "all").lower().strip()

    json_path = BASE_DIR / "aggregated_opportunities.json"
    json_mtime = int(json_path.stat().st_mtime) if json_path.exists() else 0
    jobs_cache_key = make_cache_key("all_opps", user_query, cat_query, int(page), int(limit), json_mtime)
    cached_opps = cache_get_json("jobs", jobs_cache_key)
    if isinstance(cached_opps, dict):
        return cached_opps

    all_jobs = []
    if os.path.exists(json_path):
        try:
            import json
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list) and len(loaded) > 0:
                    for item in loaded:
                        all_jobs.append({
                            "id": item.get("id", str(len(all_jobs))),
                            "company": item.get("organization") or item.get("company") or "Tech Employer",
                            "organization": item.get("organization") or item.get("company") or "Tech Employer",
                            "title": item.get("title") or "Opportunity",
                            "type": item.get("type") or ("hackathon" if "hackathon" in (item.get("title","")).lower() else "job"),
                            "category": item.get("category") or "Engineering",
                            "location": item.get("location") or "Remote",
                            "salary": item.get("metadata", {}).get("stipend_or_salary") or item.get("salary") or "Competitive Compensation",
                            "description": item.get("description") or f"Exciting role at {item.get('organization') or 'top tech firm'}.",
                            "skills_required": item.get("skills_required") or ["Python", "React", "REST APIs"],
                            "apply_url": item.get("apply_url") or item.get("apply_link") or "https://careers.google.com/",
                            "apply_link": item.get("apply_url") or item.get("apply_link") or "https://careers.google.com/",
                            "signin_link": item.get("signin_link") or item.get("apply_url") or "https://careers.google.com/",
                            "deadline_or_posted": item.get("deadline_or_posted") or "Active",
                            "ribbonText": item.get("ribbonText") or ("🏆 Live Contest" if item.get("type") == "hackathon" else "💼 Internship" if item.get("type") == "internship" else "Full-Time"),
                            "ribbonClass": item.get("ribbonClass") or ("hackathon" if item.get("type") == "hackathon" else "intern" if item.get("type") == "internship" else "")
                        })
        except Exception as e:
            print("Error loading aggregated_opportunities.json:", e)

    filtered = []
    for job in all_jobs:
        job_cat = (job.get("category") or "").lower()
        job_type = (job.get("type") or "").lower()

        cat_match = (
            cat_query == "all" or
            (cat_query in ["internships", "internship"] and (job_type == "internship" or "intern" in job_cat)) or
            (cat_query in ["hackathons", "hackathon"] and (job_type == "hackathon" or "hack" in job_cat)) or
            (cat_query in ["arts", "arts & design"] and ("arts" in job_cat or "design" in job_cat)) or
            (cat_query in ["teaching"] and ("teach" in job_cat or "edtech" in job_cat)) or
            (cat_query in ["medical"] and ("med" in job_cat or "health" in job_cat)) or
            (cat_query in ["engineering"] and ("eng" in job_cat or job_type == "job")) or
            cat_query in job_cat
        )

        query_terms = [t for t in user_query.split() if len(t) > 1]
        if not query_terms:
            query_match = True
        else:
            full_searchable = f"{job['title']} {job['company']} {job.get('organization','')} {job['description']} {job['category']} {job['type']} {job['location']} {' '.join(job.get('skills_required', []))}".lower()
            query_match = any(t in full_searchable for t in query_terms)

        if cat_match and query_match:
            filtered.append(job)

    if not filtered and all_jobs:
        if cat_query != "all":
            filtered = [j for j in all_jobs if cat_query in (j.get("category","")).lower() or cat_query in (j.get("type","")).lower()]
        if not filtered:
            filtered = all_jobs

    categories_count = {
        "All": len(all_jobs),
        "Engineering": len([j for j in all_jobs if "eng" in (j.get("category","")).lower() or (j.get("type","")).lower() == "job"]),
        "Teaching": len([j for j in all_jobs if "teach" in (j.get("category","")).lower()]),
        "Arts": len([j for j in all_jobs if "arts" in (j.get("category","")).lower() or "design" in (j.get("category","")).lower()]),
        "Medical": len([j for j in all_jobs if "med" in (j.get("category","")).lower() or "health" in (j.get("category","")).lower()]),
        "Hackathons": len([j for j in all_jobs if (j.get("type","")).lower() == "hackathon" or "hack" in (j.get("category","")).lower()]),
        "Internships": len([j for j in all_jobs if (j.get("type","")).lower() == "internship" or "intern" in (j.get("category","")).lower()])
    }

    total = len(filtered)
    total_pages = max(1, (total + limit - 1) // limit)
    start_idx = (page - 1) * limit
    paginated = filtered[start_idx:start_idx + limit]

    payload_opps = {
        "success": True,
        "total": total,
        "page": page,
        "limit": limit,
        "totalPages": total_pages,
        "categories": categories_count,
        "counts": categories_count,
        "jobs": paginated,
        "items": paginated
    }
    cache_set_json("jobs", jobs_cache_key, payload_opps, cache_ttl_for("jobs"))
    return payload_opps

@app.get("/api/jobs")
def get_live_jobs(prompt: str = "", q: str = "", category: str = "all", page: int = 1, limit: int = 12):
    user_query = (prompt or q or "").lower().strip()
    if "compan" in user_query or "career page" in user_query:
        return get_company_links()

    return get_all_opportunities_response(prompt=prompt, q=q, category=category, page=page, limit=limit)


@app.get("/api/study-pack/pdf")
@app.get("/api/study-pack/html")
def get_backendreal_study_pack_pdf(topic: str = "Data Structures & Algorithms Mastery", name: str = "Candidate"):
    from fastapi.responses import HTMLResponse
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>AutoHire RAG Study Pack - {topic}</title>
  <style>
    body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 40px; }}
    .header {{ border-bottom: 2px solid #38bdf8; padding-bottom: 20px; margin-bottom: 30px; display: flex; justify-content: space-between; align-items: center; }}
    .logo {{ font-size: 24px; font-weight: 800; color: #38bdf8; text-decoration: none; }}
    .title-box {{ background: rgba(30, 41, 59, 0.8); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 12px; padding: 24px; margin-bottom: 24px; }}
    .category-badge {{ display: inline-block; background: #a855f7; color: #fff; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 700; text-transform: uppercase; margin-bottom: 10px; }}
    h1 {{ margin: 0 0 10px 0; color: #f8fafc; font-size: 26px; }}
    p {{ line-height: 1.6; color: #94a3b8; }}
    .section-title {{ font-size: 20px; color: #38bdf8; margin-top: 30px; margin-bottom: 16px; border-left: 4px solid #38bdf8; padding-left: 12px; }}
    .progression-card {{ background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 10px; padding: 18px; margin-bottom: 14px; }}
    .level-header {{ font-weight: 700; font-size: 16px; margin-bottom: 6px; }}
    .q-text {{ color: #e2e8f0; font-weight: 600; margin-bottom: 4px; }}
    .footer {{ text-align: center; margin-top: 50px; font-size: 12px; color: #64748b; border-top: 1px solid rgba(255, 255, 255, 0.1); padding-top: 20px; }}
    @media print {{ body {{ background: #fff; color: #000; }} .title-box, .progression-card {{ border-color: #ccc; background: #f9f9f9; }} h1, .section-title, .logo {{ color: #000; }} }}
  </style>
</head>
<body>
  <div class="header">
    <div class="logo">✨ AutoHire RAG Study Pack</div>
    <div>Candidate: {name}</div>
  </div>

  <div class="title-box">
    <span class="category-badge">RAG Vector Roadmap</span>
    <h1>{topic}</h1>
    <p><strong>Rationale:</strong> RAG Vector Match analysis identified "{topic}" as a critical skill gap to maximize your interview success rate.</p>
  </div>

  <div class="section-title">📖 Core Theoretical Fundamentals</div>
  <div class="progression-card">
    <p style="color: #cbd5e1; margin: 0;">Comprehensive theoretical framework, problem solving patterns, and core architectural principles for mastering {topic}.</p>
  </div>

  <div class="section-title">🚀 Difficulty Progression Roadmap</div>
  <div class="progression-card">
    <div class="level-header">🟢 Easy (Fundamentals)</div>
    <div class="q-text">Q1. Define key terms, syntax patterns, and fundamental concepts for {topic}.</div>
  </div>
  <div class="progression-card">
    <div class="level-header">🟡 Medium (Application)</div>
    <div class="q-text">Q2. Solve an intermediate practical challenge involving {topic} design.</div>
  </div>
  <div class="progression-card">
    <div class="level-header">🔴 Hard (Production Scale)</div>
    <div class="q-text">Q3. Architect an end-to-end production solution applying {topic} principles.</div>
  </div>

  <div class="footer">
    AutoHire AI RAG Grounded Career Engine &copy; 2026. All rights reserved.
  </div>
  <script>
    window.onload = function() {{ setTimeout(function() {{ window.print(); }}, 600); }};
  </script>
</body>
</html>"""
    return HTMLResponse(content=html_content)


@app.api_route("/api/rag/query", methods=["GET", "POST"])
async def backendreal_rag_query(q: str = "", prompt: str = "", category: str = "all", top_k: int = 5):
    query = (prompt or q or "Which jobs match my skills?").strip()
    effective_k = max(1, min(15, int(top_k or 5)))
    cache_key = make_cache_key("rag_query", query, category, effective_k, _vector_cache_signature())
    cached_rag = await anyio.to_thread.run_sync(cache_get_json, "rag", cache_key)
    if isinstance(cached_rag, dict):
        return cached_rag

    try:
        rag_res = await anyio.to_thread.run_sync(
            lambda: retrieve_rag_context(
                query=query,
                collection_key="rag",
                top_k=effective_k,
                category=category,
            )
        )
        matches = rag_res["matches"]
        if matches:
            top_matches = [
                {
                    "id": m["id"],
                    "category": (m["metadata"] or {}).get("category", "General"),
                    "topic": (m["metadata"] or {}).get("title") or m["id"],
                    "content": m["text"],
                    "similarity": m["similarity"],
                }
                for m in matches
            ]
            context_str = "\n".join([f"- {m['topic']}: {m['content']}" for m in top_matches])
            payload = {
                "success": True,
                "query": query,
                "category": category,
                "grounded_context": context_str,
                "answer": f"🤖 AutoHire RAG Assistant Answer:\nBased on our grounded vector knowledge base:\n{context_str}\n\nRecommended Action: Apply these guidelines directly to your candidate profile to boost interview odds!",
                "matches": top_matches,
                "backend": rag_res["backend"],
                "collection": rag_res["collection"],
                "embedding_model": rag_res["embedding_model"],
                "embedding_dimension": rag_res["embedding_dimension"],
            }
            await anyio.to_thread.run_sync(cache_set_json, "rag", cache_key, payload, cache_ttl_for("rag"))
            return payload
    except Exception as exc:
        print("[BACKENDREAL RAG CHROMA FALLBACK]:", exc)

    knowledge_base = [
        {"id": "dsa-guide", "category": "Engineering", "topic": "DSA & Algorithms", "content": "Master HashMaps, Trees, Graphs, and Dynamic Programming. Practice 50+ LeetCode problems for technical interview readiness."},
        {"id": "sys-design", "category": "Engineering", "topic": "System Design & Microservices", "content": "Learn REST APIs, Redis caching, PostgreSQL database sharding, and Docker containerization for scalable platforms."},
        {"id": "arts-design", "category": "Arts", "topic": "Figma Design Systems & Brand Identity", "content": "Master Figma auto-layout, interactive component variants, typography hierarchy, and Behance portfolio case studies."},
        {"id": "medical-care", "category": "Medical", "topic": "Clinical Practice & BLS Certification", "content": "Complete certified Basic Life Support (BLS) and ACLS modules for emergency patient diagnostics and hospital care."},
        {"id": "teaching-guide", "category": "Teaching", "topic": "Computer Science Curriculum & Pedagogy", "content": "Develop interactive coding assessments, lesson plans, and STEM project guidance for computer science students."}
    ]

    query_words = set(re.findall(r"\w+", query.lower()))
    matches = []

    for doc in knowledge_base:
        doc_words = set(re.findall(r"\w+", (doc["topic"] + " " + doc["content"]).lower()))
        intersection = query_words.intersection(doc_words)
        score = len(intersection) / max(1, len(query_words))
        matches.append((score, doc))

    matches.sort(key=lambda x: x[0], reverse=True)
    top_matches = [m[1] for m in matches[:3]]

    context_str = "\n".join([f"- {m['topic']}: {m['content']}" for m in top_matches])
    backend = get_active_vector_backend()

    return {
        "success": True,
        "query": query,
        "category": category,
        "grounded_context": context_str,
        "answer": f"🤖 AutoHire RAG Assistant Answer:\nBased on our grounded vector knowledge base:\n{context_str}\n\nRecommended Action: Apply these guidelines directly to your candidate profile to boost interview odds!",
        "matches": top_matches,
        "backend": backend,
        "embedding_model": BGE_MODEL_NAME if backend == "bge" else MINILM_MODEL_NAME,
        "embedding_dimension": BGE_DIMENSION if backend == "bge" else MINILM_DIMENSION,
    }


from pydantic import BaseModel
from typing import Optional
import time
import random
from datetime import datetime

class RealApplicationRequest(BaseModel):
    opportunity_id: Optional[str] = None
    opportunity_title: Optional[str] = None
    organization: Optional[str] = None
    candidate_name: str
    candidate_email: str
    resume_text: Optional[str] = ""
    portfolio_url: Optional[str] = ""
    cover_note: Optional[str] = ""
    apply_mode: Optional[str] = "native"

class RealCoverLetterRequest(BaseModel):
    opportunity_title: Optional[str] = None
    organization: Optional[str] = None
    candidate_name: Optional[str] = None
    key_skills: Optional[list] = None

real_in_memory_applications = []

@app.api_route("/api/opportunities/search", methods=["GET", "POST"])
async def real_search_opportunities(q: str = "", prompt: str = "", category: str = "all", page: int = 1, limit: int = 20):
    user_query = (prompt or q or "").strip()
    cat_query = (category or "all").lower().strip()

    if user_query:
        opp_cache_key = make_cache_key(
            "opp_search", user_query.lower(), cat_query, int(page), int(limit), _vector_cache_signature()
        )
        cached_opp = await anyio.to_thread.run_sync(cache_get_json, "jobs", opp_cache_key)
        if isinstance(cached_opp, dict):
            return cached_opp
        try:
            sem = await anyio.to_thread.run_sync(
                lambda: retrieve_rag_context(
                    query=user_query,
                    collection_key="jobs",
                    top_k=max(limit, 20),
                    category=category,
                )
            )
            matches = sem.get("matches") or []
            if matches:
                semantic_jobs = []
                for m in matches:
                    meta = m.get("metadata") or {}
                    semantic_jobs.append({
                        "id": meta.get("source_id") or m["id"],
                        "company": meta.get("company") or "Employer",
                        "organization": meta.get("company") or "Employer",
                        "title": meta.get("title") or "Opportunity",
                        "type": meta.get("type") or "job",
                        "category": meta.get("category") or "Engineering",
                        "location": meta.get("location") or "Remote",
                        "salary": "Competitive Compensation",
                        "description": m["text"],
                        "skills_required": [s.strip() for s in str(meta.get("skills_csv") or "").split(",") if s.strip()],
                        "apply_link": meta.get("apply_url") or "",
                        "apply_url": meta.get("apply_url") or "",
                        "similarity": m["similarity"],
                    })
                total = len(semantic_jobs)
                total_pages = max(1, (total + limit - 1) // limit)
                start_idx = (page - 1) * limit
                paginated = semantic_jobs[start_idx:start_idx + limit]
                payload = {
                    "success": True,
                    "total": total,
                    "page": page,
                    "limit": limit,
                    "totalPages": total_pages,
                    "jobs": paginated,
                    "items": paginated,
                    "backend": sem["backend"],
                    "embedding_model": sem["embedding_model"],
                    "embedding_dimension": sem["embedding_dimension"],
                }
                await anyio.to_thread.run_sync(cache_set_json, "jobs", opp_cache_key, payload, cache_ttl_for("jobs"))
                return payload
        except Exception as exc:
            print("[OPPORTUNITY SEMANTIC FALLBACK]:", exc)

    return get_all_opportunities_response(prompt=user_query, q=user_query, category=cat_query, page=page, limit=limit)

@app.post("/api/applications/apply")
def real_apply_opportunity(payload: RealApplicationRequest):
    app_id = f"app_{int(time.time())}_{random.randint(1000, 9999)}"
    is_native = payload.apply_mode != "external"

    record = {
        "id": app_id,
        "opportunity_id": payload.opportunity_id or "gen_opp",
        "opportunity_title": payload.opportunity_title or "General Application",
        "organization": payload.organization or "Partner Employer",
        "candidate_name": payload.candidate_name,
        "candidate_email": payload.candidate_email,
        "resume_text": payload.resume_text[:500] if payload.resume_text else "",
        "portfolio_url": payload.portfolio_url or "",
        "cover_note": payload.cover_note or "Interested in pursuing this opportunity.",
        "mode": "Mode A (Native Direct Post)" if is_native else "Mode B (Assisted Auto-Apply)",
        "status": "Submitted",
        "created_at": datetime.now().isoformat()
    }
    if _use_sql_db():
        try:
            with session_scope() as db:
                record = ApplicationRepository.create_application(db, record)
        except Exception as exc:
            logger.error("PostgreSQL application insert failed: %s", sanitize_db_error(exc))
            raise HTTPException(status_code=503, detail="Database temporarily unavailable while saving application.")
    else:
        real_in_memory_applications.insert(0, record)

    invalidate_cache_namespace("applications")
    return {
        "success": True,
        "message": f"Application submitted successfully via AutoHire! ({record['mode']})",
        "application": record,
        "redirect_url": None if is_native else f"https://google.com/search?q={record['organization']}+{record['opportunity_title']}"
    }

@app.get("/api/applications/status")
def real_application_status(email: str = ""):
    apps_key = make_cache_key("apps_status", hash_identity(email) if email else "all", "sql" if _use_sql_db() else "mem", len(real_in_memory_applications))
    if _use_sql_db():
        cached_apps = cache_get_json("applications", apps_key)
        if isinstance(cached_apps, dict):
            return cached_apps
        try:
            with session_scope() as db:
                apps = ApplicationRepository.list_applications(db, email=email)
            payload = {"success": True, "total": len(apps), "applications": apps}
            cache_set_json("applications", apps_key, payload, cache_ttl_for("dashboard"))
            return payload
        except Exception as exc:
            logger.error("PostgreSQL application listing failed: %s", sanitize_db_error(exc))
            raise HTTPException(status_code=503, detail="Database temporarily unavailable while fetching applications.")

    apps = real_in_memory_applications
    if email:
        apps = [a for a in apps if a["candidate_email"].lower() == email.lower()]
    return {"success": True, "total": len(apps), "applications": apps}

@app.post("/api/applications/cover-letter")
def real_generate_cover_letter(payload: RealCoverLetterRequest):
    name = payload.candidate_name or "Applicant"
    title = payload.opportunity_title or "Software Engineering Role"
    org = payload.organization or "your organization"
    skills = ", ".join(payload.key_skills) if payload.key_skills else "Fullstack Software Engineering, Python, React, REST APIs"

    letter = f"Dear Hiring Team at {org},\n\nI am writing to express my strong enthusiasm for the {title} position. With verified expertise in {skills}, I have engineered robust systems and delivered scalable technical solutions.\n\nThank you for your consideration.\n\nBest regards,\n{name}"
    return {"success": True, "cover_letter": letter}


import hashlib
import secrets
import json
from typing import List, Dict, Any, Tuple, Optional
from fastapi import UploadFile, File, Form, HTTPException
from resume_profile_utils import parse_and_embed_resume, resolve_profile_identity


def _load_persisted_users() -> List[Dict[str, Any]]:
    if not USERS_JSON_PATH.exists():
        return []
    try:
        with open(USERS_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception as e:
        print("[USERS LOAD ERROR]:", e)
        return []

def _save_persisted_users(users: List[Dict[str, Any]]) -> bool:
    try:
        write_json_atomic(USERS_JSON_PATH, users)
        return True
    except Exception as e:
        print("[USERS SAVE ERROR]:", e)
        return False

def _hash_permanent_password(password: str) -> Tuple[str, str]:
    salt = secrets.token_hex(16)
    try:
        h = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=16384, r=8, p=1, dklen=64).hex()
        return salt, h
    except Exception:
        h = hashlib.sha256((password + salt).encode("utf-8")).hexdigest()
        return salt, h

def _verify_candidate_password(password: str, salt: str, password_hash: str) -> bool:
    if not password_hash:
        return True
    if salt:
        try:
            h = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=16384, r=8, p=1, dklen=64).hex()
            if h == password_hash:
                return True
        except Exception:
            pass
        try:
            h = hashlib.sha256((password + salt).encode("utf-8")).hexdigest()
            if h == password_hash:
                return True
        except Exception:
            pass
    if password == password_hash:
        return True
    return False

@app.post("/api/resume/parse-autofill")
@app.post("/api/rag/resume-autofill")
async def backendreal_parse_autofill_resume(
    resumeFile: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form("")
):
    """
    Context-Aware Document Intelligence & RAG Auto-Fill endpoint:
    - Extracts layout-preserving text and tables from PDF, DOCX, or raw input
    - Classifies document type (resume, cv, cover_letter, job_application, other)
    - Performs hybrid Regex + spaCy NLP + grounded LLM + Pydantic validation
    - Auto-fills only verified high-confidence fields on valid resumes/CVs
    - Stores passages into Vector Store for RAG matching only when valid resume/CV
    """
    target_file = resumeFile or file
    text = (resume_text or "").strip()
    filename = "uploaded_resume.txt"
    content_bytes: Optional[bytes] = None

    if target_file:
        filename = target_file.filename or "uploaded_resume.pdf"
        try:
            content_bytes = await target_file.read()
        except Exception as e:
            print("[PARSE-AUTOFILL ERROR]:", e)

    result = await anyio.to_thread.run_sync(
        lambda: parse_and_embed_resume(text, filename=filename, file_bytes=content_bytes)
    )

    # Ingest chunks into persistent vector DB only for valid resume/CV documents (avoid unbounded in-memory cache)
    if result.get("allow_autofill") and result.get("chunks"):
        try:
            await anyio.to_thread.run_sync(
                lambda: index_resume_chunks_to_chroma(
                    result["chunks"],
                    candidate_name=result.get("data", {}).get("fullName") or "Candidate",
                    email=result.get("data", {}).get("emailAddress", ""),
                    domain=result.get("data", {}).get("preferredDomain", ""),
                    skills=[s.get("name", "") for s in (result.get("skills") or []) if s.get("name")],
                    filename=filename,
                )
            )
        except Exception as idx_err:
            print("[CHROMA RESUME INDEX WARNING]:", idx_err)

    # Persist structured resume metadata cleanly into PostgreSQL without storing credentials
    if result.get("allow_autofill") and _use_sql_db():
        try:
            text_seed = (result.get("extracted_text") or text or filename or "").encode("utf-8", errors="ignore")
            content_digest = hashlib.sha256(text_seed).hexdigest()
            telem = result.get("telemetry") or {}

            def _persist_resume_meta() -> int:
                with session_scope() as db:
                    rec = ResumeRepository.save_resume_metadata(
                        db,
                        content_hash=content_digest,
                        filename=filename,
                        email=(result.get("data") or {}).get("emailAddress", ""),
                        document_type=str(result.get("document_type") or "resume"),
                        extraction_method=str(telem.get("extraction_method") or "text"),
                        detected_domain=str((result.get("data") or {}).get("preferredDomain") or ""),
                        parsed_profile=result.get("data") or {},
                        skills=[s.get("name", "") for s in (result.get("skills") or []) if s.get("name")],
                        chunk_count=len(result.get("chunks") or []),
                        vector_collection=str(telem.get("collection") or ""),
                    )
                    return rec.id

            resume_db_id = await anyio.to_thread.run_sync(_persist_resume_meta)
            if isinstance(result.get("telemetry"), dict):
                result["telemetry"]["resume_record_id"] = resume_db_id
        except Exception as db_err:
            logger.warning("PostgreSQL resume metadata warning: %s", sanitize_db_error(db_err))

    return result

@app.get("/api/auth/profiles")
@app.get("/api/profiles")
def get_stored_profiles():
    """
    Returns stored candidate profiles formatted for Google Sign-In style profile selection.
    """
    profiles_key = make_cache_key("profiles_list", "sql" if _use_sql_db() else str(USERS_JSON_PATH))
    cached_profiles = cache_get_json("profiles", profiles_key)
    if isinstance(cached_profiles, dict):
        return cached_profiles

    if _use_sql_db():
        try:
            with session_scope() as db:
                profiles = UserRepository.list_public_profiles(db)
            payload = {"success": True, "total": len(profiles), "profiles": profiles}
            cache_set_json("profiles", profiles_key, payload, cache_ttl_for("dashboard"))
            return payload
        except Exception as exc:
            logger.error("PostgreSQL profiles query failed: %s", sanitize_db_error(exc))
            raise HTTPException(status_code=503, detail="Database temporarily unavailable while listing profiles.")

    users = _load_persisted_users()
    profiles = []
    for u in users:
        p = u.get("profile") or {}
        name = u.get("name") or p.get("fullName") or u.get("email", "").split("@")[0] or "Candidate"
        email = u.get("email") or p.get("emailAddress") or ""
        if not email:
            continue
        picture = p.get("picture") or u.get("picture") or ""
        gh_user = p.get("githubUsername") or u.get("githubUsername") or ""
        li_user = p.get("linkedinUsername") or u.get("linkedinUsername") or ""
        role = p.get("userType") or "Student"
        domain = p.get("preferredDomain") or "Artificial Intelligence"
        profiles.append({
            "id": u.get("id"),
            "name": name,
            "email": email,
            "picture": picture,
            "githubUsername": gh_user,
            "linkedinUsername": li_user,
            "role": role,
            "preferredDomain": domain,
            "hasPermanentPassword": bool(u.get("passwordHash") or u.get("password"))
        })
    return {"success": True, "total": len(profiles), "profiles": profiles}

@app.post("/api/auth/register")
@app.post("/submit-registration")
async def register_candidate_profile(request: Request):
    """
    Registers and persists candidate profile with permanent password in Python backend.
    """
    # Read either form-data or JSON payload
    data = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            data = await request.json()
        except Exception:
            data = {}
    else:
        form = await request.form()
        data = dict(form)

    full_name = data.get("fullName") or data.get("name") or "Candidate"
    email = (data.get("emailAddress") or data.get("email") or "").strip().lower()
    mobile = data.get("mobileNumber") or data.get("mobile") or ""
    dob = data.get("dob") or ""
    location = data.get("location") or ""
    password = data.get("password") or ""
    user_type = data.get("userType") or "student"
    experience_level = data.get("experienceLevel") or "fresher"
    preferred_domain = data.get("preferredDomain") or "ai"
    skills = data.get("skills") or data.get("technicalSkills") or ""
    certification_details = data.get("certificationDetails") or ""
    leetcode_profile = data.get("leetcodeProfile") or data.get("leetcode") or ""
    github_profile = data.get("githubProfile") or ""
    linkedin_profile = data.get("linkedinProfile") or ""
    github_username = data.get("githubUsername") or ""
    linkedin_username = data.get("linkedinUsername") or ""
    picture = data.get("picture") or ""
    projects_raw = data.get("projects")
    projects = []
    if isinstance(projects_raw, str):
        try:
            projects = json.loads(projects_raw)
        except Exception:
            projects = []
    elif isinstance(projects_raw, list):
        projects = projects_raw

    if not email:
        raise HTTPException(status_code=400, detail="Email address is required.")

    if _use_sql_db():
        try:
            salt, p_hash = _hash_permanent_password(password) if password else ("", "")

            def _upsert_sql_user():
                with session_scope() as db:
                    existing_row = UserRepository.get_by_email(db, email)
                    existing_user_dict = existing_row.to_legacy_dict(include_auth_secrets=True) if existing_row else {}
                    existing_profile_dict = existing_user_dict.get("profile") or {}

                    def _pick_sql(new_val, prev_val, default=""):
                        if new_val is not None and str(new_val).strip() != "":
                            return new_val
                        if prev_val is not None and str(prev_val).strip() != "":
                            return prev_val
                        return default

                    merged_proj = projects if projects else (existing_profile_dict.get("projects") or existing_user_dict.get("projects") or [])
                    sql_profile = {
                        **existing_profile_dict,
                        "fullName": _pick_sql(full_name if full_name != "Candidate" else "", existing_profile_dict.get("fullName"), "Candidate"),
                        "emailAddress": email,
                        "mobileNumber": _pick_sql(mobile, existing_profile_dict.get("mobileNumber"), ""),
                        "dob": _pick_sql(dob, existing_profile_dict.get("dob"), ""),
                        "location": _pick_sql(location, existing_profile_dict.get("location"), ""),
                        "userType": _pick_sql(data.get("userType"), existing_profile_dict.get("userType"), "student"),
                        "experienceLevel": _pick_sql(data.get("experienceLevel"), existing_profile_dict.get("experienceLevel"), "fresher"),
                        "preferredDomain": _pick_sql(data.get("preferredDomain"), existing_profile_dict.get("preferredDomain"), "ai"),
                        "skills": _pick_sql(skills, existing_profile_dict.get("skills"), ""),
                        "certificationDetails": _pick_sql(certification_details, existing_profile_dict.get("certificationDetails"), ""),
                        "leetcodeProfile": _pick_sql(leetcode_profile, existing_profile_dict.get("leetcodeProfile"), ""),
                        "githubProfile": _pick_sql(github_profile, existing_profile_dict.get("githubProfile"), ""),
                        "githubUsername": _pick_sql(github_username, existing_profile_dict.get("githubUsername"), ""),
                        "linkedinProfile": _pick_sql(linkedin_profile, existing_profile_dict.get("linkedinProfile"), ""),
                        "linkedinUsername": _pick_sql(linkedin_username, existing_profile_dict.get("linkedinUsername"), ""),
                        "picture": _pick_sql(picture, existing_profile_dict.get("picture"), ""),
                        "projects": merged_proj,
                    }
                    payload_user = {
                        "id": existing_user_dict.get("id") or secrets.token_hex(16),
                        "name": sql_profile["fullName"],
                        "email": email,
                        "passwordSalt": salt or existing_user_dict.get("passwordSalt", ""),
                        "passwordHash": p_hash or existing_user_dict.get("passwordHash", ""),
                        "picture": sql_profile["picture"],
                        "location": sql_profile["location"],
                        "skills": sql_profile["skills"],
                        "certificationDetails": sql_profile["certificationDetails"],
                        "leetcodeProfile": sql_profile["leetcodeProfile"],
                        "githubProfile": sql_profile["githubProfile"],
                        "githubUsername": sql_profile["githubUsername"],
                        "linkedinProfile": sql_profile["linkedinProfile"],
                        "linkedinUsername": sql_profile["linkedinUsername"],
                        "projects": merged_proj,
                        "profile": sql_profile,
                        "isVerified": True,
                        "emailVerified": True,
                    }
                    saved = UserRepository.upsert_user(db, payload_user)
                    return saved.to_legacy_dict(include_auth_secrets=False), dict(saved.profile_json or {})

            user_obj, profile_obj = await anyio.to_thread.run_sync(_upsert_sql_user)
        except Exception as exc:
            logger.error("PostgreSQL user registration failed: %s", sanitize_db_error(exc))
            raise HTTPException(status_code=503, detail="Database temporarily unavailable during registration.")
    else:
        users = _load_persisted_users()
        existing_idx = next((i for i, u in enumerate(users) if (u.get("email") or "").lower() == email), -1)
        existing_user = users[existing_idx] if existing_idx >= 0 else {}
        existing_profile = existing_user.get("profile") or {}

        def _pick(new_val, prev_val, default=""):
            if new_val is not None and str(new_val).strip() != "":
                return new_val
            if prev_val is not None and str(prev_val).strip() != "":
                return prev_val
            return default

        salt, p_hash = ("", "")
        if password:
            salt, p_hash = _hash_permanent_password(password)

        merged_projects = projects if projects else (existing_profile.get("projects") or existing_user.get("projects") or [])
        profile_obj = {
            **existing_profile,
            "fullName": _pick(full_name if full_name != "Candidate" else "", existing_profile.get("fullName"), "Candidate"),
            "emailAddress": email,
            "mobileNumber": _pick(mobile, existing_profile.get("mobileNumber"), ""),
            "dob": _pick(dob, existing_profile.get("dob"), ""),
            "location": _pick(location, existing_profile.get("location"), ""),
            "userType": _pick(data.get("userType"), existing_profile.get("userType"), "student"),
            "experienceLevel": _pick(data.get("experienceLevel"), existing_profile.get("experienceLevel"), "fresher"),
            "preferredDomain": _pick(data.get("preferredDomain"), existing_profile.get("preferredDomain"), "ai"),
            "skills": _pick(skills, existing_profile.get("skills"), ""),
            "certificationDetails": _pick(certification_details, existing_profile.get("certificationDetails"), ""),
            "leetcodeProfile": _pick(leetcode_profile, existing_profile.get("leetcodeProfile"), ""),
            "githubProfile": _pick(github_profile, existing_profile.get("githubProfile"), ""),
            "githubUsername": _pick(github_username, existing_profile.get("githubUsername"), ""),
            "linkedinProfile": _pick(linkedin_profile, existing_profile.get("linkedinProfile"), ""),
            "linkedinUsername": _pick(linkedin_username, existing_profile.get("linkedinUsername"), ""),
            "picture": _pick(picture, existing_profile.get("picture"), ""),
            "projects": merged_projects
        }

        user_obj = {
            "id": existing_user.get("id") if existing_idx >= 0 else secrets.token_hex(16),
            "name": profile_obj["fullName"],
            "email": email,
            "passwordSalt": salt or existing_user.get("passwordSalt", ""),
            "passwordHash": p_hash or existing_user.get("passwordHash", ""),
            "password": password or existing_user.get("password", ""),
            "picture": profile_obj["picture"],
            "location": profile_obj["location"],
            "skills": profile_obj["skills"],
            "certificationDetails": profile_obj["certificationDetails"],
            "leetcodeProfile": profile_obj["leetcodeProfile"],
            "githubProfile": profile_obj["githubProfile"],
            "githubUsername": profile_obj["githubUsername"],
            "linkedinProfile": profile_obj["linkedinProfile"],
            "linkedinUsername": profile_obj["linkedinUsername"],
            "projects": merged_projects,
            "profile": profile_obj,
            "isVerified": True,
            "emailVerified": True
        }

        if existing_idx >= 0:
            users[existing_idx].update(user_obj)
        else:
            users.insert(0, user_obj)

        _save_persisted_users(users)

    # Index non-secret searchable summary chunks into persistent ChromaDB without modifying users.json
    try:
        profile_summary = ". ".join(
            p for p in [
                f"Candidate: {profile_obj['fullName']}",
                f"Role Type: {profile_obj['userType']}",
                f"Preferred Domain: {profile_obj['preferredDomain']}",
                f"Experience Level: {profile_obj['experienceLevel']}",
                f"Location: {profile_obj['location']}" if profile_obj.get("location") else "",
                f"Skills: {profile_obj['skills']}" if profile_obj.get("skills") else "",
                f"Certifications: {profile_obj['certificationDetails']}" if profile_obj.get("certificationDetails") else "",
            ] if p
        )
        await anyio.to_thread.run_sync(
            lambda: index_resume_chunks_to_chroma(
                [{"chunk_id": "profile_summary", "content": profile_summary}],
                candidate_name=profile_obj["fullName"],
                email=email,
                domain=profile_obj["preferredDomain"],
                skills=[s.strip() for s in str(profile_obj.get("skills") or "").split(",") if s.strip()],
                filename="profile_registration",
            )
        )
    except Exception as idx_err:
        print("[CHROMA PROFILE INDEX WARNING]:", idx_err)

    await anyio.to_thread.run_sync(invalidate_cache_namespace, "profiles")

    return {
        "success": True,
        "message": f"Profile for {full_name} created and saved with permanent credentials successfully!",
        "user": user_obj,
        "profile": profile_obj
    }

@app.post("/api/auth/login")
async def login_candidate_profile(request: Request):
    """
    Authenticates candidate using permanent password in Python backend.
    """
    data = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            data = await request.json()
        except Exception:
            data = {}
    else:
        form = await request.form()
        data = dict(form)

    email = (data.get("email") or data.get("emailAddress") or "").strip().lower()
    password = data.get("password") or ""

    if not email:
        raise HTTPException(status_code=400, detail="Email is required.")

    if _use_sql_db():
        try:
            def _authenticate_sql():
                with session_scope() as db:
                    row = UserRepository.get_by_email(db, email)
                    if not row:
                        return None, False
                    stored_salt = row.password_salt or ""
                    stored_hash = row.password_hash or ""
                    plain_pass = row.legacy_password or ""
                    if stored_hash:
                        valid = _verify_candidate_password(password, stored_salt, stored_hash)
                    elif plain_pass:
                        valid = (password == plain_pass)
                    else:
                        salt, p_hash = _hash_permanent_password(password)
                        UserRepository.set_password(db, row, salt=salt, password_hash=p_hash)
                        valid = True
                    return row.to_legacy_dict(include_auth_secrets=False), valid

            user, is_valid = await anyio.to_thread.run_sync(_authenticate_sql)
        except Exception as exc:
            logger.error("PostgreSQL login lookup failed: %s", sanitize_db_error(exc))
            raise HTTPException(status_code=503, detail="Database temporarily unavailable during authentication.")

        if not user:
            raise HTTPException(status_code=404, detail="Account not found. Please create a profile first.")
        if not is_valid:
            raise HTTPException(status_code=401, detail="Incorrect password. Please try again.")
    else:
        users = _load_persisted_users()
        user = next((u for u in users if (u.get("email") or "").lower() == email), None)

        if not user:
            raise HTTPException(status_code=404, detail="Account not found. Please create a profile first.")

        stored_salt = user.get("passwordSalt", "")
        stored_hash = user.get("passwordHash", "")
        plain_pass = user.get("password", "")

        is_valid = False
        if stored_hash:
            is_valid = _verify_candidate_password(password, stored_salt, stored_hash)
        elif plain_pass:
            is_valid = (password == plain_pass)
        else:
            # If no password was set, accept input as new permanent password
            salt, p_hash = _hash_permanent_password(password)
            user["passwordSalt"] = salt
            user["passwordHash"] = p_hash
            user["password"] = password
            _save_persisted_users(users)
            is_valid = True

        if not is_valid:
            raise HTTPException(status_code=401, detail="Incorrect password. Please try again.")

    # Safe user object for client
    candidate_name = user.get("name") or (user.get("profile", {}) or {}).get("fullName") or email.split("@")[0]
    safe_user = {
        "id": user.get("id"),
        "name": candidate_name,
        "email": email,
        "picture": (user.get("profile", {}) or {}).get("picture") or user.get("picture", ""),
        "profile": user.get("profile") or {}
    }

    await anyio.to_thread.run_sync(invalidate_cache_namespace, "profiles")
    session_token = await anyio.to_thread.run_sync(
        create_session_token, safe_user.get("id"), email, candidate_name
    )

    body: Dict[str, Any] = {
        "success": True,
        "message": f"Welcome back, {candidate_name}!",
        "user": safe_user,
        "redirect": "dashboard.html",
    }
    if session_token:
        body["sessionToken"] = session_token
    resp = JSONResponse(content=body)
    if session_token:
        resp.set_cookie(
            key="autohire_session",
            value=session_token,
            httponly=True,
            samesite="lax",
            max_age=86400,
        )
    return resp


@app.post("/api/auth/send-otp")
@app.post("/api/auth/resend-otp")
async def send_or_resend_otp(request: Request):
    """Generate and store a single-use hashed 6-digit OTP in Upstash Redis with strict TTL & resend cooldown."""
    try:
        data = await request.json()
    except Exception:
        data = dict(await request.form())

    email = str(data.get("email") or data.get("targetEmail") or "").strip().lower()
    purpose = str(data.get("purpose") or "login").strip().lower()[:32] or "login"
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Valid email address is required.")

    try:
        challenge = await anyio.to_thread.run_sync(create_otp_challenge, email, purpose)
    except RedisUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if challenge.get("rate_limited"):
        retry_after = int(challenge.get("retry_after_seconds") or 30)
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            content={
                "success": False,
                "secondsRemaining": retry_after,
                "message": f"Please wait {retry_after} second(s) before requesting another verification code.",
            },
        )

    sent, mail_detail = await anyio.to_thread.run_sync(_send_otp_email_sync, email, challenge["otp"])
    allow_dev_no_smtp = os.getenv("AUTOHIRE_ALLOW_DEV_OTP_WITHOUT_SMTP", "false").lower() in {"1", "true", "yes"}
    if not sent and not allow_dev_no_smtp:
        raise HTTPException(status_code=503, detail=f"OTP email delivery unavailable ({mail_detail}).")

    payload: Dict[str, Any] = {
        "success": True,
        "message": "Verification code dispatched.",
        "challengeToken": challenge["challenge_token"],
        "tempToken": challenge["challenge_token"],
        "expiresIn": challenge["expires_in"],
        "storage": challenge["storage"],
    }
    if os.getenv("AUTOHIRE_EXPOSE_DEV_OTP", "false").lower() in {"1", "true", "yes"}:
        payload["devOtp"] = challenge["otp"]
    return payload


@app.post("/api/auth/verify-otp")
async def verify_login_otp(request: Request):
    """Verify a 6-digit OTP once against Upstash Redis; never bypasses verification on Redis errors."""
    try:
        data = await request.json()
    except Exception:
        data = dict(await request.form())

    otp_code = str(data.get("otp") or data.get("code") or "").strip()
    challenge_token = str(data.get("challengeToken") or data.get("tempToken") or "").strip()
    email = str(data.get("email") or "").strip().lower()
    purpose = str(data.get("purpose") or "login").strip().lower()[:32] or "login"

    try:
        res = await anyio.to_thread.run_sync(verify_otp_challenge, otp_code, challenge_token, email, purpose)
    except RedisUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if not res.get("valid"):
        raise HTTPException(status_code=int(res.get("status_code") or 400), detail=res.get("error") or "Invalid OTP.")

    session_token = None
    safe_user = None
    if email:
        if _use_sql_db():
            try:
                def _lookup_verified():
                    with session_scope() as db:
                        row = UserRepository.get_by_email(db, email)
                        return row.to_legacy_dict(include_auth_secrets=False) if row else None

                safe_user = await anyio.to_thread.run_sync(_lookup_verified)
            except Exception as db_exc:
                logger.warning("Verified OTP profile lookup skipped: %s", sanitize_db_error(db_exc))
        else:
            users = _load_persisted_users()
            matched = next((u for u in users if (u.get("email") or "").lower() == email), None)
            if matched:
                safe_user = {k: v for k, v in matched.items() if k not in {"password", "passwordHash", "passwordSalt"}}

        user_id = (safe_user or {}).get("id") or res.get("email_hash")
        name = (safe_user or {}).get("name") or email.split("@")[0]
        session_token = await anyio.to_thread.run_sync(create_session_token, user_id, email, name)

    out: Dict[str, Any] = {
        "success": True,
        "verified": True,
        "message": "OTP verification successful.",
        "user": safe_user,
    }
    if session_token:
        out["sessionToken"] = session_token
    resp = JSONResponse(content=out)
    if session_token:
        resp.set_cookie(
            key="autohire_session",
            value=session_token,
            httponly=True,
            samesite="lax",
            max_age=86400,
        )
    return resp


@app.get("/api/auth/session")
async def get_active_auth_session(request: Request):
    """Validate opaque Redis session token (fails closed with 401/503)."""
    token = _extract_session_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    try:
        session_info = await anyio.to_thread.run_sync(get_session_data, token)
    except RedisUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if not session_info:
        raise HTTPException(status_code=401, detail="Session expired or invalid.")
    return {"success": True, "authenticated": True, "session": session_info}


@app.post("/api/auth/logout")
async def logout_auth_session(request: Request):
    """Revoke temporary Redis session token and clear cookie."""
    token = _extract_session_token(request)
    revoked = await anyio.to_thread.run_sync(revoke_session_token, token) if token else False
    resp = JSONResponse(content={"success": True, "revoked": bool(revoked)})
    resp.delete_cookie("autohire_session")
    return resp

@app.post("/analyzer")
@app.post("/api/analyzer")
@app.post("/api/rag/analyze")
async def backendreal_analyze_resume(
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(""),
    company_skills: Optional[str] = Form(""),
    target_skills: Optional[str] = Form(""),
    candidate_email: Optional[str] = Form("")
):
    import re
    from context_resume_parser.document_extractor import extract_document_with_layout, analyze_document_structure

    text = (resume_text or "").strip()
    layout_info = None
    if file:
        try:
            content_bytes = await file.read()
            layout_info = await anyio.to_thread.run_sync(
                lambda: extract_document_with_layout(content_bytes, filename=file.filename or "resume.pdf")
            )
            if layout_info and layout_info.get("text"):
                text = (layout_info["text"] + "\n" + text).strip()
        except Exception as e:
            print("File extraction error:", e)

    if not text:
        text = "Sample Candidate Resume"

    analyzer_cache_key = make_cache_key(
        "analyzer",
        hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest(),
        (company_skills or "").strip().lower(),
        (target_skills or "").strip().lower(),
        Path(file.filename).suffix.lower() if file and file.filename else ".txt",
        _vector_cache_signature(),
    )
    cached_analysis = await anyio.to_thread.run_sync(cache_get_json, "analyzer", analyzer_cache_key)
    if isinstance(cached_analysis, dict):
        result_copy = dict(cached_analysis)
        if _use_sql_db():
            resolved_email = (candidate_email or "").strip().lower()
            if resolved_email:
                try:
                    def _persist_cached_analysis() -> int:
                        with session_scope() as db:
                            rec = AnalysisRepository.save_analysis_result(
                                db,
                                result_payload=result_copy,
                                email=resolved_email,
                            )
                            return rec.id

                    result_copy["analysis_id"] = await anyio.to_thread.run_sync(_persist_cached_analysis)
                    await anyio.to_thread.run_sync(invalidate_cache_namespace, "analysis_history")
                except Exception as db_err:
                    logger.warning("PostgreSQL analysis history warning: %s", sanitize_db_error(db_err))
        return result_copy

    text_lower = text.lower()
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)

    # 1. Context-Aware Multi-Signal Document Classification
    doc_struct = analyze_document_structure(
        text,
        filename=file.filename if file and file.filename else "resume.txt",
        line_meta=layout_info["line_meta"] if layout_info and not (resume_text or "").strip() else None,
        column_count=layout_info["column_count"] if layout_info else 1,
        page_count=layout_info["page_count"] if layout_info else 1,
        extraction_method=layout_info["extraction_method"] if layout_info else "text",
    )
    is_valid_resume = bool(doc_struct.allow_autofill)
    missing_sections = []
    if not is_valid_resume:
        missing_sections.append(doc_struct.document_type_evidence)

    warning_msg = None if is_valid_resume else f"⚠️ {doc_struct.document_type.replace('_', ' ').title()} Detected: {doc_struct.document_type_evidence}"

    # 2. Accurate Course & Domain Detection
    domain_name = "Engineering & Technology Candidate"
    domain_icon = "💻"
    domain_desc = "Degree background in B.Tech, M.Tech, B.E, M.E, BCA, MCA, or Computer Science."
    discipline = "Engineering"

    if any(k in text_lower for k in ["mbbs", "bds", "b.pharma", "m.pharma", "nursing", "doctor", "clinical", "hospital", "patient", "bls", "acls"]):
        domain_name = "Medical & Healthcare Candidate"
        domain_icon = "🩺"
        domain_desc = "Degree background in Medical Sciences, MBBS, Pharmacy, Nursing, or Clinical Healthcare."
        discipline = "Medical & Healthcare"
    elif any(k in text_lower for k in ["figma", "ui/ux", "illustrator", "photoshop", "fine arts", "b.a", "m.a", "graphic design", "journalism"]):
        domain_name = "Arts, Design & Humanities Candidate"
        domain_icon = "🎨"
        domain_desc = "Degree background in Arts, Fine Arts, UI/UX Design, Literature, Journalism, or Visual Media."
        discipline = "Arts & Humanities"
    elif any(k in text_lower for k in ["b.com", "m.com", "bba", "mba", "finance", "accounting", "power bi", "tableau", "corporate finance"]):
        domain_name = "Business, Commerce & Finance Candidate"
        domain_icon = "📊"
        domain_desc = "Degree background in Commerce, B.Com, M.Com, BBA, MBA, Corporate Finance, or Business Analytics."
        discipline = "Business & Finance"
    elif any(k in text_lower for k in ["b.sc", "m.sc", "physics", "chemistry", "biology", "microbiology", "spss", "statistics"]):
        domain_name = "Pure & Applied Sciences Candidate"
        domain_icon = "🔬"
        domain_desc = "Degree background in B.Sc, M.Sc, Physics, Chemistry, Mathematics, Statistics, or Lab Research."
        discipline = "Pure & Applied Sciences"
    elif any(k in text_lower for k in ["b.ed", "m.ed", "pedagogy", "teaching", "instructor"]):
        domain_name = "Teaching & Education Candidate"
        domain_icon = "📚"
        domain_desc = "Degree background in Pedagogy, B.Ed, M.Ed, STEM Instruction, or Educational Curriculum Design."
        discipline = "Education & Teaching"

    # 3. Multi-Point Score Metrics
    action_verbs = ["achieved", "developed", "managed", "created", "led", "increased", "reduced", "designed", "implemented", "engineered", "launched", "automated", "optimized", "built"]
    found_verbs = list(set([v for v in action_verbs if v in text_lower]))
    numbers = re.findall(r"\b\d+(?:%|\b)", text)

    action_score = min(100, max(30, len(found_verbs) * 20))
    metrics_score = min(100, max(25, len(numbers) * 30))
    structure_score = 90 if is_valid_resume else 40
    length_score = 95 if (120 <= word_count <= 650) else (30 if word_count < 60 else 65)
    ats_score = min(100, max(35, round((action_score * 0.4) + (metrics_score * 0.3) + (structure_score * 0.3))))

    hackathon_prob = min(96, max(45, round((action_score * 0.4) + (structure_score * 0.3) + (ats_score * 0.3))))
    intern_prob = min(94, max(40, round((metrics_score * 0.4) + (length_score * 0.3) + (ats_score * 0.3))))
    total_score = round((hackathon_prob + intern_prob) / 2)
    grade = "Grade A" if total_score >= 85 else ("Grade B+" if total_score >= 75 else ("Grade B" if total_score >= 60 else "Grade C"))

    # 4. Field-Tailored Roadmaps & Knowledge Source Links
    knowledge_sources = {
        "Engineering": [
            {"name": "GeeksforGeeks Computer Science", "url": "https://www.geeksforgeeks.org/"},
            {"name": "MDN Web Docs Architecture", "url": "https://developer.mozilla.org/"},
            {"name": "LeetCode Algorithmic Practice", "url": "https://leetcode.com/"}
        ],
        "Medical & Healthcare": [
            {"name": "PubMed / NCBI Medical Library", "url": "https://pubmed.ncbi.nlm.nih.gov/"},
            {"name": "WHO Clinical Guidelines", "url": "https://www.who.int/publications"}
        ],
        "Arts & Humanities": [
            {"name": "Figma Design Systems Learn", "url": "https://help.figma.com/"},
            {"name": "Web.dev UI Accessibility", "url": "https://web.dev/learn/accessibility/"}
        ],
        "Business & Finance": [
            {"name": "Corporate Finance Institute (CFI)", "url": "https://corporatefinanceinstitute.com/"},
            {"name": "Microsoft Power BI Documentation", "url": "https://learn.microsoft.com/power-bi/"}
        ],
        "Pure & Applied Sciences": [
            {"name": "Kaggle Learn Python & Science", "url": "https://www.kaggle.com/learn"},
            {"name": "SciPy & NumPy Official Docs", "url": "https://scipy.org/"}
        ]
    }.get(discipline, [
        {"name": "GeeksforGeeks Tech Guides", "url": "https://www.geeksforgeeks.org/"},
        {"name": "MDN Web Docs", "url": "https://developer.mozilla.org/"}
    ])

    roadmap = [
        {"title": f"1. Advanced {discipline} Core Mastery", "category": "Core Specialization", "desc": f"Master fundamental concepts, problem solving patterns, and production principles in {discipline}.", "impact": "+20% Selection Boost", "knowledge_source": knowledge_sources[0]["name"], "source_url": knowledge_sources[0]["url"]},
        {"title": "2. Production & Industry Workflow", "category": "Practical Implementation", "desc": "Build an end-to-end practical solution with full documentation and deployment.", "impact": "+15% Interview Odds", "knowledge_source": knowledge_sources[min(1, len(knowledge_sources)-1)]["name"], "source_url": knowledge_sources[min(1, len(knowledge_sources)-1)]["url"]},
        {"title": "3. Verified Capstone Portfolio Project", "category": "Portfolio Showcase", "desc": "Publish a verified portfolio repository showcasing measurable impact.", "impact": "High Profile Visibility", "knowledge_source": knowledge_sources[0]["name"], "source_url": knowledge_sources[0]["url"]}
    ]

    suggested_jobs = [
        {"title": f"Junior {discipline} Specialist", "match_score": min(96, total_score + 5), "reason": f"Matches detected candidate profile in {discipline}.", "matched_skills": ["Core Fundamentals", "Problem Solving"], "missing_skills": ["Advanced Architecture"]},
        {"title": f"Associate {discipline} Intern", "match_score": min(92, total_score + 2), "reason": "Aligns with candidate's educational background.", "matched_skills": ["Technical Writing", "Analysis"], "missing_skills": ["Cloud Infrastructure"]}
    ]
    detected_skills: List[str] = []
    curriculum_alignment: Dict[str, Any] = {}
    parsed_ctx = None
    if is_valid_resume:
        try:
            from context_resume_parser.parser import ContextAwareResumeParser

            parsed_ctx = await anyio.to_thread.run_sync(
                lambda: ContextAwareResumeParser().parse_text(text, pre_analyzed_doc=doc_struct)
            )
            detected_skills = sorted({sk.name.lower() for sk in parsed_ctx.skills if getattr(sk, "name", "")})
            curriculum_alignment = await anyio.to_thread.run_sync(
                lambda: curriculum_engine.match_resume_to_curriculum(text, detected_skills)
            )
            matched_course = curriculum_alignment.get("matched_course") or {}
            if matched_course.get("category"):
                discipline_hint = matched_course.get("category")
        except Exception as curr_err:
            logger.warning("Curriculum/skill enrichment warning: %s", curr_err)

    if is_valid_resume:
        try:
            detected_tokens = [s.strip() for s in re.split(r"[,;\n]+", company_skills or target_skills or "") if s.strip()]
            combined_skills = list(dict.fromkeys([*detected_skills, *detected_tokens])) or [discipline]
            hybrid = await anyio.to_thread.run_sync(
                lambda: recommend_jobs_hybrid(
                    raw_text=text,
                    domain_name=domain_name,
                    detected_skills=combined_skills,
                    company_skills=detected_tokens,
                    education=getattr(parsed_ctx, "education", None),
                    projects=getattr(parsed_ctx, "projects", None),
                    experience=getattr(parsed_ctx, "experience", None),
                    top_k=4,
                )
            )
            if hybrid.get("matches"):
                suggested_jobs = hybrid["matches"]
        except Exception as rec_err:
            print("[HYBRID JOB MATCH WARNING]:", rec_err)

    feedback = []
    if not is_valid_resume:
        feedback.append(warning_msg)
    else:
        feedback.append("✅ Resume Structure Audit: Personal Details and essential sections detected.")
    feedback.append(f"🎓 Candidate Course Classification: {domain_icon} {domain_name}.")
    feedback.append(f"⚡ Action Impact Audit: Found {len(found_verbs)} accomplishment action verbs.")
    feedback.append(f"📊 Quantifiable Metrics: Found {len(numbers)} numerical data points.")
    feedback.append(f"🏷️ Audited ATS Match Score: {ats_score}/100.")

    analysis_response = {
        "success": True,
        "is_valid_resume": is_valid_resume,
        "is_complete_resume": is_valid_resume,
        "missing_sections": missing_sections if not is_valid_resume else [],
        "warning_message": warning_msg,
        "warning_msg": warning_msg,
        "predicted_domain": domain_name,
        "domain_icon": domain_icon,
        "domain_description": domain_desc,
        "domain": {"title": domain_name, "icon": domain_icon, "description": domain_desc},
        "hackathon_probability": hackathon_prob,
        "hackathon_badge": "High Probability" if hackathon_prob > 75 else "Competitive",
        "hackathon_status": "Strong background for competitive hackathons." if hackathon_prob > 75 else "Good baseline.",
        "hackathon_odds": {"score": hackathon_prob, "badge": "High Probability" if hackathon_prob > 75 else "Competitive", "status": "Strong background for competitive hackathons." if hackathon_prob > 75 else "Good baseline."},
        "internship_probability": intern_prob,
        "internship_badge": "Competitive" if intern_prob > 70 else "Building Foundation",
        "internship_status": "Profile shows active qualification capabilities.",
        "internship_odds": {"score": intern_prob, "badge": "Competitive" if intern_prob > 70 else "Building Foundation", "status": "Profile shows active qualification capabilities."},
        "total_score": total_score,
        "grade": grade,
        "overall_score": {"score": total_score, "grade": grade},
        "action_score": action_score,
        "metrics_score": metrics_score,
        "structure_score": structure_score,
        "length_score": length_score,
        "ats_score": ats_score,
        "metrics": {"action_verbs": action_score, "metrics_presence": metrics_score, "structure": structure_score, "length_balance": length_score, "ats_match": ats_score},
        "feedback": feedback,
        "detected_skills": detected_skills,
        "curriculum_alignment": curriculum_alignment or None,
        "study_roadmap": roadmap,
        "roadmap": roadmap,
        "knowledge_sources": knowledge_sources,
        "suggested_jobs": suggested_jobs,
        "job_matches": suggested_jobs,
        "precision_study_manual": f"# {domain_name} Precision Manual\n\n- Candidate Field: {discipline}\n- ATS Readiness: {ats_score}/100\n- Primary Goal: Master core theoretical background and practical implementation in {discipline}."
    }

    def _prepare_analyzer_cache_payload(obj: Any) -> Any:
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "evidence_quote" and isinstance(v, str) and "not mentioned" not in v.lower():
                    out[k] = "Verified in resume text."
                else:
                    out[k] = _prepare_analyzer_cache_payload(v)
            return out
        if isinstance(obj, list):
            return [_prepare_analyzer_cache_payload(item) for item in obj]
        return obj

    await anyio.to_thread.run_sync(
        cache_set_json,
        "analyzer",
        analyzer_cache_key,
        _prepare_analyzer_cache_payload(analysis_response),
        cache_ttl_for("analyzer"),
    )

    if _use_sql_db():
        resolved_email = (candidate_email or "").strip().lower()
        if not resolved_email and parsed_ctx is not None:
            contact_obj = getattr(parsed_ctx, "contact", None)
            resolved_email = str(getattr(contact_obj, "email", "") or "").strip().lower()

        try:
            def _persist_analysis() -> int:
                with session_scope() as db:
                    rec = AnalysisRepository.save_analysis_result(
                        db,
                        result_payload=analysis_response,
                        email=resolved_email,
                    )
                    return rec.id

            analysis_response["analysis_id"] = await anyio.to_thread.run_sync(_persist_analysis)
            await anyio.to_thread.run_sync(invalidate_cache_namespace, "analysis_history")
        except Exception as db_err:
            logger.warning("PostgreSQL analysis history warning: %s", sanitize_db_error(db_err))

    return analysis_response


@app.get("/api/analysis/history")
async def get_analysis_history(email: str = "", limit: int = 20):
    """Retrieve persisted resume analysis history for a candidate without loading entire tables into RAM."""
    if not email.strip():
        return {"success": True, "total": 0, "history": []}
    if not _use_sql_db():
        return {"success": True, "total": 0, "history": [], "database_active": False}

    hist_key = make_cache_key("analysis_history", hash_identity(email), int(limit or 20))
    cached_hist = await anyio.to_thread.run_sync(cache_get_json, "analysis_history", hist_key)
    if isinstance(cached_hist, dict):
        return cached_hist

    try:
        def _fetch_history():
            with session_scope() as db:
                return AnalysisRepository.list_history_by_email(db, email=email, limit=limit)

        rows = await anyio.to_thread.run_sync(_fetch_history)
        payload = {"success": True, "total": len(rows), "history": rows, "database_active": True}
        await anyio.to_thread.run_sync(cache_set_json, "analysis_history", hist_key, payload, cache_ttl_for("dashboard"))
        return payload
    except Exception as exc:
        logger.error("PostgreSQL analysis history read failed: %s", sanitize_db_error(exc))
        raise HTTPException(status_code=503, detail="Database temporarily unavailable while reading analysis history.")


class UnifiedChatRequest(BaseModel):
    query: str
    user_email: Optional[str] = "guest@autohire.ai"
    top_k: Optional[int] = 3
    min_similarity: Optional[float] = None
    category: Optional[str] = None


@app.post("/api/chat")
async def unified_rag_chat(request: UnifiedChatRequest):
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    top_k = max(1, min(20, int(request.top_k or 3)))
    chat_key = make_cache_key(
        "rag_chat", query, top_k, request.min_similarity, request.category, _vector_cache_signature()
    )
    cached_chat = await anyio.to_thread.run_sync(cache_get_json, "rag", chat_key)
    if isinstance(cached_chat, dict):
        return {"user": request.user_email, **cached_chat}

    rag_result = await anyio.to_thread.run_sync(
        lambda: retrieve_rag_context(
            query=query,
            collection_key="rag",
            top_k=top_k,
            min_similarity=request.min_similarity,
            category=request.category,
        )
    )
    retrieved_chunks = rag_result.get("retrieved_context") or []
    if not retrieved_chunks:
        cacheable = {
            "query": query,
            "retrieved_context": [],
            "answer": "No closely matching knowledge base passages met the relevance threshold for this query.",
            "backend": rag_result["backend"],
            "collection": rag_result["collection"],
            "embedding_model": rag_result["embedding_model"],
            "embedding_dimension": rag_result["embedding_dimension"],
            "similarity_scores": [],
        }
        await anyio.to_thread.run_sync(cache_set_json, "rag", chat_key, cacheable, cache_ttl_for("rag"))
        return {"user": request.user_email, **cacheable}

    cacheable = {
        "query": query,
        "retrieved_context": retrieved_chunks,
        "answer": "Based on knowledge base:\n" + "\n".join(retrieved_chunks),
        "backend": rag_result["backend"],
        "collection": rag_result["collection"],
        "embedding_model": rag_result["embedding_model"],
        "embedding_dimension": rag_result["embedding_dimension"],
        "similarity_scores": [m["similarity"] for m in rag_result["matches"]],
    }
    await anyio.to_thread.run_sync(cache_set_json, "rag", chat_key, cacheable, cache_ttl_for("rag"))
    return {"user": request.user_email, **cacheable}


@app.get("/api/rag/search")
async def unified_rag_search(q: str = "", prompt: str = "", k: int = 5, category: str = "all"):
    query = (prompt or q or "").strip()
    effective_k = max(1, min(20, int(k or 5)))
    if not query:
        return {"success": True, "query": "", "count": 0, "results": []}

    search_key = make_cache_key("rag_search", query, effective_k, category, _vector_cache_signature())
    cached_search = await anyio.to_thread.run_sync(cache_get_json, "rag", search_key)
    if isinstance(cached_search, dict):
        return cached_search

    rag_res = await anyio.to_thread.run_sync(
        lambda: retrieve_rag_context(
            query=query,
            collection_key="rag",
            top_k=effective_k,
            category=category,
        )
    )
    results = [
        {
            "id": m["id"],
            "title": (m["metadata"] or {}).get("title") or m["id"],
            "category": (m["metadata"] or {}).get("category", "General"),
            "similarityScore": f"{round(m['similarity'] * 100)}%",
            "similarity": m["similarity"],
        }
        for m in rag_res["matches"]
    ]
    payload = {
        "success": True,
        "query": query,
        "count": len(results),
        "results": results,
        "backend": rag_res["backend"],
        "embedding_model": rag_res["embedding_model"],
        "embedding_dimension": rag_res["embedding_dimension"],
    }
    await anyio.to_thread.run_sync(cache_set_json, "rag", search_key, payload, cache_ttl_for("rag"))
    return payload


@app.get("/api/courses")
async def unified_list_courses(
    query: str = "",
    level: Optional[str] = None,
    category: Optional[str] = None,
    semantic: bool = False,
):
    course_key = make_cache_key(
        "courses_list",
        query.strip().lower(),
        level,
        category,
        bool(semantic),
        _vector_cache_signature() if semantic else None,
    )
    cached_courses = await anyio.to_thread.run_sync(cache_get_json, "courses", course_key)
    if isinstance(cached_courses, dict):
        return cached_courses

    courses = curriculum_engine.search_courses(query=query, level=level, category=category)
    payload: Dict[str, Any] = {
        "total_courses": len(curriculum_engine.courses),
        "categories": curriculum_engine.categories,
        "levels": curriculum_engine.levels,
        "courses": courses,
    }
    if semantic and (query or "").strip():
        try:
            rag_res = await anyio.to_thread.run_sync(
                lambda: retrieve_rag_context(
                    query=query.strip(),
                    collection_key="rag",
                    top_k=8,
                    category=category,
                )
            )
            payload["semantic_matches"] = [
                {
                    "id": m["id"],
                    "title": (m["metadata"] or {}).get("title") or m["id"],
                    "category": (m["metadata"] or {}).get("category", "General"),
                    "text": m["text"],
                    "similarity": m["similarity"],
                }
                for m in (rag_res.get("matches") or [])
            ]
            payload["embedding_model"] = rag_res.get("embedding_model")
            payload["embedding_dimension"] = rag_res.get("embedding_dimension")
        except Exception as sem_err:
            logger.warning("Course semantic search fallback warning: %s", sem_err)
            payload["semantic_matches"] = []
    await anyio.to_thread.run_sync(cache_set_json, "courses", course_key, payload, cache_ttl_for("courses"))
    return payload


@app.get("/api/courses/semantic-search")
async def unified_course_semantic_search(q: str = "", category: Optional[str] = None, top_k: int = 8):
    query = (q or "").strip()
    if not query:
        return {"success": True, "query": "", "count": 0, "matches": []}
    eff_k = max(1, min(20, int(top_k or 8)))
    course_sem_key = make_cache_key("courses_sem", query.lower(), category, eff_k, _vector_cache_signature())
    cached_sem = await anyio.to_thread.run_sync(cache_get_json, "courses", course_sem_key)
    if isinstance(cached_sem, dict):
        return cached_sem

    rag_res = await anyio.to_thread.run_sync(
        lambda: retrieve_rag_context(
            query=query,
            collection_key="rag",
            top_k=eff_k,
            category=category,
        )
    )
    course_hits = [
        m for m in (rag_res.get("matches") or []) if str(m.get("id", "")).startswith("course::")
    ] or (rag_res.get("matches") or [])
    payload = {
        "success": True,
        "query": query,
        "count": len(course_hits),
        "backend": rag_res.get("backend"),
        "vector_store": rag_res.get("vector_store", "chroma"),
        "embedding_model": rag_res.get("embedding_model"),
        "embedding_dimension": rag_res.get("embedding_dimension"),
        "matches": [
            {
                "id": m["id"],
                "title": (m["metadata"] or {}).get("title") or m["id"],
                "category": (m["metadata"] or {}).get("category", "General"),
                "similarity": m["similarity"],
                "text": m["text"],
            }
            for m in course_hits
        ],
    }
    await anyio.to_thread.run_sync(cache_set_json, "courses", course_sem_key, payload, cache_ttl_for("courses"))
    return payload


@app.get("/api/courses/{course_name}/subjects")
async def unified_course_subjects(course_name: str):
    details = curriculum_engine.get_course_details(course_name)
    if not details:
        raise HTTPException(status_code=404, detail=f"Course '{course_name}' not found in syllabus database")
    return details


@app.post("/api/courses/audit-custom")
async def unified_audit_custom_course(
    target_course: str = Form(...),
    resume_text: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    from context_resume_parser.document_extractor import extract_document_with_layout

    raw_text = (resume_text or "").strip()
    if file:
        try:
            contents = await file.read()
            layout_info = await anyio.to_thread.run_sync(
                lambda: extract_document_with_layout(contents, filename=file.filename or "resume.pdf")
            )
            extracted = (layout_info or {}).get("text") or ""
            if extracted:
                raw_text = (extracted + "\n" + raw_text).strip()
        except Exception:
            pass

    details = curriculum_engine.get_course_details(target_course)
    if not details:
        raise HTTPException(status_code=404, detail=f"Course '{target_course}' not found")

    detected_skills = (
        sorted({sk.name.lower() for sk in parse_resume_context_aware(raw_text).skills if getattr(sk, "name", "")})
        if raw_text
        else []
    )
    audit = curriculum_engine.audit_course_subjects(details, raw_text, detected_skills)
    pathway = curriculum_engine.get_higher_education_pathway(details)

    return {
        "course_name": details["course_name"],
        "course_level": details["course_level"],
        "category": details["category"],
        "curriculum_score": audit["curriculum_coverage_score"],
        "mastered_count": len(audit["mastered_subjects"]),
        "partial_count": len(audit["partial_subjects"]),
        "gap_count": len(audit["gap_subjects"]),
        "mastered_subjects": audit["mastered_subjects"],
        "partial_subjects": audit["partial_subjects"],
        "gap_subjects": audit["gap_subjects"],
        "all_evaluations": audit["all_evaluations"],
        "higher_education_pathway": pathway,
    }


@app.get("/{file_path:path}")
def serve_static_file(file_path: str):
    """
    Serves static HTML, CSS, JS, and media files directly from the workspace root.
    """
    clean_path = file_path.strip("/") if file_path else "index.html"
    if not clean_path:
        clean_path = "index.html"
    target = BASE_DIR / clean_path
    if target.is_file():
        return FileResponse(target)
    raise HTTPException(status_code=404, detail=f"File {file_path} not found")


def resolve_server_bind() -> tuple[str, int]:
    """Resolve host and port dynamically for Render ($PORT on 0.0.0.0) and local development."""
    port_raw = (os.getenv("PORT") or "5501").strip()
    try:
        port = int(port_raw)
    except ValueError:
        port = 5501
    explicit_host = (os.getenv("HOST") or "").strip()
    if explicit_host:
        host = explicit_host
    elif os.getenv("RENDER") or os.getenv("PORT"):
        host = "0.0.0.0"
    else:
        host = "127.0.0.1"
    return host, port


if __name__ == "__main__":
    import uvicorn

    bind_host, bind_port = resolve_server_bind()
    uvicorn.run(
        app,
        host=bind_host,
        port=bind_port,
        log_level="info",
    )