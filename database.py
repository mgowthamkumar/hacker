"""Lightweight SQLAlchemy + psycopg 3 database engine and session management for Supabase PostgreSQL."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional, Tuple
from urllib.parse import parse_qsl, unquote

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool

logger = logging.getLogger("autohire.database")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

_ENGINE_LOCK = threading.RLock()
_ENGINE: Optional[Engine] = None
_SESSION_FACTORY: Optional[sessionmaker[Session]] = None
_ENGINE_SIGNATURE: Optional[Tuple[str, int, int]] = None

_VALID_DB_MODES = {"auto", "postgres", "json"}


def sanitize_db_error(exc: Exception) -> str:
    """Redact any embedded credentials/DSNs before logging or returning database errors."""
    msg = str(exc) or type(exc).__name__
    msg = re.sub(r"([a-zA-Z0-9_+.-]+://)([^/@\s]+@)", r"\1***@", msg)
    msg = re.sub(r"password=([^\s'\";]+)", "password=***", msg, flags=re.IGNORECASE)
    return msg[:260]


def get_db_backend_mode() -> str:
    """Return configured database mode: 'auto' (default), 'postgres', or 'json' (rollback)."""
    raw = (os.getenv("AUTOHIRE_DB_BACKEND") or "auto").strip().lower()
    if raw not in _VALID_DB_MODES:
        raise ValueError(f"Unsupported AUTOHIRE_DB_BACKEND '{raw}'. Expected one of {sorted(_VALID_DB_MODES)}.")
    return raw


def _raw_database_url() -> str:
    return (os.getenv("DATABASE_URL") or "").strip()


def is_database_configured() -> bool:
    return bool(_raw_database_url())


def parse_database_url(raw_url: str) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """
    Parse DATABASE_URL into a safe SQLAlchemy URL + connect_args + redacted diagnostic metadata.
    Supports postgresql://, postgres://, postgresql+psycopg://, and sqlite:// (tests only).
    Handles passwords containing special characters cleanly without unsafe logging.
    """
    raw = (raw_url or "").strip()
    if not raw:
        raise RuntimeError("DATABASE_URL environment variable is not configured.")

    if raw.startswith("sqlite:"):
        meta = {
            "dialect": "sqlite",
            "host": "local",
            "port": None,
            "database": raw.split("///")[-1] if "///" in raw else ":memory:",
            "ssl_required": False,
        }
        return raw, {}, meta

    scheme, sep, rest = raw.partition("://")
    if not sep:
        raise ValueError("DATABASE_URL must be a valid connection URI.")

    low_scheme = scheme.lower()
    if low_scheme in {"postgres", "postgresql", "postgresql+psycopg", "postgresql+psycopg2"}:
        drivername = "postgresql+psycopg"
    else:
        raise ValueError(f"Unsupported DATABASE_URL scheme '{scheme}'; expected postgresql://.")

    auth, at, hostpart = rest.rpartition("@")
    if not at:
        raise ValueError("DATABASE_URL missing user/host separator '@'.")

    user_raw, has_colon, pw_raw = auth.partition(":")
    username = unquote(user_raw)
    password = unquote(pw_raw) if has_colon else None

    hostport, _, path_query = hostpart.partition("/")
    db_path, _, query_str = path_query.partition("?")
    database = unquote(db_path) or "postgres"

    if hostport.startswith("["):
        end_br = hostport.find("]")
        host = hostport[1:end_br] if end_br > 0 else hostport
        port_part = hostport[end_br + 1 :].lstrip(":") if end_br > 0 else ""
    else:
        host, _, port_part = hostport.partition(":")

    port = int(port_part) if port_part.isdigit() else 5432
    query_dict: Dict[str, str] = dict(parse_qsl(query_str, keep_blank_values=False)) if query_str else {}

    is_local = (host or "").lower() in {"localhost", "127.0.0.1", "::1"}
    sslmode = query_dict.pop("sslmode", None) or ("prefer" if is_local else "require")
    ssl_required = sslmode in {"require", "verify-ca", "verify-full"}

    timeout_sec = max(3, int(os.getenv("AUTOHIRE_DB_CONNECT_TIMEOUT", "10")))
    connect_args: Dict[str, Any] = {
        "sslmode": sslmode,
        "connect_timeout": timeout_sec,
        "application_name": "autohire_api",
    }
    if query_dict:
        # Preserve benign extra libpq query flags if supplied externally (without mutating credentials)
        for k, v in query_dict.items():
            connect_args[k] = v

    sa_url = URL.create(
        drivername=drivername,
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
    )
    meta = {
        "dialect": "postgresql+psycopg",
        "host": host,
        "port": port,
        "database": database,
        "ssl_required": ssl_required,
        "sslmode": sslmode,
        "session_pooler": ("pooler.supabase.com" in host.lower() and port == 5432),
    }
    return sa_url, connect_args, meta


def _pool_settings() -> Dict[str, Any]:
    return {
        "pool_size": max(1, min(10, int(os.getenv("AUTOHIRE_DB_POOL_SIZE", "3")))),
        "max_overflow": max(0, min(10, int(os.getenv("AUTOHIRE_DB_MAX_OVERFLOW", "2")))),
        "pool_timeout": max(2.0, float(os.getenv("AUTOHIRE_DB_POOL_TIMEOUT", "10"))),
        "pool_recycle": max(60, int(os.getenv("AUTOHIRE_DB_POOL_RECYCLE", "300"))),
    }


def get_engine(force_url: Optional[str] = None) -> Engine:
    """Return the shared singleton SQLAlchemy Engine configured with lightweight bounded pooling."""
    global _ENGINE, _SESSION_FACTORY, _ENGINE_SIGNATURE

    raw_url = force_url if force_url is not None else _raw_database_url()
    pool_cfg = _pool_settings()
    sig = (raw_url, pool_cfg["pool_size"], pool_cfg["max_overflow"])

    with _ENGINE_LOCK:
        if _ENGINE is not None and _ENGINE_SIGNATURE == sig:
            return _ENGINE
        if _ENGINE is not None:
            try:
                _ENGINE.dispose()
            except Exception:
                pass
            _ENGINE = None
            _SESSION_FACTORY = None

        sa_url, connect_args, meta = parse_database_url(raw_url)
        if meta["dialect"] == "sqlite":
            engine = create_engine(
                sa_url,
                connect_args={"check_same_thread": False},
                pool_pre_ping=True,
                future=True,
            )
        else:
            engine = create_engine(
                sa_url,
                connect_args=connect_args,
                poolclass=QueuePool,
                pool_size=pool_cfg["pool_size"],
                max_overflow=pool_cfg["max_overflow"],
                pool_timeout=pool_cfg["pool_timeout"],
                pool_recycle=pool_cfg["pool_recycle"],
                pool_pre_ping=True,
                pool_use_lifo=True,
                future=True,
            )
        _ENGINE = engine
        _SESSION_FACTORY = sessionmaker(
            bind=engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        _ENGINE_SIGNATURE = sig
        logger.info(
            "Initialized SQLAlchemy engine (dialect=%s host=%s port=%s ssl=%s pool=%s+%s).",
            meta["dialect"],
            meta["host"],
            meta["port"],
            meta["ssl_required"],
            pool_cfg["pool_size"],
            pool_cfg["max_overflow"],
        )
        return _ENGINE


def get_session_factory() -> sessionmaker[Session]:
    get_engine()
    assert _SESSION_FACTORY is not None
    return _SESSION_FACTORY


def SessionLocal() -> Session:
    """Create a new bound SQLAlchemy Session (caller must close or use session_scope/get_db)."""
    factory = get_session_factory()
    return factory()


def reset_db_engine() -> None:
    """Dispose cached SQLAlchemy engine cleanly (for tests or clean shutdown)."""
    global _ENGINE, _SESSION_FACTORY, _ENGINE_SIGNATURE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            try:
                _ENGINE.dispose()
            except Exception:
                pass
        _ENGINE = None
        _SESSION_FACTORY = None
        _ENGINE_SIGNATURE = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a bounded SQLAlchemy Session with guaranteed rollback & close."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        raise
    finally:
        db.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Transactional context manager for repository/service helpers."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        raise
    finally:
        db.close()


def ensure_schema_exists(engine: Optional[Engine] = None) -> None:
    """Idempotently create missing tables defined in models.Base (never drops or alters existing columns)."""
    from models import Base

    target_engine = engine or get_engine()
    Base.metadata.create_all(bind=target_engine, checkfirst=True)


def check_database_health() -> Dict[str, Any]:
    """Validate PostgreSQL connectivity via SELECT 1 without exposing credentials or DSNs."""
    mode = get_db_backend_mode()
    raw = _raw_database_url()
    if not raw or mode == "json":
        return {
            "mode": mode,
            "configured": bool(raw),
            "connected": False,
            "dialect": None,
            "host": None,
            "port": None,
            "ssl_required": None,
            "latency_ms": None,
            "pool": None,
            "error": "Database mode set to json" if mode == "json" else "DATABASE_URL not configured",
        }

    meta: Dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        _, _, meta = parse_database_url(raw)
        engine = get_engine()
        with engine.connect() as conn:
            val = conn.execute(text("SELECT 1")).scalar_one()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pool = engine.pool
        pool_info = {
            "size": getattr(pool, "size", lambda: None)(),
            "checked_in": getattr(pool, "checkedin", lambda: None)(),
            "checked_out": getattr(pool, "checkedout", lambda: None)(),
            "overflow": getattr(pool, "overflow", lambda: None)(),
        }
        return {
            "mode": mode,
            "configured": True,
            "connected": bool(val == 1),
            "dialect": meta.get("dialect"),
            "host": meta.get("host"),
            "port": meta.get("port"),
            "database": meta.get("database"),
            "ssl_required": meta.get("ssl_required"),
            "session_pooler": meta.get("session_pooler"),
            "latency_ms": latency_ms,
            "pool": pool_info,
            "error": None,
        }
    except Exception as exc:
        return {
            "mode": mode,
            "configured": True,
            "connected": False,
            "dialect": meta.get("dialect"),
            "host": meta.get("host"),
            "port": meta.get("port"),
            "database": meta.get("database"),
            "ssl_required": meta.get("ssl_required"),
            "session_pooler": meta.get("session_pooler"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "pool": None,
            "error": sanitize_db_error(exc),
        }
