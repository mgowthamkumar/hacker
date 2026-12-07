"""Centralized Upstash Redis client, TLS connection pool, caching, OTP, session, and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Deque, Dict, Optional, Sequence, Tuple
from urllib.parse import urlsplit

logger = logging.getLogger("autohire.redis")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

DEFAULT_CONNECT_TIMEOUT_SECONDS = 2.0
DEFAULT_SOCKET_TIMEOUT_SECONDS = 2.0
DEFAULT_MAX_CONNECTIONS = 10
DEFAULT_HEALTH_CHECK_INTERVAL = 30
MAX_CACHE_VALUE_BYTES = 262_144  # 256 KiB ceiling keeps Render memory & Upstash payloads bounded
_MAX_MEM_RL_BUCKETS = 2000
_MAX_MEM_OTP_RECORDS = 1000

FORBIDDEN_CACHE_KEYS = frozenset(
    {
        "password",
        "passwordhash",
        "password_hash",
        "passwordsalt",
        "password_salt",
        "token",
        "secret",
        "otp",
        "otp_hash",
        "raw_resume_text",
        "extracted_text",
        "resume_text",
        "file_bytes",
    }
)


class RedisUnavailableError(RuntimeError):
    """Raised on security-sensitive operations (OTP/session) when configured Redis cannot be reached."""


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float, minimum: float = 0.2, maximum: float = 30.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, min(maximum, float(raw.strip())))
    except ValueError:
        return default


def _env_int(name: str, default: int, minimum: int = 1, maximum: int = 86_400 * 30) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, min(maximum, int(raw.strip())))
    except ValueError:
        return default


def sanitize_redis_error(exc: Exception | str) -> str:
    """Redact credentials, tokens, and DSN passwords before logging or returning telemetry."""
    msg = str(exc) if not isinstance(exc, str) else exc
    if not msg:
        msg = type(exc).__name__ if not isinstance(exc, str) else "Redis error"
    msg = re.sub(r"(rediss?://)([^/@\s]+@)", r"\1***@", msg, flags=re.IGNORECASE)
    msg = re.sub(r"password=([^\s'\";]+)", "password=***", msg, flags=re.IGNORECASE)
    msg = re.sub(r"Bearer\s+[A-Za-z0-9._\-]+", "Bearer ***", msg, flags=re.IGNORECASE)
    return msg[:240]


def _raw_redis_url() -> str:
    return (os.getenv("REDIS_URL") or "").strip()


def is_redis_configured() -> bool:
    return bool(_raw_redis_url())


def is_redis_enabled() -> bool:
    raw = (os.getenv("AUTOHIRE_REDIS_ENABLED") or "auto").strip().lower()
    if raw in {"0", "false", "no", "off", "disabled"}:
        return False
    if raw in {"1", "true", "yes", "on", "required"}:
        return is_redis_configured()
    return is_redis_configured()


def is_cache_enabled() -> bool:
    return _env_bool("AUTOHIRE_CACHE_ENABLED", True) and is_redis_enabled()


def is_rate_limit_enabled() -> bool:
    return _env_bool("AUTOHIRE_RATE_LIMIT_ENABLED", True)


def parse_redis_url_metadata(raw_url: Optional[str] = None) -> Dict[str, Any]:
    """Validate Redis URL and return redacted connection metadata without ever leaking credentials."""
    url = (raw_url if raw_url is not None else _raw_redis_url()).strip()
    if not url:
        return {"configured": False, "scheme": None, "tls": False, "host": None, "port": None}

    parsed = urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"redis", "rediss"}:
        raise ValueError(f"Unsupported REDIS_URL scheme '{scheme}'; expected 'rediss://' or 'redis://'.")

    host = parsed.hostname or ""
    if not host:
        raise ValueError("REDIS_URL missing valid hostname.")

    port = parsed.port or 6379
    if "upstash.io" in host.lower() and scheme != "rediss":
        raise ValueError("Upstash Redis host requires TLS scheme 'rediss://'.")

    return {
        "configured": True,
        "scheme": scheme,
        "tls": scheme == "rediss",
        "host": host,
        "port": port,
    }


def _client_signature() -> Tuple[str, float, float, int]:
    return (
        _raw_redis_url(),
        _env_float("AUTOHIRE_REDIS_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT_SECONDS),
        _env_float("AUTOHIRE_REDIS_SOCKET_TIMEOUT", DEFAULT_SOCKET_TIMEOUT_SECONDS),
        _env_int("AUTOHIRE_REDIS_MAX_CONNECTIONS", DEFAULT_MAX_CONNECTIONS, minimum=1, maximum=100),
    )


_CLIENT_LOCK = threading.RLock()
_POOL: Optional[Any] = None
_CLIENT: Optional[Any] = None
_ACTIVE_SIG: Optional[Tuple[str, float, float, int]] = None

_NS_LOCK = threading.RLock()
_NS_BYPASS_UNTIL: Dict[str, float] = {}

_MEM_OTP_LOCK = threading.RLock()
_MEM_OTP_CHALLENGES: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_MEM_OTP_POINTERS: Dict[str, str] = {}
_MEM_OTP_COOLDOWNS: Dict[str, float] = {}

_MEM_RL_LOCK = threading.RLock()
_MEM_RL_BUCKETS: OrderedDict[str, Deque[float]] = OrderedDict()


def get_redis_client() -> Optional[Any]:
    """Return shared singleton redis.Redis bound to one reused ConnectionPool (no per-request connects)."""
    global _POOL, _CLIENT, _ACTIVE_SIG
    if not is_redis_enabled():
        return None

    sig = _client_signature()
    with _CLIENT_LOCK:
        if _CLIENT is not None and _ACTIVE_SIG == sig:
            return _CLIENT

        meta = parse_redis_url_metadata(sig[0])
        if _POOL is not None:
            try:
                _POOL.disconnect()
            except Exception:
                pass
            _POOL = None
            _CLIENT = None

        import redis

        pool_kwargs: Dict[str, Any] = {
            "decode_responses": True,
            "max_connections": sig[3],
            "socket_connect_timeout": sig[1],
            "socket_timeout": sig[2],
            "retry_on_timeout": True,
            "health_check_interval": DEFAULT_HEALTH_CHECK_INTERVAL,
        }
        if meta["tls"]:
            pool_kwargs["ssl_cert_reqs"] = "required"
            pool_kwargs["ssl_check_hostname"] = True

        _POOL = redis.ConnectionPool.from_url(sig[0], **pool_kwargs)
        _CLIENT = redis.Redis(connection_pool=_POOL)
        _ACTIVE_SIG = sig
        logger.info(
            "redis_pool_initialized host=%s port=%s tls=%s max_connections=%d",
            meta["host"],
            meta["port"],
            meta["tls"],
            sig[3],
        )
        return _CLIENT


def reset_redis_client() -> None:
    """Close shared Redis pool and clear local fallback state (intended for tests or shutdown)."""
    global _POOL, _CLIENT, _ACTIVE_SIG
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            try:
                _CLIENT.close()
            except Exception:
                pass
        if _POOL is not None:
            try:
                _POOL.disconnect()
            except Exception:
                pass
        _CLIENT = None
        _POOL = None
        _ACTIVE_SIG = None
    with _NS_LOCK:
        _NS_BYPASS_UNTIL.clear()
    with _MEM_OTP_LOCK:
        _MEM_OTP_CHALLENGES.clear()
        _MEM_OTP_POINTERS.clear()
        _MEM_OTP_COOLDOWNS.clear()
    with _MEM_RL_LOCK:
        _MEM_RL_BUCKETS.clear()


def check_redis_health(force_ping: bool = True) -> Dict[str, Any]:
    """Check Upstash Redis connectivity safely without leaking connection strings or tokens."""
    enabled = is_redis_enabled()
    try:
        meta = parse_redis_url_metadata()
    except Exception as exc:
        return {
            "enabled": enabled,
            "configured": is_redis_configured(),
            "connected": False,
            "tls": False,
            "host": None,
            "port": None,
            "latency_ms": None,
            "error": sanitize_redis_error(exc),
        }

    if not enabled or not meta["configured"]:
        return {
            "enabled": enabled,
            "configured": meta["configured"],
            "connected": False,
            "tls": bool(meta["tls"]),
            "host": meta["host"],
            "port": meta["port"],
            "latency_ms": None,
            "error": None if not enabled else "REDIS_URL not configured",
        }

    client = get_redis_client()
    if client is None:
        return {
            "enabled": enabled,
            "configured": meta["configured"],
            "connected": False,
            "tls": bool(meta["tls"]),
            "host": meta["host"],
            "port": meta["port"],
            "latency_ms": None,
            "error": "Redis client unavailable",
        }

    if not force_ping:
        return {
            "enabled": True,
            "configured": True,
            "connected": True,
            "tls": bool(meta["tls"]),
            "host": meta["host"],
            "port": meta["port"],
            "latency_ms": None,
            "error": None,
        }

    t0 = time.perf_counter()
    try:
        ok = bool(client.ping())
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "enabled": True,
            "configured": True,
            "connected": ok,
            "tls": bool(meta["tls"]),
            "host": meta["host"],
            "port": meta["port"],
            "latency_ms": latency,
            "error": None if ok else "PING returned falsy",
        }
    except Exception as exc:
        err = sanitize_redis_error(exc)
        logger.warning("redis_health_check_failed host=%s error=%s", meta["host"], err)
        return {
            "enabled": True,
            "configured": True,
            "connected": False,
            "tls": bool(meta["tls"]),
            "host": meta["host"],
            "port": meta["port"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": err,
        }


def _strip_sensitive_fields(value: Any) -> Any:
    """Recursively strip credentials, tokens, OTP secrets, and raw resume blobs before caching."""
    if isinstance(value, dict):
        return {
            str(k): _strip_sensitive_fields(v)
            for k, v in value.items()
            if str(k).lower() not in FORBIDDEN_CACHE_KEYS
        }
    if isinstance(value, list):
        return [_strip_sensitive_fields(item) for item in value]
    return value


def make_cache_key(*parts: Any) -> str:
    """Build a compact deterministic SHA-256 digest key from non-secret logical key components."""
    canonical = json.dumps(parts, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:40]


def hash_identity(raw_value: str) -> str:
    """Hash PII such as emails or IPs before placing into Redis keys or structured logs."""
    return hashlib.sha256((raw_value or "").strip().lower().encode("utf-8")).hexdigest()[:24]


def _ns_ver_key(namespace: str) -> str:
    return f"ah:v1:ns:{namespace}"


def _cache_data_key(namespace: str, key_hash: str) -> str:
    return f"ah:v1:c:{namespace}:{key_hash}"


def cache_get_json(namespace: str, key_hash: str) -> Optional[Any]:
    """
    Fetch JSON value from Redis in 1 MGET round-trip, respecting namespace generation invalidation.
    Fails open gracefully (returns None) on Redis errors or local post-mutation bypass windows.
    """
    if not is_cache_enabled():
        return None
    with _NS_LOCK:
        bypass_until = _NS_BYPASS_UNTIL.get(namespace, 0.0)
        if bypass_until > time.monotonic():
            return None

    client = get_redis_client()
    if client is None:
        return None

    try:
        raw_ver, raw_blob = client.mget([_ns_ver_key(namespace), _cache_data_key(namespace, key_hash)])
        if not raw_blob:
            return None
        current_ver = int(raw_ver or 0)
        envelope = json.loads(raw_blob)
        if not isinstance(envelope, dict):
            return None
        if int(envelope.get("v", -1)) != current_ver:
            return None
        return envelope.get("data")
    except Exception as exc:
        logger.warning("redis_cache_get_bypass ns=%s key=%s error=%s", namespace, key_hash[:12], sanitize_redis_error(exc))
        return None


def cache_set_json(namespace: str, key_hash: str, payload: Any, ttl_seconds: int) -> bool:
    """
    Store sanitized JSON payload in Redis with explicit TTL and namespace version guard.
    Never caches oversized blobs (> MAX_CACHE_VALUE_BYTES) or sensitive secret fields.
    """
    if not is_cache_enabled():
        return False

    ttl = max(1, int(ttl_seconds))
    client = get_redis_client()
    if client is None:
        return False

    try:
        sanitized = _strip_sensitive_fields(payload)
        raw_ver = client.get(_ns_ver_key(namespace))
        current_ver = int(raw_ver or 0)
        serialized = json.dumps(
            {"v": current_ver, "data": sanitized},
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        encoded_len = len(serialized.encode("utf-8"))
        if encoded_len > MAX_CACHE_VALUE_BYTES:
            logger.info("redis_cache_skip_oversized ns=%s key=%s bytes=%d", namespace, key_hash[:12], encoded_len)
            return False

        client.set(_cache_data_key(namespace, key_hash), serialized, ex=ttl)
        return True
    except Exception as exc:
        logger.warning("redis_cache_set_bypass ns=%s key=%s error=%s", namespace, key_hash[:12], sanitize_redis_error(exc))
        return False


def invalidate_cache_namespace(namespace: str, max_stale_window_seconds: int = 300) -> bool:
    """
    Invalidate an entire logical cache namespace atomically in O(1) without blocking SCAN/KEYS.
    If Redis fails during invalidation, activates a local read-bypass guard for stale protection.
    """
    if not is_redis_enabled():
        return False

    client = get_redis_client()
    if client is None:
        with _NS_LOCK:
            _NS_BYPASS_UNTIL[namespace] = time.monotonic() + max(10, int(max_stale_window_seconds))
        return False

    try:
        ver_key = _ns_ver_key(namespace)
        pipe = client.pipeline(transaction=True)
        pipe.incr(ver_key)
        pipe.expire(ver_key, 86_400 * 7)
        pipe.execute()
        with _NS_LOCK:
            _NS_BYPASS_UNTIL.pop(namespace, None)
        return True
    except Exception as exc:
        logger.warning("redis_cache_invalidate_failed ns=%s error=%s", namespace, sanitize_redis_error(exc))
        with _NS_LOCK:
            _NS_BYPASS_UNTIL[namespace] = time.monotonic() + max(10, int(max_stale_window_seconds))
        return False


def cache_ttl_for(kind: str) -> int:
    """Return configured TTL (seconds) for a named AutoHire cache category."""
    defaults = {
        "jobs": ("AUTOHIRE_CACHE_TTL_JOBS", 180),
        "rag": ("AUTOHIRE_CACHE_TTL_RAG", 300),
        "courses": ("AUTOHIRE_CACHE_TTL_COURSES", 600),
        "analyzer": ("AUTOHIRE_CACHE_TTL_ANALYZER", 900),
        "dashboard": ("AUTOHIRE_CACHE_TTL_DASHBOARD", 60),
    }
    env_name, fallback = defaults.get(kind, ("AUTOHIRE_CACHE_TTL_DEFAULT", 120))
    return _env_int(env_name, fallback, minimum=5, maximum=86_400)


# ---------------------------------------------------------------------------
# OTP Temporary Storage (salted SHA-256 hash + strict TTL + max attempts)
# ---------------------------------------------------------------------------


def _hash_otp_code(otp_code: str, salt: str) -> str:
    return hashlib.sha256(f"{(otp_code or '').strip()}:{salt}".encode("utf-8")).hexdigest()


def _prune_mem_otp_locked(now: float) -> None:
    expired = [k for k, v in _MEM_OTP_CHALLENGES.items() if float(v.get("expires_at", 0.0)) <= now]
    for k in expired:
        rec = _MEM_OTP_CHALLENGES.pop(k, None)
        if rec and rec.get("ptr_key") in _MEM_OTP_POINTERS:
            _MEM_OTP_POINTERS.pop(rec["ptr_key"], None)
    while len(_MEM_OTP_CHALLENGES) >= _MAX_MEM_OTP_RECORDS:
        _, rec = _MEM_OTP_CHALLENGES.popitem(last=False)
        if rec and rec.get("ptr_key") in _MEM_OTP_POINTERS:
            _MEM_OTP_POINTERS.pop(rec["ptr_key"], None)


def create_otp_challenge(
    email: str,
    purpose: str = "login",
    ttl_seconds: Optional[int] = None,
    cooldown_seconds: Optional[int] = None,
    max_attempts: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Create a single-use hashed 6-digit OTP challenge with TTL and resend cooldown.
    Fails closed (raises RedisUnavailableError) when Redis is configured/enabled but unreachable.
    """
    clean_email = (email or "").strip().lower()
    if not clean_email or "@" not in clean_email:
        raise ValueError("Valid email address is required for OTP generation.")

    ttl = ttl_seconds or _env_int("AUTOHIRE_OTP_TTL_SECONDS", 300, minimum=30, maximum=1800)
    cooldown = cooldown_seconds if cooldown_seconds is not None else _env_int("AUTOHIRE_OTP_COOLDOWN_SECONDS", 30, minimum=1, maximum=300)
    attempts_cap = max_attempts or _env_int("AUTOHIRE_OTP_MAX_ATTEMPTS", 5, minimum=1, maximum=20)
    email_digest = hash_identity(clean_email)
    cd_key = f"ah:v1:otp:cd:{purpose}:{email_digest}"
    ptr_key = f"ah:v1:otp:ptr:{purpose}:{email_digest}"

    if is_redis_enabled():
        client = get_redis_client()
        if client is None:
            raise RedisUnavailableError("Redis OTP store is configured but client is unavailable.")
        try:
            rem_cd = int(client.ttl(cd_key) or 0)
            if rem_cd > 0:
                return {
                    "created": False,
                    "rate_limited": True,
                    "retry_after_seconds": rem_cd,
                    "storage": "redis",
                }

            otp_code = f"{secrets.randbelow(900_000) + 100_000}"
            salt = secrets.token_hex(16)
            otp_hash = _hash_otp_code(otp_code, salt)
            challenge_token = secrets.token_urlsafe(24)
            ch_key = f"ah:v1:otp:ch:{challenge_token}"

            old_token = client.get(ptr_key)
            record = {
                "otp_hash": otp_hash,
                "salt": salt,
                "email_hash": email_digest,
                "purpose": purpose,
                "attempts": 0,
                "max_attempts": attempts_cap,
                "created_at": int(time.time()),
            }
            pipe = client.pipeline(transaction=True)
            if old_token:
                pipe.delete(f"ah:v1:otp:ch:{old_token}")
            pipe.set(ch_key, json.dumps(record, separators=(",", ":")), ex=ttl)
            pipe.set(ptr_key, challenge_token, ex=ttl)
            pipe.set(cd_key, "1", ex=cooldown)
            pipe.execute()

            logger.info("otp_challenge_created storage=redis purpose=%s email_hash=%s ttl=%d", purpose, email_digest[:12], ttl)
            return {
                "created": True,
                "rate_limited": False,
                "challenge_token": challenge_token,
                "otp": otp_code,
                "expires_in": ttl,
                "cooldown_seconds": cooldown,
                "storage": "redis",
            }
        except RedisUnavailableError:
            raise
        except Exception as exc:
            err = sanitize_redis_error(exc)
            logger.error("otp_create_redis_error purpose=%s email_hash=%s error=%s", purpose, email_digest[:12], err)
            raise RedisUnavailableError(f"Verification storage temporarily unavailable ({err}).") from exc

    # Explicit non-Redis dev/rollback path when REDIS_URL is unset or AUTOHIRE_REDIS_ENABLED=false
    now = time.monotonic()
    with _MEM_OTP_LOCK:
        _prune_mem_otp_locked(now)
        cd_until = _MEM_OTP_COOLDOWNS.get(cd_key, 0.0)
        if cd_until > now:
            return {
                "created": False,
                "rate_limited": True,
                "retry_after_seconds": max(1, int(cd_until - now + 0.99)),
                "storage": "memory",
            }
        otp_code = f"{secrets.randbelow(900_000) + 100_000}"
        salt = secrets.token_hex(16)
        otp_hash = _hash_otp_code(otp_code, salt)
        challenge_token = secrets.token_urlsafe(24)
        old_tok = _MEM_OTP_POINTERS.get(ptr_key)
        if old_tok:
            _MEM_OTP_CHALLENGES.pop(old_tok, None)
        _MEM_OTP_CHALLENGES[challenge_token] = {
            "otp_hash": otp_hash,
            "salt": salt,
            "email_hash": email_digest,
            "purpose": purpose,
            "attempts": 0,
            "max_attempts": attempts_cap,
            "expires_at": now + ttl,
            "ptr_key": ptr_key,
        }
        _MEM_OTP_POINTERS[ptr_key] = challenge_token
        _MEM_OTP_COOLDOWNS[cd_key] = now + cooldown
        logger.info("otp_challenge_created storage=memory purpose=%s email_hash=%s ttl=%d", purpose, email_digest[:12], ttl)
        return {
            "created": True,
            "rate_limited": False,
            "challenge_token": challenge_token,
            "otp": otp_code,
            "expires_in": ttl,
            "cooldown_seconds": cooldown,
            "storage": "memory",
        }


def verify_otp_challenge(
    otp_code: str,
    challenge_token: str = "",
    email: str = "",
    purpose: str = "login",
) -> Dict[str, Any]:
    """
    Verify an OTP code strictly once with max-attempt enforcement.
    Never silently bypasses verification if Redis fails while configured.
    """
    code = (otp_code or "").strip()
    tok = (challenge_token or "").strip()
    clean_email = (email or "").strip().lower()
    email_digest = hash_identity(clean_email) if clean_email else ""
    ptr_key = f"ah:v1:otp:ptr:{purpose}:{email_digest}" if email_digest else ""

    if not code:
        return {"valid": False, "status_code": 400, "error": "Verification code is required."}

    if is_redis_enabled():
        client = get_redis_client()
        if client is None:
            raise RedisUnavailableError("Redis OTP verification store unavailable.")
        try:
            if not tok and ptr_key:
                tok = str(client.get(ptr_key) or "").strip()
            if not tok:
                return {"valid": False, "status_code": 400, "error": "Verification code has expired or was not found."}

            ch_key = f"ah:v1:otp:ch:{tok}"
            raw_record = client.get(ch_key)
            if not raw_record:
                return {"valid": False, "status_code": 400, "error": "Verification code has expired. Please request a new code."}

            record = json.loads(raw_record)
            if email_digest and record.get("email_hash") != email_digest:
                return {"valid": False, "status_code": 400, "error": "Verification token does not match email address."}
            if record.get("purpose") != purpose:
                return {"valid": False, "status_code": 400, "error": "Verification purpose mismatch."}

            attempts = int(record.get("attempts", 0))
            max_att = int(record.get("max_attempts", 5))
            if attempts >= max_att:
                client.delete(ch_key)
                if ptr_key:
                    client.delete(ptr_key)
                return {"valid": False, "status_code": 429, "error": "Maximum verification attempts exceeded. Request a new code."}

            expected_hash = str(record.get("otp_hash") or "")
            candidate_hash = _hash_otp_code(code, str(record.get("salt") or ""))
            if not expected_hash or not hmac.compare_digest(candidate_hash, expected_hash):
                attempts += 1
                if attempts >= max_att:
                    client.delete(ch_key)
                    if ptr_key:
                        client.delete(ptr_key)
                    return {"valid": False, "status_code": 429, "error": "Maximum verification attempts exceeded. Request a new code."}
                record["attempts"] = attempts
                rem_ttl = max(1, int(client.ttl(ch_key) or 300))
                client.set(ch_key, json.dumps(record, separators=(",", ":")), ex=rem_ttl)
                return {
                    "valid": False,
                    "status_code": 400,
                    "attempts_remaining": max_att - attempts,
                    "error": "Invalid verification code. Please check and try again.",
                }

            # Verified -> single-use immediate delete
            rec_ptr = f"ah:v1:otp:ptr:{purpose}:{record.get('email_hash')}"
            client.delete(ch_key, rec_ptr)
            logger.info("otp_verified storage=redis purpose=%s email_hash=%s", purpose, str(record.get("email_hash", ""))[:12])
            return {"valid": True, "status_code": 200, "email_hash": record.get("email_hash"), "purpose": purpose}
        except RedisUnavailableError:
            raise
        except Exception as exc:
            err = sanitize_redis_error(exc)
            logger.error("otp_verify_redis_error purpose=%s error=%s", purpose, err)
            raise RedisUnavailableError(f"Verification service temporarily unavailable ({err}).") from exc

    # Non-Redis local memory path
    now = time.monotonic()
    with _MEM_OTP_LOCK:
        _prune_mem_otp_locked(now)
        if not tok and ptr_key:
            tok = _MEM_OTP_POINTERS.get(ptr_key, "")
        record = _MEM_OTP_CHALLENGES.get(tok) if tok else None
        if not record or float(record.get("expires_at", 0.0)) <= now:
            if tok:
                _MEM_OTP_CHALLENGES.pop(tok, None)
            return {"valid": False, "status_code": 400, "error": "Verification code has expired. Please request a new code."}
        if email_digest and record.get("email_hash") != email_digest:
            return {"valid": False, "status_code": 400, "error": "Verification token does not match email address."}
        if record.get("purpose") != purpose:
            return {"valid": False, "status_code": 400, "error": "Verification purpose mismatch."}

        attempts = int(record.get("attempts", 0))
        max_att = int(record.get("max_attempts", 5))
        if attempts >= max_att:
            _MEM_OTP_CHALLENGES.pop(tok, None)
            _MEM_OTP_POINTERS.pop(record.get("ptr_key", ""), None)
            return {"valid": False, "status_code": 429, "error": "Maximum verification attempts exceeded. Request a new code."}

        candidate_hash = _hash_otp_code(code, str(record.get("salt") or ""))
        if not hmac.compare_digest(candidate_hash, str(record.get("otp_hash") or "")):
            attempts += 1
            if attempts >= max_att:
                _MEM_OTP_CHALLENGES.pop(tok, None)
                _MEM_OTP_POINTERS.pop(record.get("ptr_key", ""), None)
                return {"valid": False, "status_code": 429, "error": "Maximum verification attempts exceeded. Request a new code."}
            record["attempts"] = attempts
            return {
                "valid": False,
                "status_code": 400,
                "attempts_remaining": max_att - attempts,
                "error": "Invalid verification code. Please check and try again.",
            }

        _MEM_OTP_CHALLENGES.pop(tok, None)
        _MEM_OTP_POINTERS.pop(record.get("ptr_key", ""), None)
        return {"valid": True, "status_code": 200, "email_hash": record.get("email_hash"), "purpose": purpose}


# ---------------------------------------------------------------------------
# Temporary Opaque Sessions (no passwords/salts/hashes stored in Redis)
# ---------------------------------------------------------------------------


def _session_key(raw_token: str) -> str:
    digest = hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()
    return f"ah:v1:sess:{digest}"


def create_session_token(
    user_id: Any,
    email: str,
    name: str = "",
    ttl_seconds: Optional[int] = None,
) -> Optional[str]:
    """Issue an opaque session token backed by Redis with TTL (returns None if Redis unavailable)."""
    if not is_redis_enabled():
        return None
    client = get_redis_client()
    if client is None:
        return None

    ttl = ttl_seconds or _env_int("AUTOHIRE_SESSION_TTL_SECONDS", 86_400, minimum=300, maximum=86_400 * 30)
    raw_token = secrets.token_urlsafe(32)
    payload = {
        "user_id": str(user_id or ""),
        "email": (email or "").strip().lower(),
        "name": (name or "")[:120],
        "issued_at": int(time.time()),
    }
    try:
        client.set(_session_key(raw_token), json.dumps(payload, separators=(",", ":")), ex=ttl)
        return raw_token
    except Exception as exc:
        logger.warning("redis_session_issue_failed error=%s", sanitize_redis_error(exc))
        return None


def get_session_data(raw_token: str) -> Optional[Dict[str, Any]]:
    """Resolve active opaque session metadata; fails closed (raises RedisUnavailableError) on outage."""
    tok = (raw_token or "").strip()
    if not tok:
        return None
    if not is_redis_enabled():
        return None
    client = get_redis_client()
    if client is None:
        raise RedisUnavailableError("Session store is currently unavailable.")
    try:
        raw = client.get(_session_key(tok))
        if not raw:
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        err = sanitize_redis_error(exc)
        logger.warning("redis_session_lookup_failed error=%s", err)
        raise RedisUnavailableError(f"Session lookup failed ({err}).") from exc


def revoke_session_token(raw_token: str) -> bool:
    """Delete session token immediately on logout."""
    tok = (raw_token or "").strip()
    if not tok or not is_redis_enabled():
        return False
    client = get_redis_client()
    if client is None:
        return False
    try:
        return bool(client.delete(_session_key(tok)))
    except Exception as exc:
        logger.warning("redis_session_revoke_failed error=%s", sanitize_redis_error(exc))
        return False


# ---------------------------------------------------------------------------
# Sliding-Window API Rate Limiter (Redis pipeline + bounded local fallback)
# ---------------------------------------------------------------------------


def _memory_rate_limit(bucket_key: str, limit: int, window_seconds: int) -> Dict[str, Any]:
    now = time.monotonic()
    cutoff = now - window_seconds
    with _MEM_RL_LOCK:
        bucket = _MEM_RL_BUCKETS.get(bucket_key)
        if bucket is None:
            while len(_MEM_RL_BUCKETS) >= _MAX_MEM_RL_BUCKETS:
                _MEM_RL_BUCKETS.popitem(last=False)
            bucket = deque()
            _MEM_RL_BUCKETS[bucket_key] = bucket
        else:
            _MEM_RL_BUCKETS.move_to_end(bucket_key)

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= limit:
            oldest = bucket[0]
            retry_after = max(1, int((oldest + window_seconds) - now + 0.99))
            return {
                "allowed": False,
                "limit": limit,
                "remaining": 0,
                "retry_after": retry_after,
                "mode": "memory-fallback",
            }

        bucket.append(now)
        return {
            "allowed": True,
            "limit": limit,
            "remaining": max(0, limit - len(bucket)),
            "retry_after": 0,
            "mode": "memory-fallback",
        }


def check_rate_limit(scope: str, client_id: str, limit: int, window_seconds: int) -> Dict[str, Any]:
    """
    Sliding-window rate limiter backed by Redis ZSET pipeline.
    If Redis fails, explicitly falls back to a bounded per-process sliding window so limits
    are never silently bypassed.
    """
    eff_limit = max(1, int(limit))
    eff_window = max(1, int(window_seconds))
    if not is_rate_limit_enabled():
        return {"allowed": True, "limit": eff_limit, "remaining": eff_limit, "retry_after": 0, "mode": "disabled"}

    id_hash = hash_identity(client_id or "anonymous")
    rl_key = f"ah:v1:rl:{scope}:{id_hash}"

    if is_redis_enabled():
        client = get_redis_client()
        if client is not None:
            now_ms = int(time.time() * 1000)
            window_ms = eff_window * 1000
            cutoff_ms = now_ms - window_ms
            member = f"{now_ms}:{secrets.token_hex(6)}"
            try:
                pipe = client.pipeline(transaction=True)
                pipe.zremrangebyscore(rl_key, 0, cutoff_ms)
                pipe.zcard(rl_key)
                _, existing_count = pipe.execute()
                current_count = int(existing_count or 0)
                if current_count >= eff_limit:
                    oldest_entries = client.zrange(rl_key, 0, 0, withscores=True)
                    retry_after = eff_window
                    if oldest_entries:
                        oldest_ms = float(oldest_entries[0][1])
                        retry_after = max(1, int(((oldest_ms + window_ms) - now_ms) / 1000.0 + 0.99))
                    return {
                        "allowed": False,
                        "limit": eff_limit,
                        "remaining": 0,
                        "retry_after": retry_after,
                        "mode": "redis",
                    }

                pipe2 = client.pipeline(transaction=True)
                pipe2.zadd(rl_key, {member: now_ms})
                pipe2.pexpire(rl_key, window_ms + 1000)
                pipe2.execute()
                return {
                    "allowed": True,
                    "limit": eff_limit,
                    "remaining": max(0, eff_limit - (current_count + 1)),
                    "retry_after": 0,
                    "mode": "redis",
                }
            except Exception as exc:
                logger.warning(
                    "redis_rate_limit_fallback scope=%s client_hash=%s error=%s",
                    scope,
                    id_hash[:12],
                    sanitize_redis_error(exc),
                )

    return _memory_rate_limit(rl_key, eff_limit, eff_window)


def rate_limit_config_for_path(path: str, method: str) -> Optional[Tuple[str, int, int]]:
    """Map an HTTP route/method to (scope, max_requests, window_seconds)."""
    clean_path = (path or "").rstrip("/") or "/"
    upper_method = (method or "GET").upper()

    if clean_path in {
        "/api/auth/send-otp",
        "/api/auth/resend-otp",
        "/api/auth/verify-otp",
    } and upper_method == "POST":
        return ("otp", _env_int("AUTOHIRE_RL_OTP_LIMIT", 12, minimum=1, maximum=1000), 300)

    if clean_path in {
        "/api/auth/login",
        "/api/auth/register",
        "/submit-registration",
        "/api/auth/logout",
    } and upper_method == "POST":
        return ("auth", _env_int("AUTOHIRE_RL_AUTH_PER_MIN", 30, minimum=1, maximum=1000), 60)

    if clean_path in {
        "/analyzer",
        "/api/analyzer",
        "/api/rag/analyze",
        "/api/resume/parse-autofill",
        "/api/rag/resume-autofill",
        "/api/courses/audit-custom",
    } and upper_method == "POST":
        return ("analyzer", _env_int("AUTOHIRE_RL_HEAVY_PER_MIN", 25, minimum=1, maximum=1000), 60)

    if clean_path in {
        "/api/chat",
        "/api/rag/query",
        "/api/rag/search",
        "/api/opportunities/search",
        "/api/courses/semantic-search",
    }:
        return ("search", _env_int("AUTOHIRE_RL_SEARCH_PER_MIN", 90, minimum=1, maximum=5000), 60)

    return None
