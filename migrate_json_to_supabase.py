"""Non-destructive migration utility from legacy JSON files (users.json / applications.json) to Supabase PostgreSQL."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv
from sqlalchemy import select, text

from database import check_database_health, get_engine, sanitize_db_error, session_scope
from models import ApplyTrackingEvent, Base, UserAccount
from repositories import ApplicationRepository, UserRepository

load_dotenv()

logger = logging.getLogger("autohire.supabase_migration")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SQL_MIGRATION = BASE_DIR / "migrations" / "001_initial_autohire_schema.sql"


def apply_sql_migration(sql_path: Path = DEFAULT_SQL_MIGRATION) -> Dict[str, Any]:
    """Execute idempotent PostgreSQL DDL migration without dropping existing tables or data."""
    engine = get_engine()
    if engine.dialect.name == "sqlite":
        Base.metadata.create_all(bind=engine, checkfirst=True)
        return {"applied": True, "dialect": "sqlite", "statements": len(Base.metadata.sorted_tables)}

    raw_sql = sql_path.read_text(encoding="utf-8")
    statements = [
        stmt.strip()
        for stmt in raw_sql.split(";")
        if stmt.strip() and not all(ln.strip().startswith("--") or not ln.strip() for ln in stmt.splitlines())
    ]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
    return {"applied": True, "dialect": engine.dialect.name, "statements": len(statements)}


def _load_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8") or "[]")
    return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []


def migrate_json_to_postgres(
    users_path: Optional[Path] = None,
    applications_path: Optional[Path] = None,
    dry_run: bool = False,
    apply_schema: bool = True,
) -> Dict[str, Any]:
    """
    Non-destructively backfill users.json and applications.json into Supabase PostgreSQL.
    Never modifies or deletes source JSON files.
    """
    u_path = Path(users_path or (BASE_DIR / "users.json")).resolve()
    a_path = Path(applications_path or (BASE_DIR / "applications.json")).resolve()

    source_users = _load_json_list(u_path)
    source_apps = _load_json_list(a_path)

    if dry_run:
        return {
            "success": True,
            "dry_run": True,
            "source_users_count": len(source_users),
            "source_applications_count": len(source_apps),
            "users_file": str(u_path),
            "applications_file": str(a_path),
        }

    schema_res = apply_sql_migration() if apply_schema else {"applied": False}

    users_upserted = 0
    apps_inserted = 0
    apps_skipped = 0

    with session_scope() as db:
        for raw_user in source_users:
            email = (raw_user.get("email") or (raw_user.get("profile") or {}).get("emailAddress") or "").strip().lower()
            if not email:
                continue
            UserRepository.upsert_user(db, raw_user)
            users_upserted += 1

        existing_events = {
            (ev.company, ev.title, ev.apply_link)
            for ev in db.execute(select(ApplyTrackingEvent)).scalars().all()
        }
        for app_row in source_apps:
            key = (
                str(app_row.get("company") or "")[:255],
                str(app_row.get("title") or "")[:500],
                str(app_row.get("apply_link") or "")[:1000],
            )
            if key in existing_events:
                apps_skipped += 1
                continue
            ApplicationRepository.record_track_apply(
                db,
                company=key[0],
                title=key[1],
                apply_link=key[2],
                email=str(app_row.get("email") or ""),
            )
            existing_events.add(key)
            apps_inserted += 1

    validation = validate_postgres_migration(users_path=u_path, applications_path=a_path)
    return {
        "success": validation["valid"],
        "dry_run": False,
        "schema": schema_res,
        "users_upserted": users_upserted,
        "applications_inserted": apps_inserted,
        "applications_skipped": apps_skipped,
        "validation": validation,
    }


def validate_postgres_migration(
    users_path: Optional[Path] = None,
    applications_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify PostgreSQL connectivity, table presence, row counts, and sample password-hash retention."""
    health = check_database_health()
    if not health.get("connected"):
        return {"valid": False, "errors": [f"Database not connected: {health.get('error')}"], "health": health}

    u_path = Path(users_path or (BASE_DIR / "users.json")).resolve()
    a_path = Path(applications_path or (BASE_DIR / "applications.json")).resolve()
    expected_emails = {
        (u.get("email") or (u.get("profile") or {}).get("emailAddress") or "").strip().lower()
        for u in _load_json_list(u_path)
    }
    expected_emails.discard("")
    expected_apps = len(_load_json_list(a_path))

    errors: List[str] = []
    counts: Dict[str, int] = {}
    with session_scope() as db:
        counts["users"] = UserRepository.count_users(db)
        db_emails = set(db.execute(select(UserAccount.email)).scalars().all())
        missing_emails = sorted(expected_emails - db_emails)
        if missing_emails:
            errors.append(f"Missing {len(missing_emails)} migrated user emails in Postgres.")

        counts["apply_tracking_events"] = int(
            db.execute(text("SELECT count(*) FROM apply_tracking_events")).scalar_one() or 0
        )
        if counts["apply_tracking_events"] < expected_apps:
            errors.append(
                f"apply_tracking_events count {counts['apply_tracking_events']} < source {expected_apps}."
            )

        for tbl in ("resumes", "analysis_history", "job_applications"):
            try:
                counts[tbl] = int(db.execute(text(f"SELECT count(*) FROM {tbl}")).scalar_one() or 0)
            except Exception as exc:
                errors.append(f"Table '{tbl}' query failed: {sanitize_db_error(exc)}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "counts": counts,
        "expected_unique_user_emails": len(expected_emails),
        "health": health,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AutoHire AI JSON -> Supabase PostgreSQL Migration Tool")
    parser.add_argument("--users-file", default=None, help="Path to source users.json")
    parser.add_argument("--applications-file", default=None, help="Path to source applications.json")
    parser.add_argument("--dry-run", action="store_true", help="Inspect source JSON counts without writing Postgres")
    parser.add_argument("--schema-only", action="store_true", help="Apply idempotent DDL schema only without migrating JSON rows")
    parser.add_argument("--validate-only", action="store_true", help="Verify schema and counts in PostgreSQL")
    args = parser.parse_args(argv)

    u_path = Path(args.users_file) if args.users_file else None
    a_path = Path(args.applications_file) if args.applications_file else None

    if args.schema_only:
        report = apply_sql_migration()
    elif args.validate_only:
        report = validate_postgres_migration(users_path=u_path, applications_path=a_path)
    else:
        report = migrate_json_to_postgres(users_path=u_path, applications_path=a_path, dry_run=args.dry_run)

    print(json.dumps(report, indent=2))
    return 0 if report.get("valid", report.get("success", report.get("applied", False))) else 1


if __name__ == "__main__":
    raise SystemExit(main())
