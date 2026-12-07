"""Repository layer for AutoHire AI relational entities on Supabase PostgreSQL."""

from __future__ import annotations

import secrets
import time
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from models import (
    AnalysisHistory,
    ApplyTrackingEvent,
    JobApplication,
    ResumeRecord,
    UserAccount,
)

FORBIDDEN_PROFILE_KEYS = {"password", "passwordsalt", "passwordhash", "token", "secret", "otp"}


def _sanitize_json_dict(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): v
        for k, v in raw.items()
        if str(k).lower() not in FORBIDDEN_PROFILE_KEYS
    }


def _pick_non_empty(new_val: Any, prev_val: Any, default: Any = "") -> Any:
    if new_val is not None and str(new_val).strip() != "":
        return new_val
    if prev_val is not None and str(prev_val).strip() != "":
        return prev_val
    return default


class UserRepository:
    """Data-access operations for candidate accounts and profiles."""

    @staticmethod
    def get_by_email(db: Session, email: str) -> Optional[UserAccount]:
        clean = (email or "").strip().lower()
        if not clean:
            return None
        return db.execute(select(UserAccount).where(UserAccount.email == clean)).scalar_one_or_none()

    @staticmethod
    def get_by_external_id(db: Session, external_id: str) -> Optional[UserAccount]:
        clean = (external_id or "").strip()
        if not clean:
            return None
        return db.execute(select(UserAccount).where(UserAccount.external_id == clean)).scalar_one_or_none()

    @staticmethod
    def count_users(db: Session) -> int:
        return int(db.execute(select(func.count()).select_from(UserAccount)).scalar_one() or 0)

    @staticmethod
    def list_public_profiles(db: Session, limit: int = 200) -> List[Dict[str, Any]]:
        bounded = max(1, min(500, int(limit or 200)))
        rows = (
            db.execute(
                select(UserAccount)
                .order_by(UserAccount.updated_at.desc(), UserAccount.id.desc())
                .limit(bounded)
            )
            .scalars()
            .all()
        )
        profiles: List[Dict[str, Any]] = []
        for row in rows:
            p = row.profile_json or {}
            if not row.email:
                continue
            profiles.append(
                {
                    "id": row.external_id,
                    "name": row.name or p.get("fullName") or row.email.split("@")[0] or "Candidate",
                    "email": row.email,
                    "picture": p.get("picture") or row.picture or "",
                    "githubUsername": p.get("githubUsername") or row.github_username or "",
                    "linkedinUsername": p.get("linkedinUsername") or row.linkedin_username or "",
                    "role": p.get("userType") or "Student",
                    "preferredDomain": p.get("preferredDomain") or "Artificial Intelligence",
                    "hasPermanentPassword": bool(row.password_hash or row.legacy_password),
                }
            )
        return profiles

    @staticmethod
    def upsert_user(db: Session, user_data: Dict[str, Any]) -> UserAccount:
        email = (user_data.get("email") or (user_data.get("profile") or {}).get("emailAddress") or "").strip().lower()
        if not email:
            raise ValueError("Cannot persist user without a valid email.")

        existing = UserRepository.get_by_email(db, email)
        if existing is None and user_data.get("id"):
            existing = UserRepository.get_by_external_id(db, str(user_data["id"]))

        existing_profile = dict(existing.profile_json or {}) if existing else {}
        incoming_profile = _sanitize_json_dict(user_data.get("profile") if isinstance(user_data.get("profile"), dict) else {})
        merged_profile = {**existing_profile}
        for k, v in incoming_profile.items():
            if v is not None and (not isinstance(v, str) or v.strip() != ""):
                merged_profile[k] = v
            elif k not in merged_profile:
                merged_profile[k] = v

        resolved_name = str(
            _pick_non_empty(
                user_data.get("name") if user_data.get("name") != "Candidate" else "",
                merged_profile.get("fullName") or (existing.name if existing else ""),
                "Candidate",
            )
        )
        merged_profile.setdefault("fullName", resolved_name)
        merged_profile.setdefault("emailAddress", email)

        incoming_projects = user_data.get("projects")
        if isinstance(incoming_projects, list) and incoming_projects:
            projects_val = incoming_projects
        elif isinstance(merged_profile.get("projects"), list) and merged_profile.get("projects"):
            projects_val = merged_profile["projects"]
        elif existing and isinstance(existing.projects_json, list):
            projects_val = existing.projects_json
        else:
            projects_val = []

        trusted_devices = user_data.get("trustedDevices")
        if not isinstance(trusted_devices, list):
            trusted_devices = list(existing.trusted_devices_json or []) if existing else []

        salt = str(user_data.get("passwordSalt") or (existing.password_salt if existing else "") or "")
        p_hash = str(user_data.get("passwordHash") or (existing.password_hash if existing else "") or "")
        legacy_pw = user_data.get("password")
        if legacy_pw is None and existing is not None:
            legacy_pw = existing.legacy_password

        if existing is None:
            record = UserAccount(
                external_id=str(user_data.get("id") or secrets.token_hex(16)),
                email=email,
                name=resolved_name,
                password_salt=salt,
                password_hash=p_hash,
                legacy_password=str(legacy_pw) if legacy_pw else None,
                picture=str(_pick_non_empty(user_data.get("picture"), merged_profile.get("picture"), "")),
                location=str(_pick_non_empty(user_data.get("location"), merged_profile.get("location"), "")),
                skills_text=str(_pick_non_empty(user_data.get("skills"), merged_profile.get("skills"), "")),
                certification_details=str(
                    _pick_non_empty(user_data.get("certificationDetails"), merged_profile.get("certificationDetails"), "")
                ),
                leetcode_profile=str(
                    _pick_non_empty(user_data.get("leetcodeProfile"), merged_profile.get("leetcodeProfile"), "")
                ),
                github_profile=str(
                    _pick_non_empty(user_data.get("githubProfile"), merged_profile.get("githubProfile"), "")
                ),
                github_username=str(
                    _pick_non_empty(user_data.get("githubUsername"), merged_profile.get("githubUsername"), "")
                ),
                linkedin_profile=str(
                    _pick_non_empty(user_data.get("linkedinProfile"), merged_profile.get("linkedinProfile"), "")
                ),
                linkedin_username=str(
                    _pick_non_empty(user_data.get("linkedinUsername"), merged_profile.get("linkedinUsername"), "")
                ),
                projects_json=projects_val,
                profile_json=merged_profile,
                trusted_devices_json=trusted_devices,
                email_verified=bool(user_data.get("emailVerified", False)),
                is_verified=bool(user_data.get("isVerified", False)),
                verified_at=str(user_data["verifiedAt"]) if user_data.get("verifiedAt") else None,
            )
            db.add(record)
            db.flush()
            db.refresh(record)
            return record

        existing.email = email
        existing.name = resolved_name
        existing.password_salt = salt
        existing.password_hash = p_hash
        if legacy_pw:
            existing.legacy_password = str(legacy_pw)
        existing.picture = str(_pick_non_empty(user_data.get("picture"), existing.picture, ""))
        existing.location = str(_pick_non_empty(user_data.get("location"), existing.location, ""))
        existing.skills_text = str(_pick_non_empty(user_data.get("skills"), existing.skills_text, ""))
        existing.certification_details = str(
            _pick_non_empty(user_data.get("certificationDetails"), existing.certification_details, "")
        )
        existing.leetcode_profile = str(_pick_non_empty(user_data.get("leetcodeProfile"), existing.leetcode_profile, ""))
        existing.github_profile = str(_pick_non_empty(user_data.get("githubProfile"), existing.github_profile, ""))
        existing.github_username = str(_pick_non_empty(user_data.get("githubUsername"), existing.github_username, ""))
        existing.linkedin_profile = str(_pick_non_empty(user_data.get("linkedinProfile"), existing.linkedin_profile, ""))
        existing.linkedin_username = str(_pick_non_empty(user_data.get("linkedinUsername"), existing.linkedin_username, ""))
        existing.projects_json = projects_val
        existing.profile_json = merged_profile
        existing.trusted_devices_json = trusted_devices
        if "emailVerified" in user_data:
            existing.email_verified = bool(user_data["emailVerified"])
        if "isVerified" in user_data:
            existing.is_verified = bool(user_data["isVerified"])
        if user_data.get("verifiedAt"):
            existing.verified_at = str(user_data["verifiedAt"])
        db.flush()
        db.refresh(existing)
        return existing

    @staticmethod
    def set_password(
        db: Session,
        user: UserAccount,
        salt: str,
        password_hash: str,
        legacy_password: Optional[str] = None,
    ) -> UserAccount:
        user.password_salt = salt
        user.password_hash = password_hash
        user.legacy_password = legacy_password
        db.flush()
        db.refresh(user)
        return user


class ResumeRepository:
    """Data-access operations for parsed resume metadata (never storing raw credentials)."""

    @staticmethod
    def save_resume_metadata(
        db: Session,
        *,
        content_hash: str,
        filename: str = "uploaded_resume.pdf",
        email: str = "",
        document_type: str = "resume",
        extraction_method: str = "text",
        detected_domain: str = "",
        parsed_profile: Optional[Dict[str, Any]] = None,
        skills: Optional[Sequence[Any]] = None,
        chunk_count: int = 0,
        vector_collection: str = "",
    ) -> ResumeRecord:
        clean_email = (email or "").strip().lower()
        user = UserRepository.get_by_email(db, clean_email) if clean_email else None
        record = ResumeRecord(
            user_id=user.id if user else None,
            email=clean_email,
            filename=str(filename or "uploaded_resume.pdf")[:255],
            content_sha256=str(content_hash or "")[:128],
            document_type=str(document_type or "resume")[:64],
            extraction_method=str(extraction_method or "text")[:64],
            detected_domain=str(detected_domain or "")[:255],
            parsed_profile_json=_sanitize_json_dict(parsed_profile),
            skills_json=list(skills or [])[:150],
            chunk_count=max(0, int(chunk_count or 0)),
            vector_collection=str(vector_collection or "")[:128],
        )
        db.add(record)
        db.flush()
        db.refresh(record)
        return record

    @staticmethod
    def list_by_email(db: Session, email: str, limit: int = 20) -> List[Dict[str, Any]]:
        clean = (email or "").strip().lower()
        if not clean:
            return []
        bounded = max(1, min(100, int(limit or 20)))
        rows = (
            db.execute(
                select(ResumeRecord)
                .where(ResumeRecord.email == clean)
                .order_by(ResumeRecord.created_at.desc(), ResumeRecord.id.desc())
                .limit(bounded)
            )
            .scalars()
            .all()
        )
        return [
            {
                "id": r.id,
                "user_id": r.user_id,
                "email": r.email,
                "filename": r.filename,
                "content_sha256": r.content_sha256,
                "document_type": r.document_type,
                "extraction_method": r.extraction_method,
                "detected_domain": r.detected_domain,
                "skills": r.skills_json,
                "chunk_count": r.chunk_count,
                "vector_collection": r.vector_collection,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]

    @staticmethod
    def count_resumes(db: Session) -> int:
        return int(db.execute(select(func.count()).select_from(ResumeRecord)).scalar_one() or 0)


class AnalysisRepository:
    """Data-access operations for resume analysis history."""

    @staticmethod
    def save_analysis_result(
        db: Session,
        *,
        result_payload: Dict[str, Any],
        email: str = "",
        resume_id: Optional[int] = None,
    ) -> AnalysisHistory:
        clean_email = (email or "").strip().lower()
        user = UserRepository.get_by_email(db, clean_email) if clean_email else None
        compact_summary = {
            "is_valid_resume": bool(result_payload.get("is_valid_resume")),
            "grade": result_payload.get("grade") or "",
            "predicted_domain": result_payload.get("predicted_domain") or "",
            "action_score": int(result_payload.get("action_score") or 0),
            "metrics_score": int(result_payload.get("metrics_score") or 0),
            "structure_score": int(result_payload.get("structure_score") or 0),
            "length_score": int(result_payload.get("length_score") or 0),
            "ats_score": int(result_payload.get("ats_score") or 0),
            "total_score": int(result_payload.get("total_score") or 0),
            "feedback": list(result_payload.get("feedback") or [])[:12],
        }
        record = AnalysisHistory(
            user_id=user.id if user else None,
            resume_id=resume_id,
            email=clean_email,
            predicted_domain=str(result_payload.get("predicted_domain") or "")[:255],
            total_score=int(result_payload.get("total_score") or 0),
            ats_score=int(result_payload.get("ats_score") or 0),
            hackathon_probability=int(result_payload.get("hackathon_probability") or 0),
            internship_probability=int(result_payload.get("internship_probability") or 0),
            grade=str(result_payload.get("grade") or "")[:32],
            detected_skills_json=list(result_payload.get("detected_skills") or [])[:150],
            suggested_jobs_json=list(result_payload.get("suggested_jobs") or [])[:10],
            result_summary_json=compact_summary,
        )
        db.add(record)
        db.flush()
        db.refresh(record)
        return record

    @staticmethod
    def list_history_by_email(db: Session, email: str, limit: int = 20) -> List[Dict[str, Any]]:
        clean = (email or "").strip().lower()
        if not clean:
            return []
        bounded = max(1, min(100, int(limit or 20)))
        rows = (
            db.execute(
                select(AnalysisHistory)
                .where(AnalysisHistory.email == clean)
                .order_by(AnalysisHistory.created_at.desc(), AnalysisHistory.id.desc())
                .limit(bounded)
            )
            .scalars()
            .all()
        )
        return [
            {
                "id": a.id,
                "user_id": a.user_id,
                "resume_id": a.resume_id,
                "email": a.email,
                "predicted_domain": a.predicted_domain,
                "total_score": a.total_score,
                "ats_score": a.ats_score,
                "hackathon_probability": a.hackathon_probability,
                "internship_probability": a.internship_probability,
                "grade": a.grade,
                "detected_skills": a.detected_skills_json,
                "suggested_jobs": a.suggested_jobs_json,
                "summary": a.result_summary_json,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in rows
        ]

    @staticmethod
    def count_analyses(db: Session) -> int:
        return int(db.execute(select(func.count()).select_from(AnalysisHistory)).scalar_one() or 0)


class ApplicationRepository:
    """Data-access operations for job applications and apply click tracking."""

    @staticmethod
    def create_application(db: Session, record: Dict[str, Any]) -> Dict[str, Any]:
        clean_email = str(record.get("candidate_email") or "").strip().lower()
        user = UserRepository.get_by_email(db, clean_email) if clean_email else None
        ext_id = str(record.get("id") or f"app_{int(time.time())}")
        row = JobApplication(
            external_id=ext_id,
            user_id=user.id if user else None,
            opportunity_id=str(record.get("opportunity_id") or "gen_opp"),
            opportunity_title=str(record.get("opportunity_title") or "General Application"),
            organization=str(record.get("organization") or "Partner Employer"),
            candidate_name=str(record.get("candidate_name") or "Candidate"),
            candidate_email=clean_email,
            portfolio_url=str(record.get("portfolio_url") or ""),
            cover_note=str(record.get("cover_note") or ""),
            resume_excerpt=str(record.get("resume_text") or "")[:500],
            apply_mode=str(record.get("mode") or ""),
            status=str(record.get("status") or "Submitted"),
        )
        db.add(row)
        db.flush()
        db.refresh(row)
        return {
            "id": row.external_id,
            "opportunity_id": row.opportunity_id,
            "opportunity_title": row.opportunity_title,
            "organization": row.organization,
            "candidate_name": row.candidate_name,
            "candidate_email": row.candidate_email,
            "resume_text": row.resume_excerpt,
            "portfolio_url": row.portfolio_url,
            "cover_note": row.cover_note,
            "mode": row.apply_mode,
            "status": row.status,
            "created_at": row.created_at.isoformat() if row.created_at else record.get("created_at"),
        }

    @staticmethod
    def list_applications(db: Session, email: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        clean = (email or "").strip().lower()
        bounded = max(1, min(500, int(limit or 100)))
        stmt = select(JobApplication).order_by(JobApplication.created_at.desc(), JobApplication.id.desc()).limit(bounded)
        if clean:
            stmt = stmt.where(JobApplication.candidate_email == clean)
        rows = db.execute(stmt).scalars().all()
        return [
            {
                "id": r.external_id,
                "opportunity_id": r.opportunity_id,
                "opportunity_title": r.opportunity_title,
                "organization": r.organization,
                "candidate_name": r.candidate_name,
                "candidate_email": r.candidate_email,
                "resume_text": r.resume_excerpt,
                "portfolio_url": r.portfolio_url,
                "cover_note": r.cover_note,
                "mode": r.apply_mode,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]

    @staticmethod
    def record_track_apply(
        db: Session,
        *,
        company: str = "",
        title: str = "",
        apply_link: str = "",
        email: str = "",
    ) -> ApplyTrackingEvent:
        clean_email = (email or "").strip().lower()
        user = UserRepository.get_by_email(db, clean_email) if clean_email else None
        event = ApplyTrackingEvent(
            user_id=user.id if user else None,
            company=str(company or "")[:255],
            title=str(title or "")[:500],
            apply_link=str(apply_link or "")[:1000],
        )
        db.add(event)
        db.flush()
        db.refresh(event)
        return event
