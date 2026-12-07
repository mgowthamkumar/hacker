"""SQLAlchemy ORM models for AutoHire AI relational persistence on Supabase PostgreSQL."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


PG_BIGINT_PK = BigInteger().with_variant(Integer(), "sqlite")
PG_JSONB = JSONB().with_variant(JSON(), "sqlite")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base shared across all AutoHire AI PostgreSQL tables."""


class UserAccount(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(PG_BIGINT_PK, Identity(always=False), primary_key=True)
    external_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    email: Mapped[str] = mapped_column(Text, nullable=False, unique=True, index=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, default="Candidate")
    password_salt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    password_hash: Mapped[str] = mapped_column(Text, nullable=False, default="")
    legacy_password: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    picture: Mapped[str] = mapped_column(Text, nullable=False, default="")
    location: Mapped[str] = mapped_column(Text, nullable=False, default="")
    skills_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    certification_details: Mapped[str] = mapped_column(Text, nullable=False, default="")
    leetcode_profile: Mapped[str] = mapped_column(Text, nullable=False, default="")
    github_profile: Mapped[str] = mapped_column(Text, nullable=False, default="")
    github_username: Mapped[str] = mapped_column(Text, nullable=False, default="")
    linkedin_profile: Mapped[str] = mapped_column(Text, nullable=False, default="")
    linkedin_username: Mapped[str] = mapped_column(Text, nullable=False, default="")
    projects_json: Mapped[List[Any]] = mapped_column(PG_JSONB, nullable=False, default=list)
    profile_json: Mapped[Dict[str, Any]] = mapped_column(PG_JSONB, nullable=False, default=dict)
    trusted_devices_json: Mapped[List[Any]] = mapped_column(PG_JSONB, nullable=False, default=list)
    email_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verified_at: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow, server_default=func.now()
    )

    resumes: Mapped[List["ResumeRecord"]] = relationship(back_populates="user", lazy="raise")
    analyses: Mapped[List["AnalysisHistory"]] = relationship(back_populates="user", lazy="raise")
    applications: Mapped[List["JobApplication"]] = relationship(back_populates="user", lazy="raise")

    def to_legacy_dict(self, include_auth_secrets: bool = False) -> Dict[str, Any]:
        """Serialize back into existing API/users.json structure cleanly."""
        profile = dict(self.profile_json or {})
        base = {
            "id": self.external_id,
            "name": self.name,
            "email": self.email,
            "picture": self.picture,
            "location": self.location,
            "skills": self.skills_text,
            "certificationDetails": self.certification_details,
            "leetcodeProfile": self.leetcode_profile,
            "githubProfile": self.github_profile,
            "githubUsername": self.github_username,
            "linkedinProfile": self.linkedin_profile,
            "linkedinUsername": self.linkedin_username,
            "projects": list(self.projects_json or []),
            "profile": profile,
            "emailVerified": bool(self.email_verified),
            "isVerified": bool(self.is_verified),
            "trustedDevices": list(self.trusted_devices_json or []),
            "verifiedAt": self.verified_at,
        }
        if include_auth_secrets:
            base["passwordSalt"] = self.password_salt
            base["passwordHash"] = self.password_hash
            base["password"] = self.legacy_password or ""
        return base


class ResumeRecord(Base):
    __tablename__ = "resumes"
    __table_args__ = (
        Index("ix_resumes_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(PG_BIGINT_PK, Identity(always=False), primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        PG_BIGINT_PK, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    email: Mapped[str] = mapped_column(Text, nullable=False, default="", index=True)
    filename: Mapped[str] = mapped_column(Text, nullable=False, default="uploaded_resume.pdf")
    content_sha256: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    document_type: Mapped[str] = mapped_column(Text, nullable=False, default="resume")
    extraction_method: Mapped[str] = mapped_column(Text, nullable=False, default="text")
    detected_domain: Mapped[str] = mapped_column(Text, nullable=False, default="")
    parsed_profile_json: Mapped[Dict[str, Any]] = mapped_column(PG_JSONB, nullable=False, default=dict)
    skills_json: Mapped[List[Any]] = mapped_column(PG_JSONB, nullable=False, default=list)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    vector_collection: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    user: Mapped[Optional["UserAccount"]] = relationship(back_populates="resumes", lazy="raise")
    analyses: Mapped[List["AnalysisHistory"]] = relationship(back_populates="resume", lazy="raise")


class AnalysisHistory(Base):
    __tablename__ = "analysis_history"
    __table_args__ = (
        Index("ix_analysis_history_user_created", "user_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(PG_BIGINT_PK, Identity(always=False), primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        PG_BIGINT_PK, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    resume_id: Mapped[Optional[int]] = mapped_column(
        PG_BIGINT_PK, ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True, index=True
    )
    email: Mapped[str] = mapped_column(Text, nullable=False, default="", index=True)
    predicted_domain: Mapped[str] = mapped_column(Text, nullable=False, default="")
    total_score: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ats_score: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    hackathon_probability: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    internship_probability: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    grade: Mapped[str] = mapped_column(Text, nullable=False, default="")
    detected_skills_json: Mapped[List[Any]] = mapped_column(PG_JSONB, nullable=False, default=list)
    suggested_jobs_json: Mapped[List[Any]] = mapped_column(PG_JSONB, nullable=False, default=list)
    result_summary_json: Mapped[Dict[str, Any]] = mapped_column(PG_JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    user: Mapped[Optional["UserAccount"]] = relationship(back_populates="analyses", lazy="raise")
    resume: Mapped[Optional["ResumeRecord"]] = relationship(back_populates="analyses", lazy="raise")


class JobApplication(Base):
    __tablename__ = "job_applications"

    id: Mapped[int] = mapped_column(PG_BIGINT_PK, Identity(always=False), primary_key=True)
    external_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        PG_BIGINT_PK, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    opportunity_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    opportunity_title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    organization: Mapped[str] = mapped_column(Text, nullable=False, default="")
    candidate_name: Mapped[str] = mapped_column(Text, nullable=False, default="")
    candidate_email: Mapped[str] = mapped_column(Text, nullable=False, default="", index=True)
    portfolio_url: Mapped[str] = mapped_column(Text, nullable=False, default="")
    cover_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    resume_excerpt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    apply_mode: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="Submitted")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    user: Mapped[Optional["UserAccount"]] = relationship(back_populates="applications", lazy="raise")


class ApplyTrackingEvent(Base):
    __tablename__ = "apply_tracking_events"

    id: Mapped[int] = mapped_column(PG_BIGINT_PK, Identity(always=False), primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        PG_BIGINT_PK, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    company: Mapped[str] = mapped_column(Text, nullable=False, default="")
    title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    apply_link: Mapped[str] = mapped_column(Text, nullable=False, default="")
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
