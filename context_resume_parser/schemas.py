"""Pydantic v2 schemas for context-aware, evidence-grounded resume extraction."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["high", "medium", "low", "missing"]
DocumentType = Literal["resume", "cv", "cover_letter", "job_application", "other"]


class FieldCandidate(BaseModel):
    """Represents one candidate interpretation for an extracted field."""

    value: str
    field_category: str
    source_section: str
    evidence: str
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel
    status: str
    validation_checks: List[str] = Field(default_factory=list)


class ExtractedField(BaseModel):
    """Field-level extraction record with provenance, evidence, and confidence."""

    value: Optional[Any] = None
    field_category: str = ""
    evidence: Optional[str] = None
    source_section: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = "missing"
    status: str = "missing"
    auto_prefill: bool = False
    validation_checks: List[str] = Field(default_factory=list)
    candidates: List[FieldCandidate] = Field(default_factory=list)


class EducationEntry(BaseModel):
    """Structured educational qualification with provenance."""

    degree: Optional[str] = None
    department: Optional[str] = None
    institution: Optional[str] = None
    graduation_year: Optional[str] = None
    cgpa: Optional[str] = None
    raw_text: str = ""
    source_section: str = "Education"
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = "medium"
    status: str = "verified"


class ExperienceEntry(BaseModel):
    """Structured work/internship experience entry with provenance."""

    organization: Optional[str] = None
    job_title: Optional[str] = None
    employment_period: Optional[str] = None
    responsibilities: List[str] = Field(default_factory=list)
    raw_text: str = ""
    source_section: str = "Work Experience"
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = "medium"
    status: str = "verified"


class ProjectEntry(BaseModel):
    """Structured project entry with provenance."""

    title: str
    description: str = ""
    tech_stack: List[str] = Field(default_factory=list)
    url: Optional[str] = None
    source_section: str = "Projects"
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = "medium"
    status: str = "verified"


class SkillEntry(BaseModel):
    """Verified technical skill with source section and evidence quote."""

    name: str
    category: str = "Technical Skill"
    source_section: str = "Technical Skills"
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = "medium"
    status: str = "verified"


class CertificationEntry(BaseModel):
    """Verified certification or license entry with provenance."""

    name: str
    issuer: Optional[str] = None
    year: Optional[str] = None
    source_section: str = "Certifications"
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel = "medium"
    status: str = "verified"


class ExcludedEntity(BaseModel):
    """Logs non-candidate entities intentionally excluded (e.g., HR email, greeting)."""

    field_category: str
    value: str
    reason: str
    source_section: str = ""
    evidence: str = ""


class StructuredCandidate(BaseModel):
    """Candidate profile fields with per-field confidence and evidence."""

    full_name: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="candidate_name")
    )
    email: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="candidate_email")
    )
    phone: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="candidate_phone")
    )
    dob: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="date_of_birth")
    )
    location: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="location")
    )
    linkedin: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="linkedin_profile")
    )
    github: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="github_profile")
    )
    leetcode: ExtractedField = Field(
        default_factory=lambda: ExtractedField(field_category="leetcode_profile")
    )


class StructuredResumeParseResult(BaseModel):
    """Complete context-aware extraction payload."""

    document_type: DocumentType
    allow_autofill: bool
    classification_status: str = "verified"
    document_type_evidence: str
    classification_evidence: List[str] = Field(default_factory=list)
    document_type_confidence: float = Field(ge=0.0, le=1.0)
    candidate: StructuredCandidate
    education: List[EducationEntry] = Field(default_factory=list)
    skills: List[SkillEntry] = Field(default_factory=list)
    soft_skills: List[str] = Field(default_factory=list)
    experience: List[ExperienceEntry] = Field(default_factory=list)
    projects: List[ProjectEntry] = Field(default_factory=list)
    certifications: List[CertificationEntry] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    interests: List[str] = Field(default_factory=list)
    missing_fields: List[str] = Field(default_factory=list)
    excluded_entities: List[ExcludedEntity] = Field(default_factory=list)
    document_structure: Dict[str, Any] = Field(default_factory=dict)
    pipeline_stages: Dict[str, Any] = Field(default_factory=dict)
