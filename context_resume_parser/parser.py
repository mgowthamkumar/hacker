"""Orchestrator for the 4-stage hybrid Context-Aware AI Resume Parser."""

import re
from typing import Any, Dict, List, Optional, Set

from .document_extractor import (
    DocumentStructure,
    analyze_document_structure,
    extract_document_with_layout,
    extract_text_and_tables_from_bytes,
)
from .llm_resolver import resolve_with_optional_llm
from .nlp_analyzer import (
    extract_additional_sections_contextual,
    extract_candidate_email_contextual,
    extract_candidate_name_contextual,
    extract_candidate_phone_contextual,
    extract_certifications_contextual,
    extract_dob_location_social,
    extract_education_contextual,
    extract_experience_contextual,
    extract_projects_contextual,
    extract_skills_contextual,
    run_spacy_ner,
)
from .schemas import (
    ExtractedField,
    StructuredCandidate,
    StructuredResumeParseResult,
)
from .validators import verify_evidence_grounding


def _compute_missing_fields(result: StructuredResumeParseResult) -> List[str]:
    missing: List[str] = []
    cand = result.candidate
    checks = [
        ("full_name", cand.full_name),
        ("email", cand.email),
        ("phone", cand.phone),
        ("location", cand.location),
        ("linkedin", cand.linkedin),
        ("github", cand.github),
    ]
    for field_name, field_obj in checks:
        if field_obj.value is None or field_obj.value == "":
            missing.append(field_name)

    if not result.education:
        missing.append("education")
    if not result.skills:
        missing.append("skills")
    if not result.experience:
        missing.append("experience")
    if not result.projects:
        missing.append("projects")
    return missing


def _enforce_evidence_gate(field_obj: ExtractedField, doc: DocumentStructure) -> ExtractedField:
    """Ensure no non-null value passes without valid evidence grounded in document text."""
    if field_obj.value is None or field_obj.value == "":
        return field_obj
    if not doc.allow_autofill:
        return ExtractedField(
            value=None,
            field_category=field_obj.field_category,
            evidence=field_obj.evidence,
            source_section=field_obj.source_section,
            confidence=0.0,
            confidence_level="missing",
            status="blocked_non_resume",
            auto_prefill=False,
        )
    if not verify_evidence_grounding(field_obj.value, field_obj.evidence, doc.normalized_text):
        return ExtractedField(
            value=None,
            field_category=field_obj.field_category,
            evidence="Rejected candidate value due to missing verifiable document evidence.",
            source_section=field_obj.source_section,
            confidence=0.0,
            confidence_level="low",
            status="rejected",
            auto_prefill=False,
        )
    # Enforce rule: ONLY high-confidence fields can be automatically prefilled
    field_obj.auto_prefill = field_obj.confidence_level == "high"
    return field_obj


class ContextAwareResumeParser:
    """Hybrid Regex + NLP + Optional Grounded LLM + Pydantic-Validated Resume Parser."""

    def parse_bytes(
        self,
        file_bytes: bytes,
        filename: str = "resume.pdf",
        extra_text: str = "",
        enable_llm: bool = True,
    ) -> StructuredResumeParseResult:
        layout = extract_document_with_layout(file_bytes, filename=filename)
        extracted_text = layout["text"]
        combined = "\n".join(part for part in [extracted_text, (extra_text or "").strip()] if part).strip()
        # Preserve per-line layout metadata when extra_text didn't shift line count
        line_meta = layout["line_meta"] if not (extra_text or "").strip() else None
        return self.parse_text(
            combined,
            filename=filename,
            extra_tables=layout["tables"],
            enable_llm=enable_llm,
            line_meta=line_meta,
            column_count=layout["column_count"],
            page_count=layout["page_count"],
            extraction_method=layout["extraction_method"],
        )

    def parse_text(
        self,
        raw_text: str,
        filename: str = "resume.txt",
        extra_tables: Optional[List[List[List[str]]]] = None,
        enable_llm: bool = True,
        line_meta: Optional[List[Dict[str, Any]]] = None,
        column_count: int = 1,
        page_count: int = 1,
        extraction_method: str = "text",
        pre_analyzed_doc: Optional[DocumentStructure] = None,
    ) -> StructuredResumeParseResult:
        # Stage 1: Document Understanding & Segmentation (reuse pre-analyzed structure when provided)
        doc = pre_analyzed_doc if pre_analyzed_doc is not None else analyze_document_structure(
            raw_text or "",
            filename=filename,
            line_meta=line_meta,
            column_count=column_count,
            page_count=page_count,
            extraction_method=extraction_method,
        )
        if extra_tables:
            doc.tables = extra_tables + doc.tables
            doc.has_tables = bool(doc.tables)

        # Stage 2: NLP Named Entity Recognition & Contextual Extraction
        ner_entities = run_spacy_ner(doc.normalized_text)

        full_name_field, excluded_names = extract_candidate_name_contextual(doc, ner_entities)
        email_field, excluded_emails = extract_candidate_email_contextual(
            doc, candidate_name=full_name_field.value if isinstance(full_name_field.value, str) else None
        )
        phone_field, excluded_phones = extract_candidate_phone_contextual(doc)
        dob_field, loc_field, li_field, gh_field, lc_field = extract_dob_location_social(doc, ner_entities)

        education = extract_education_contextual(doc)
        edu_institutions: Set[str] = {
            e.institution.lower() for e in education if e.institution
        }
        experience = extract_experience_contextual(doc, ner_entities, edu_institutions)
        exp_orgs: Set[str] = {
            ex.organization.lower() for ex in experience if ex.organization
        }
        skills, excluded_skills = extract_skills_contextual(doc)
        projects = extract_projects_contextual(doc, exp_orgs, edu_institutions)
        certifications = extract_certifications_contextual(doc)
        extra_sections = extract_additional_sections_contextual(doc)

        excluded_all = excluded_names + excluded_emails + excluded_phones + excluded_skills

        baseline = StructuredResumeParseResult(
            document_type=doc.document_type,
            allow_autofill=doc.allow_autofill,
            classification_status=doc.classification_status,
            document_type_evidence=doc.document_type_evidence,
            classification_evidence=doc.classification_evidence,
            document_type_confidence=doc.document_type_confidence,
            candidate=StructuredCandidate(
                full_name=full_name_field,
                email=email_field,
                phone=phone_field,
                dob=dob_field,
                location=loc_field,
                linkedin=li_field,
                github=gh_field,
                leetcode=lc_field,
            ),
            education=education,
            skills=skills,
            soft_skills=extra_sections["soft_skills"],
            experience=experience,
            projects=projects,
            certifications=certifications,
            achievements=extra_sections["achievements"],
            languages=extra_sections["languages"],
            interests=extra_sections["interests"],
            missing_fields=[],
            excluded_entities=excluded_all,
            document_structure={
                "line_count": len(doc.lines),
                "column_count": doc.column_count,
                "page_count": doc.page_count,
                "extraction_method": doc.extraction_method,
                "sections": [
                    {
                        "section_type": s.section_type,
                        "section_name": s.section_name,
                        "line_range": [s.start_line, s.end_line],
                        "line_count": len(s.lines),
                    }
                    for s in doc.sections
                ],
                "has_tables": doc.has_tables,
                "table_count": len(doc.tables),
                "bullet_count": doc.bullet_count,
                "has_salutation": doc.has_salutation,
                "has_signature_block": doc.has_signature_block,
                "classification_signals": doc.classification_signals,
            },
        )

        # Stage 3: Optional Grounded LLM Disambiguation
        resolved = resolve_with_optional_llm(doc, baseline, enable_llm=enable_llm)

        # Stage 4: Strict Evidence & Confidence Gate
        resolved.candidate.full_name = _enforce_evidence_gate(resolved.candidate.full_name, doc)
        resolved.candidate.email = _enforce_evidence_gate(resolved.candidate.email, doc)
        resolved.candidate.phone = _enforce_evidence_gate(resolved.candidate.phone, doc)
        resolved.candidate.dob = _enforce_evidence_gate(resolved.candidate.dob, doc)
        resolved.candidate.location = _enforce_evidence_gate(resolved.candidate.location, doc)
        resolved.candidate.linkedin = _enforce_evidence_gate(resolved.candidate.linkedin, doc)
        resolved.candidate.github = _enforce_evidence_gate(resolved.candidate.github, doc)
        resolved.candidate.leetcode = _enforce_evidence_gate(resolved.candidate.leetcode, doc)

        resolved.missing_fields = _compute_missing_fields(resolved)
        return resolved


_DEFAULT_PARSER = ContextAwareResumeParser()


def parse_resume_context_aware(
    raw_text: str = "",
    filename: str = "resume.pdf",
    file_bytes: Optional[bytes] = None,
    enable_llm: bool = True,
) -> StructuredResumeParseResult:
    """Convenience entry point to parse text or file bytes into StructuredResumeParseResult."""
    if file_bytes:
        return _DEFAULT_PARSER.parse_bytes(
            file_bytes=file_bytes,
            filename=filename,
            extra_text=raw_text,
            enable_llm=enable_llm,
        )
    return _DEFAULT_PARSER.parse_text(raw_text=raw_text, filename=filename, enable_llm=enable_llm)
