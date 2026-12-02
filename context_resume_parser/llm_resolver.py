"""Stage 3: Optional Context-Aware LLM Disambiguation with Strict Evidence Grounding."""

import json
import os
import re
from typing import Any, Dict, List, Optional

import httpx

from .document_extractor import DocumentStructure
from .schemas import ConfidenceLevel, ExtractedField, StructuredResumeParseResult
from .validators import (
    confidence_from_rubric,
    is_plausible_candidate_name,
    is_role_based_non_candidate_email,
    validate_email_syntax,
    validate_github_candidate,
    validate_linkedin_candidate,
    validate_phone_candidate,
    verify_evidence_grounding,
)


def _detect_configured_llm_provider() -> Optional[Dict[str, str]]:
    """Return configured LLM provider credentials from environment, if any."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_key:
        return {
            "provider": "gemini",
            "api_key": gemini_key.strip(),
            "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        }

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return {
            "provider": "openai",
            "api_key": openai_key.strip(),
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        }

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        return {
            "provider": "openai",
            "api_key": groq_key.strip(),
            "model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            "base_url": "https://api.groq.com/openai/v1",
        }

    ollama_url = os.getenv("OLLAMA_BASE_URL")
    if ollama_url:
        return {
            "provider": "ollama",
            "base_url": ollama_url.rstrip("/"),
            "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
        }

    return None


def build_llm_disambiguation_prompt(doc: DocumentStructure, baseline: StructuredResumeParseResult) -> str:
    """Build strict grounded JSON prompt for contextual disambiguation."""
    section_summary = "\n\n".join(
        f"[{sec.section_name} ({sec.section_type})]\n{sec.text}"
        for sec in doc.sections
        if sec.lines
    )[:7500]

    return (
        "You are an expert NLP information extraction verifier. "
        "Analyze the segmented document below and return STRICT JSON ONLY.\n"
        "RULES:\n"
        "1. NEVER invent or guess values. If missing or ambiguous, return null.\n"
        "2. NEVER treat greetings (Dear Hiring Manager, Dear Sir/Madam, Dear Dr./Mr./Ms.), recruiters, "
        "interviewers, references, or faculty as the candidate.\n"
        "3. NEVER treat HR/careers/company/support/reference emails or company/office/HR/reference phones as candidate contact info.\n"
        "4. NEVER classify an educational institution as an employer or a company/college as a project.\n"
        "5. Every extracted value MUST include an exact verbatim quote from the document in 'evidence'.\n"
        "6. Do NOT generate arbitrary confidence percentages.\n\n"
        f"Baseline document_type: {baseline.document_type}\n"
        "Return JSON with keys: document_type (resume|cv|cover_letter|job_application|other), "
        "candidate: {full_name, email, phone, location, linkedin, github} where each is {value, source_section, evidence}.\n\n"
        f"DOCUMENT SECTIONS:\n{section_summary}"
    )


def _extract_json_block(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        brace_m = re.search(r"\{[\s\S]*\}", cleaned)
        if brace_m:
            cleaned = brace_m.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def call_configured_llm(prompt: str, timeout: float = 8.0) -> Optional[Dict[str, Any]]:
    """Invoke configured LLM provider synchronously; return parsed JSON or None on failure."""
    cfg = _detect_configured_llm_provider()
    if not cfg:
        return None

    try:
        with httpx.Client(timeout=timeout) as client:
            if cfg["provider"] == "gemini":
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{cfg['model']}:generateContent?key={cfg['api_key']}"
                )
                resp = client.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "temperature": 0.0,
                            "responseMimeType": "application/json",
                        },
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    txt = (
                        data.get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                    )
                    return _extract_json_block(txt)

            elif cfg["provider"] == "openai":
                resp = client.post(
                    f"{cfg['base_url']}/chat/completions",
                    headers={"Authorization": f"Bearer {cfg['api_key']}"},
                    json={
                        "model": cfg["model"],
                        "temperature": 0.0,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": "Return strictly grounded JSON only."},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                if resp.status_code == 200:
                    txt = resp.json()["choices"][0]["message"]["content"]
                    return _extract_json_block(txt)

            elif cfg["provider"] == "ollama":
                resp = client.post(
                    f"{cfg['base_url']}/api/generate",
                    json={
                        "model": cfg["model"],
                        "prompt": prompt,
                        "format": "json",
                        "stream": False,
                        "options": {"temperature": 0.0},
                    },
                )
                if resp.status_code == 200:
                    return _extract_json_block(resp.json().get("response", ""))
    except Exception:
        return None

    return None


def resolve_with_optional_llm(
    doc: DocumentStructure,
    baseline: StructuredResumeParseResult,
    enable_llm: bool = True,
) -> StructuredResumeParseResult:
    """
    Optional Stage 3 contextual resolution.
    An LLM may fill or disambiguate a missing/uncertain field ONLY when:
    1) an LLM provider is configured,
    2) the document is a valid resume/CV,
    3) the proposed value & verbatim evidence pass Stage 4 strict verification & grounding.
    """
    if not enable_llm or not doc.allow_autofill:
        return baseline

    if _detect_configured_llm_provider() is None:
        return baseline

    prompt = build_llm_disambiguation_prompt(doc, baseline)
    llm_json = call_configured_llm(prompt)
    if not llm_json:
        return baseline

    # If LLM flags document as non-resume/cover_letter/job_application with verbatim justification, respect gate
    llm_doc_type = str(llm_json.get("document_type") or "").strip().lower()
    if llm_doc_type in {"cover_letter", "job_application", "other"} and doc.document_type not in {"resume", "cv"}:
        baseline.document_type = llm_doc_type  # type: ignore[assignment]
        baseline.allow_autofill = False
        return baseline

    llm_cand = llm_json.get("candidate") or {}
    if not isinstance(llm_cand, dict):
        return baseline

    # Only allow LLM to assist missing or medium fields — never override verified high-confidence or explicit ambiguity
    def maybe_apply_grounded(
        existing: ExtractedField,
        proposed_obj: Any,
        field_key: str,
    ) -> ExtractedField:
        if existing.confidence_level == "high" or existing.status == "ambiguous":
            return existing
        if not isinstance(proposed_obj, dict):
            return existing
        val = proposed_obj.get("value")
        ev = proposed_obj.get("evidence")
        sec = proposed_obj.get("source_section") or "Document Context"
        if not val or not ev or not isinstance(val, str) or not isinstance(ev, str):
            return existing

        # Mandatory Stage 4 grounding check: value & evidence MUST exist in source text
        if not verify_evidence_grounding(val, ev, doc.normalized_text):
            return existing

        # Field-specific validation gates
        if field_key == "full_name":
            ok, _ = is_plausible_candidate_name(val)
            if not ok:
                return existing
            strength = "strong" if str(sec).lower() in {"resume header", "contact information", "personal information"} else "incomplete"
            conf_lvl, conf_score = confidence_from_rubric(True, strength)
        elif field_key == "email":
            ok, norm_email, _ = validate_email_syntax(val)
            is_role, _ = is_role_based_non_candidate_email(norm_email)
            if not ok or is_role:
                return existing
            val = norm_email
            strength = "strong" if str(sec).lower() in {"resume header", "contact information"} else "incomplete"
            conf_lvl, conf_score = confidence_from_rubric(True, strength)
        elif field_key == "phone":
            p_info = validate_phone_candidate(val)
            if not p_info["accepted"]:
                return existing
            strength = "strong" if str(sec).lower() in {"resume header", "contact information"} else "incomplete"
            conf_lvl, conf_score = confidence_from_rubric(True, strength)
        elif field_key == "github":
            gh = validate_github_candidate(val)
            if not gh:
                return existing
            val = gh
            conf_lvl, conf_score = confidence_from_rubric(True, "incomplete")
        elif field_key == "linkedin":
            li = validate_linkedin_candidate(val)
            if not li:
                return existing
            val = li
            conf_lvl, conf_score = confidence_from_rubric(True, "incomplete")
        else:
            conf_lvl, conf_score = confidence_from_rubric(True, "incomplete")

        return ExtractedField(
            value=val,
            field_category=existing.field_category,
            evidence=f"Grounded LLM resolution ({sec}): '{ev[:160]}'",
            source_section=str(sec),
            confidence=conf_score,
            confidence_level=conf_lvl,
            status="verified" if conf_lvl == "high" else "needs_verification",
            auto_prefill=(conf_lvl == "high"),
            validation_checks=existing.validation_checks + ["llm_grounded:verified"],
            candidates=existing.candidates,
        )

    baseline.candidate.full_name = maybe_apply_grounded(baseline.candidate.full_name, llm_cand.get("full_name"), "full_name")
    baseline.candidate.email = maybe_apply_grounded(baseline.candidate.email, llm_cand.get("email"), "email")
    baseline.candidate.phone = maybe_apply_grounded(baseline.candidate.phone, llm_cand.get("phone"), "phone")
    baseline.candidate.location = maybe_apply_grounded(baseline.candidate.location, llm_cand.get("location"), "location")
    baseline.candidate.linkedin = maybe_apply_grounded(baseline.candidate.linkedin, llm_cand.get("linkedin"), "linkedin")
    baseline.candidate.github = maybe_apply_grounded(baseline.candidate.github, llm_cand.get("github"), "github")

    return baseline
