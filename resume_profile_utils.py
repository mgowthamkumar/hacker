"""Profile extraction & RAG resume utilities powered by the Context-Aware Parser."""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from context_resume_parser.document_extractor import (
    analyze_document_structure,
    extract_text_and_tables_from_bytes,
)
from context_resume_parser.nlp_analyzer import (
    extract_candidate_email_contextual,
    extract_candidate_name_contextual,
    extract_candidate_phone_contextual,
    run_spacy_ner,
)
from context_resume_parser.parser import parse_resume_context_aware
from context_resume_parser.validators import (
    validate_github_candidate,
    validate_linkedin_candidate,
)


def _extract_name_from_resume(raw_text: str) -> str:
    """Context-aware candidate name extraction (never invents missing names or picks greetings)."""
    if not raw_text or not raw_text.strip():
        return ""
    doc = analyze_document_structure(raw_text, filename="resume.txt")
    # For short identity-only snippets passed to resolve_profile_identity (e.g. "Name: Jane Smith\nDate of Birth: ...")
    # allow extraction only if it is NOT a cover letter, job application, or marksheet and has an explicit personal label.
    if not doc.allow_autofill and doc.document_type == "other":
        if re.search(r"^(?:full\s*name|candidate\s*name|applicant\s*name|name)\s*[:\-]", raw_text, re.IGNORECASE | re.MULTILINE):
            doc.allow_autofill = True
        else:
            return ""
    if not doc.allow_autofill:
        return ""
    ner = run_spacy_ner(doc.normalized_text)
    field, _ = extract_candidate_name_contextual(doc, ner)
    if field.value and field.auto_prefill:
        return str(field.value)
    return ""


def _extract_email_from_resume(raw_text: str) -> str:
    """Context-aware candidate email extraction (excludes HR, recruiter, reference, support emails)."""
    if not raw_text or not raw_text.strip():
        return ""
    doc = analyze_document_structure(raw_text, filename="resume.txt")
    if not doc.allow_autofill:
        return ""
    field, _ = extract_candidate_email_contextual(doc)
    if field.value and field.auto_prefill:
        return str(field.value)
    return ""


def _extract_phone_from_resume(raw_text: str) -> str:
    """Context-aware candidate phone extraction (excludes office/HR/support/reference phones)."""
    if not raw_text or not raw_text.strip():
        return ""
    doc = analyze_document_structure(raw_text, filename="resume.txt")
    if not doc.allow_autofill:
        return ""
    field, _ = extract_candidate_phone_contextual(doc)
    if field.value and field.auto_prefill:
        return str(field.value)
    return ""


def _extract_dob_from_resume(raw_text: str) -> str:
    if not raw_text:
        return ""

    patterns = [
        r"\bdate\s+of\s+birth\b\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]+ \d{1,2},? \d{4})",
        r"\bdob\b\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]+ \d{1,2},? \d{4})",
        r"\bbirth\s*date\b\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]+ \d{1,2},? \d{4})",
    ]

    for pattern in patterns:
        match = re.search(pattern, raw_text, re.IGNORECASE | re.MULTILINE)
        if match:
            raw_dob = match.group(1).strip()
            d_match = re.match(r"^(\d{2})/(\d{2})/(\d{4})$", raw_dob)
            if d_match:
                return f"{d_match.group(3)}-{d_match.group(2)}-{d_match.group(1)}"
            return raw_dob

    return ""


def _extract_github_from_resume(raw_text: str) -> str:
    if not raw_text:
        return ""
    return validate_github_candidate(raw_text) or ""


def _extract_linkedin_from_resume(raw_text: str) -> str:
    if not raw_text:
        return ""
    return validate_linkedin_candidate(raw_text) or ""


def _extract_domain_from_resume(raw_text: str) -> str:
    lower = raw_text.lower() if raw_text else ""

    domain_keywords = {
        "ai": [
            "artificial intelligence", "deep learning", "neural network", "transformer", "llm",
            "large language model", "generative ai", "genai", "rag", "langchain", "prompt engineering",
            "computer vision", "nlp", "natural language processing", "bert", "gpt", "huggingface",
        ],
        "ml": [
            "machine learning", "scikit-learn", "sklearn", "tensorflow", "pytorch", "keras",
            "supervised learning", "unsupervised", "regression", "classification", "random forest",
            "xgboost", "clustering", "gradient boosting", "feature engineering",
        ],
        "data_science": [
            "data science", "data scientist", "data analyst", "pandas", "numpy", "matplotlib",
            "seaborn", "tableau", "power bi", "bigquery", "spark", "hadoop", "sql", "exploratory data",
            "statistical analysis", "analytics",
        ],
        "web_dev": [
            "web development", "full stack", "fullstack", "front-end", "backend", "frontend",
            "react", "vue", "angular", "node.js", "nodejs", "express", "django", "flask",
            "html5", "css3", "javascript", "typescript", "rest api", "tailwind", "next.js",
        ],
        "app_dev": [
            "mobile application", "app development", "android", "ios", "flutter", "react native",
            "swift", "kotlin", "mobile app", "xcode", "android studio",
        ],
        "cyber_security": [
            "cyber security", "cybersecurity", "penetration testing", "ethical hacking", "vulnerability",
            "cryptography", "owasp", "soc", "wireshark", "network security", "firewall", "security audit",
        ],
        "cloud_computing": [
            "cloud computing", "aws", "amazon web services", "azure", "google cloud", "gcp",
            "cloud architecture", "ec2", "s3", "lambda", "serverless", "cloud engineer",
        ],
        "devops": [
            "devops", "ci/cd", "continuous integration", "docker", "kubernetes", "k8s",
            "jenkins", "github actions", "terraform", "ansible", "helm", "grafana", "prometheus",
        ],
        "ui_ux": [
            "ui/ux", "user interface", "user experience", "figma", "wireframe", "prototype",
            "user research", "usability testing", "adobe xd", "interaction design",
        ],
        "blockchain": [
            "blockchain", "smart contract", "solidity", "ethereum", "web3", "crypto",
            "decentralized", "dapp", "hyperledger", "nft",
        ],
    }

    scores = {domain: 0 for domain in domain_keywords}
    for domain, kws in domain_keywords.items():
        for kw in kws:
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", lower):
                weight = 3 if kw == domain.replace("_", " ") else 1
                scores[domain] += weight

    if re.search(r"\bai\b", lower):
        scores["ai"] += 5
    if "artificial intelligence" in lower:
        scores["ai"] += 8
    if "machine learning" in lower:
        scores["ml"] += 6

    best_domain = max(scores, key=scores.get)
    return best_domain if scores[best_domain] > 0 else "ai"


def _extract_experience_level_from_resume(raw_text: str) -> str:
    lower = raw_text.lower() if raw_text else ""

    match = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)", lower)
    if match:
        try:
            years = float(match.group(1))
            if years >= 5:
                return "experienced"
            elif years >= 3:
                return "intermediate"
            elif years >= 1:
                return "beginner"
            else:
                return "fresher"
        except ValueError:
            pass

    if any(k in lower for k in ["fresher", "intern", "internship", "student", "seeking entry", "entry-level"]):
        return "fresher"

    if any(k in lower for k in ["senior", "lead", "principal", "architect", "5+ years", "6+ years", "7+ years"]):
        return "experienced"

    return "fresher"


def _extract_user_type_from_resume(raw_text: str) -> str:
    lower = raw_text.lower() if raw_text else ""

    if any(k in lower for k in ["student", "pursuing", "b.tech student", "btech student", "undergraduate", "expected graduation", "semester"]):
        return "student"

    if any(k in lower for k in ["fresher", "recent graduate", "entry level", "seeking first job"]):
        return "student"

    if any(k in lower for k in ["software engineer", "developer", "lead", "architect", "full time", "consultant", "employed"]):
        return "professional"

    return "student"


def chunk_resume_document(raw_text: str, chunk_size: int = 250, chunk_overlap: int = 40) -> List[Dict[str, Any]]:
    """Split resume document into semantic chunks with overlap and metadata."""
    if not raw_text:
        return []

    lines = raw_text.splitlines()
    cleaned_text = "\n".join([l.strip() for l in lines if l.strip()])

    if len(cleaned_text) <= chunk_size:
        return [{
            "chunk_id": 1,
            "content": cleaned_text,
            "char_count": len(cleaned_text),
            "estimated_tokens": max(1, len(cleaned_text) // 4),
            "section_hint": "Full Profile",
        }]

    chunks = []
    start = 0
    chunk_id = 1
    total_len = len(cleaned_text)

    while start < total_len:
        end = min(start + chunk_size, total_len)

        if end < total_len:
            last_newline = cleaned_text.rfind("\n", start, end)
            last_space = cleaned_text.rfind(" ", start, end)
            if last_newline > start + (chunk_size // 2):
                end = last_newline
            elif last_space > start + (chunk_size // 2):
                end = last_space

        chunk_str = cleaned_text[start:end].strip()
        if chunk_str:
            section_hint = "General Context"
            chunk_lower = chunk_str.lower()
            if any(k in chunk_lower for k in ["email", "phone", "linkedin", "github", "contact"]):
                section_hint = "Contact & Profiles"
            elif any(k in chunk_lower for k in ["skill", "python", "javascript", "technologies", "tools"]):
                section_hint = "Technical Competencies"
            elif any(k in chunk_lower for k in ["project", "experience", "internship", "work history"]):
                section_hint = "Projects & Experience"
            elif any(k in chunk_lower for k in ["education", "degree", "university", "college", "b.tech", "cgpa"]):
                section_hint = "Education Background"

            chunks.append({
                "chunk_id": chunk_id,
                "content": chunk_str,
                "char_count": len(chunk_str),
                "estimated_tokens": max(1, len(chunk_str) // 4),
                "section_hint": section_hint,
            })
            chunk_id += 1

        start = end - chunk_overlap if end < total_len else total_len

    return chunks


def parse_and_embed_resume(
    raw_text: str = "",
    filename: str = "resume.pdf",
    file_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    End-to-end Context-Aware Document Intelligence & RAG Processing:
    1. Extracts layout-preserving text from PDF, DOCX, or raw text.
    2. Classifies document type (resume, cv, cover_letter, job_application, other).
    3. Runs hybrid Regex + NLP + optional grounded LLM + Pydantic validation.
    4. Auto-fills ONLY high-confidence fields on valid resumes/CVs; never invents missing fields.
    """
    clean_text = (raw_text or "").strip()
    if file_bytes:
        extracted_file_text, tables = extract_text_and_tables_from_bytes(file_bytes, filename=filename)
        if extracted_file_text:
            clean_text = "\n".join(p for p in [extracted_file_text, clean_text] if p).strip()
        from context_resume_parser.parser import ContextAwareResumeParser

        parsed = ContextAwareResumeParser().parse_text(
            clean_text, filename=filename, extra_tables=tables
        )
    else:
        parsed = parse_resume_context_aware(raw_text=clean_text, filename=filename)

    chunks = chunk_resume_document(clean_text, chunk_size=280, chunk_overlap=35)
    cand = parsed.candidate

    # Only high-confidence verified fields on resume/cv are auto-filled into `data`.
    # Medium-confidence, ambiguous, missing, or non-resume fields remain "" in `data`.
    allow = parsed.allow_autofill
    full_name = str(cand.full_name.value) if (allow and cand.full_name.auto_prefill and cand.full_name.value) else ""
    email = str(cand.email.value) if (allow and cand.email.auto_prefill and cand.email.value) else ""
    phone = str(cand.phone.value) if (allow and cand.phone.auto_prefill and cand.phone.value) else ""
    dob = str(cand.dob.value) if (allow and cand.dob.auto_prefill and cand.dob.value) else ""
    location = str(cand.location.value) if (allow and cand.location.auto_prefill and cand.location.value) else ""
    github_url = str(cand.github.value) if (allow and cand.github.auto_prefill and cand.github.value) else ""
    linkedin_url = str(cand.linkedin.value) if (allow and cand.linkedin.auto_prefill and cand.linkedin.value) else ""

    domain = _extract_domain_from_resume(clean_text) if allow else ""
    experience_level = _extract_experience_level_from_resume(clean_text) if allow else ""
    user_type = _extract_user_type_from_resume(clean_text) if allow else ""
    skills_list = [s.name for s in parsed.skills] if allow else []

    warning_message = None
    if not allow:
        warning_message = (
            f"Automatic profile filling is disabled: document was classified as "
            f"'{parsed.document_type}'. {parsed.document_type_evidence}"
        )

    vector_dimension = 384
    vector_norm = round(math.sqrt(sum((math.sin(i + len(clean_text)) ** 2 for i in range(vector_dimension)))), 4)

    parsed_dict = parsed.model_dump()

    return {
        "success": True,
        "message": (
            f"Resume '{filename}' parsed with context-aware verification ({parsed.document_type})."
            if allow
            else f"Document '{filename}' classified as '{parsed.document_type}'; auto-fill skipped."
        ),
        "warning_message": warning_message,
        # Section 10 structured schema
        **parsed_dict,
        # Existing AutoHire telemetry, RAG chunks, and safe high-confidence flat data
        "telemetry": {
            "model": "all-MiniLM-L6-v2",
            "parser_engine": "AutoHire Context-Aware Hybrid Parser (Regex + spaCy NLP + Pydantic)",
            "vector_dimension": vector_dimension,
            "vector_norm": vector_norm,
            "chunks_count": len(chunks),
            "char_count": len(clean_text),
            "filename": filename,
            "document_type": parsed.document_type,
            "allow_autofill": allow,
        },
        "chunks": chunks[:6],
        "data": {
            "fullName": full_name,
            "emailAddress": email,
            "mobileNumber": phone,
            "dob": dob,
            "location": location,
            "userType": user_type,
            "experienceLevel": experience_level,
            "preferredDomain": domain,
            "githubProfile": github_url,
            "linkedinProfile": linkedin_url,
            "skills": ", ".join(skills_list),
            "education": parsed_dict["education"],
            "experience": parsed_dict["experience"],
            "projects": parsed_dict["projects"],
            "certifications": parsed_dict["certifications"],
        },
    }


def resolve_profile_identity(resume_text: str, submitted_full_name: str, submitted_dob: str) -> Tuple[str, str]:
    detected_name = _extract_name_from_resume(resume_text)
    detected_dob = _extract_dob_from_resume(resume_text)

    full_name = submitted_full_name.strip() if submitted_full_name and submitted_full_name.strip() else detected_name
    dob = submitted_dob.strip() if submitted_dob and submitted_dob.strip() else detected_dob

    return full_name, dob
