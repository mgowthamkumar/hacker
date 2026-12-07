"""Stage 2: NLP entity detection, role ownership disambiguation, and section extraction."""

import importlib.util
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

from .document_extractor import DocumentLine, DocumentSection, DocumentStructure
from .schemas import (
    CertificationEntry,
    EducationEntry,
    ExcludedEntity,
    ExperienceEntry,
    ExtractedField,
    FieldCandidate,
    ProjectEntry,
    SkillEntry,
)
from .validators import (
    ORG_OR_SCHOOL_HINTS,
    SKILL_TAXONOMY,
    clean_person_name_candidate,
    confidence_from_rubric,
    is_plausible_candidate_name,
    is_role_based_non_candidate_email,
    validate_email_syntax,
    validate_github_candidate,
    validate_leetcode_candidate,
    validate_linkedin_candidate,
    validate_phone_candidate,
    validate_skill_in_context,
    verify_evidence_grounding,
)

EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?){2,3}\d{2,5}"
)
URL_REGEX = re.compile(r"https?://[^\s,;|)>\]\"']+|(?:www\.)?[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/[^\s,;|)>\]\"']*", re.IGNORECASE)

NON_CANDIDATE_PERSON_CUES = re.compile(
    r"\b(?:dear|to\s*:|attn\s*:|attention\s*:|recruiter|talent\s+acquisition|hiring\s+manager|hr\b|human\s+resources|interviewer|company\s+contact|contact\s+person|reporting\s+(?:to|manager)|supervisor|mentor|advisor|project\s+guide|guide\s*:|faculty|professor|prof\.|dean|hod|principal|father(?:'s)?\s+name|mother(?:'s)?\s+name|guardian|reference|referee|recommended\s+by|submitted\s+to)\b",
    re.IGNORECASE,
)

NON_CANDIDATE_EMAIL_CUES = re.compile(
    r"\b(?:recruiter|hiring\s+manager|hr\b|human\s+resources|interviewer|company\s+(?:email|contact)|office\s+email|reference|referee|faculty|advisor|mentor|professor|supervisor|guide|manager\s*:|customer\s+support|support|helpdesk|dear\b|to\s*:)\b",
    re.IGNORECASE,
)

NON_CANDIDATE_PHONE_CUES = re.compile(
    r"\b(?:company\s+(?:phone|contact|number|tel)|office(?:\s+phone|\s+tel|\s+landline)?|landline|tel\s*\(office\)|hr\b|recruiter|hiring\s+manager|interviewer|reference|referee|customer\s+(?:support|care|service)|support|helpdesk|toll[\s-]?free|fax|reception|switchboard|university\s+phone|college\s+phone|ext\.|extension)\b",
    re.IGNORECASE,
)

CANDIDATE_NAME_LABEL_RE = re.compile(
    r"^(?:full\s*name|candidate\s*name|applicant\s*name|name)\s*(?::|-|\|)\s*(.+)$",
    re.IGNORECASE,
)
DISALLOWED_NAME_LABEL_RE = re.compile(
    r"\b(?:company|organization|employer|college|university|school|institute|project|father|mother|guardian|recruiter|manager|interviewer|supervisor|reference|referee|faculty|mentor|guide|client|course|degree|user)\s*(?:'s)?\s*name\b",
    re.IGNORECASE,
)

EDU_INSTITUTION_KWS = (
    "university", "college", "institute", "school", "academy", "polytechnic",
    "iit", "nit", "iiit", "bits", "high school", "secondary school", "junior college",
)

COMPANY_HINTS = (
    "inc", "inc.", "ltd", "ltd.", "llc", "corp", "corporation", "technologies",
    "solutions", "systems", "software", "consulting", "labs", "studios", "digital",
    "analytics", "services", "pvt", "private limited", "group", "ventures", "ai",
)

DEGREE_PATTERNS = [
    (re.compile(r"\b(?:B\.?\s*Tech|BTech|Bachelor\s+of\s+Technology)\b", re.IGNORECASE), "B.Tech"),
    (re.compile(r"\b(?:M\.?\s*Tech|MTech|Master\s+of\s+Technology)\b", re.IGNORECASE), "M.Tech"),
    (re.compile(r"\b(?:B\.?\s*E\.?|Bachelor\s+of\s+Engineering)\b", re.IGNORECASE), "B.E"),
    (re.compile(r"\b(?:M\.?\s*E\.?|Master\s+of\s+Engineering)\b", re.IGNORECASE), "M.E"),
    (re.compile(r"\b(?:B\.?\s*Sc\.?|BSc|Bachelor\s+of\s+Science)\b", re.IGNORECASE), "B.Sc"),
    (re.compile(r"\b(?:M\.?\s*Sc\.?|MSc|Master\s+of\s+Science)\b", re.IGNORECASE), "M.Sc"),
    (re.compile(r"\b(?:B\.?\s*C\.?\s*A\.?|Bachelor\s+of\s+Computer\s+Applications)\b", re.IGNORECASE), "BCA"),
    (re.compile(r"\b(?:M\.?\s*C\.?\s*A\.?|Master\s+of\s+Computer\s+Applications)\b", re.IGNORECASE), "MCA"),
    (re.compile(r"\b(?:B\.?\s*B\.?\s*A\.?|Bachelor\s+of\s+Business\s+Administration)\b", re.IGNORECASE), "BBA"),
    (re.compile(r"\b(?:M\.?\s*B\.?\s*A\.?|Master\s+of\s+Business\s+Administration)\b", re.IGNORECASE), "MBA"),
    (re.compile(r"\b(?:B\.?\s*Com\.?|Bachelor\s+of\s+Commerce)\b", re.IGNORECASE), "B.Com"),
    (re.compile(r"\b(?:M\.?\s*Com\.?|Master\s+of\s+Commerce)\b", re.IGNORECASE), "M.Com"),
    (re.compile(r"\b(?:B\.?\s*A\.?|Bachelor\s+of\s+Arts)\b", re.IGNORECASE), "B.A"),
    (re.compile(r"\b(?:M\.?\s*A\.?|Master\s+of\s+Arts)\b", re.IGNORECASE), "M.A"),
    (re.compile(r"\b(?:Ph\.?\s*D\.?|Doctor\s+of\s+Philosophy)\b", re.IGNORECASE), "Ph.D"),
    (re.compile(r"\b(?:M\.?\s*B\.?\s*B\.?\s*S\.?|B\.?\s*D\.?\s*S\.?|B\.?\s*Pharma|M\.?\s*Pharma)\b", re.IGNORECASE), "Medical Degree"),
    (re.compile(r"\b(?:Higher\s+Secondary|Senior\s+Secondary|12th|HSC|Intermediate)\b", re.IGNORECASE), "Higher Secondary (12th)"),
    (re.compile(r"\b(?:Secondary\s+Education|10th|SSC|Matriculation)\b", re.IGNORECASE), "Secondary (10th)"),
    (re.compile(r"\b(?:Diploma|Associate\s+Degree)\b", re.IGNORECASE), "Diploma"),
]

JOB_TITLE_TERMS = (
    "software engineer", "senior software engineer", "junior software engineer",
    "software developer", "full stack developer", "fullstack developer", "full-stack developer",
    "frontend developer", "front-end developer", "backend developer", "back-end developer",
    "web developer", "mobile developer", "app developer", "data scientist", "data analyst",
    "data engineer", "machine learning engineer", "ml engineer", "ai engineer",
    "devops engineer", "cloud engineer", "site reliability engineer", "qa engineer",
    "test engineer", "research assistant", "teaching assistant", "product manager",
    "project manager", "ui/ux designer", "ux designer", "business analyst",
    "consultant", "intern", "trainee", "associate", "engineer", "developer", "architect", "analyst",
)


@lru_cache(maxsize=1)
def get_spacy_nlp():
    """Load spaCy English model only when explicitly enabled and installed (saves ~64 MB RSS)."""
    if os.getenv("AUTOHIRE_ENABLE_SPACY", "false").lower() not in {"1", "true", "yes"}:
        return None
    try:
        if importlib.util.find_spec("en_core_web_sm") is None:
            return None
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def run_spacy_ner(text: str) -> Dict[str, List[Tuple[str, str]]]:
    """Run spaCy NER returning grouped entity texts (PERSON, ORG, GPE, DATE) if available."""
    nlp = get_spacy_nlp()
    entities: Dict[str, List[Tuple[str, str]]] = {"PERSON": [], "ORG": [], "GPE": [], "DATE": []}
    if not nlp or not text:
        return entities
    try:
        doc = nlp(text[:12000])
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append((ent.text.strip(), ent.sent.text.strip()))
    except Exception:
        pass
    return entities


def _neighbor_context(lines: List[DocumentLine], idx: int, window: int = 1) -> str:
    start = max(0, idx - window)
    end = min(len(lines), idx + window + 1)
    return " ".join(lines[i].text for i in range(start, end))


def _section_has_contact_support(section_lines: List[DocumentLine]) -> bool:
    combined = "\n".join(ln.text for ln in section_lines)
    return bool(
        EMAIL_REGEX.search(combined)
        or PHONE_REGEX.search(combined)
        or "linkedin.com" in combined.lower()
        or "github.com" in combined.lower()
    )


def _extract_name_from_line_segment(
    line_text: str, spacy_gpes: Optional[Set[str]] = None
) -> Optional[str]:
    """Extract candidate-style name phrase from a header or pipe-delimited line."""
    # Split pipe/bullet-separated header items (e.g. "GOWTHAM KUMAR M | Bangalore | ...")
    segments = [seg.strip() for seg in re.split(r"\s*\|\s*|\s+•\s+|\s{3,}", line_text) if seg.strip()]
    location_words = {
        "india", "usa", "uk", "canada", "germany", "australia", "singapore",
        "bangalore", "bengaluru", "chennai", "hyderabad", "mumbai", "delhi", "new delhi",
        "pune", "kolkata", "noida", "gurgaon", "gurugram", "coimbatore", "madurai",
        "tiruppur", "tirupur", "salem", "erode", "trichy", "tiruchirappalli", "vellore", "kochi",
        "jaipur", "ahmedabad", "surat", "lucknow", "indore", "bhopal", "chandigarh",
        "new york", "san francisco", "seattle", "austin", "boston", "chicago", "london",
        "toronto", "california", "texas", "karnataka", "tamil nadu", "maharashtra",
        "telangana", "kerala", "remote", "street", "road", "nagar", "avenue", "lane",
    }
    gpe_set = spacy_gpes or set()
    for seg in segments[:3]:
        seg_low = seg.lower().strip()
        # Skip segments that are emails, URLs, phones, or contact labels
        if (
            "@" in seg
            or any(ch.isdigit() for ch in seg)
            or EMAIL_REGEX.search(seg)
            or URL_REGEX.search(seg)
            or re.search(r"\.(?:com|io|org|net|edu|gov|in|co|ai|dev)\b", seg_low)
            or re.match(r"^(?:email|e-mail|phone|mobile|tel|dob|date\s+of\s+birth|github|linkedin|location|address)\s*[:\-]", seg_low)
        ):
            continue
        # Skip "City, State/Country" lines (e.g., "Chennai, India", "Austin, TX")
        if "," in seg and re.match(r"^[A-Za-z\s.'-]+,\s*[A-Za-z\s.'-]+$", seg):
            continue
        if seg_low in gpe_set or any(re.search(rf"\b{re.escape(loc)}\b", seg_low) for loc in location_words):
            continue
        cand = clean_person_name_candidate(seg)
        if cand.lower() in gpe_set:
            continue
        ok, _ = is_plausible_candidate_name(cand)
        if ok:
            return cand
    return None


def extract_candidate_name_contextual(
    doc: DocumentStructure, ner_entities: Dict[str, List[Tuple[str, str]]]
) -> Tuple[ExtractedField, List[ExcludedEntity]]:
    """Context-aware candidate name extraction respecting strict ownership and exclusions."""
    excluded: List[ExcludedEntity] = []
    if not doc.allow_autofill:
        # Still inspect salutations/non-candidate entities for transparent reporting
        for ln in doc.lines[:15]:
            if ln.block_type == "salutation" or NON_CANDIDATE_PERSON_CUES.search(ln.text):
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_name",
                        value=ln.text[:80],
                        reason="Salutation or non-candidate person reference in non-resume document",
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
        return (
            ExtractedField(
                value=None,
                field_category="candidate_name",
                evidence=f"Automatic name extraction disabled for document type '{doc.document_type}'.",
                source_section=None,
                confidence=0.0,
                confidence_level="missing",
                status="blocked_non_resume",
                auto_prefill=False,
            ),
            excluded,
        )

    spacy_persons = {ent_text.lower() for ent_text, _ in ner_entities.get("PERSON", [])}
    spacy_gpes = {ent_text.lower() for ent_text, _ in ner_entities.get("GPE", [])}

    # Log excluded non-candidate names (salutations, recruiters, references, faculty, managers)
    seen_excluded: Set[str] = set()
    for idx, ln in enumerate(doc.lines):
        txt = ln.text.strip()
        if ln.section_type in {"references", "salutation", "job_posting"} or ln.block_type == "salutation" or NON_CANDIDATE_PERSON_CUES.search(txt) or DISALLOWED_NAME_LABEL_RE.search(txt):
            # Capture specific person/greeting phrase to log exclusion
            m_dear = re.match(r"^(dear\s+[^,:\n]+)", txt, re.IGNORECASE)
            if m_dear:
                val = m_dear.group(1).strip()
            else:
                val = txt[:80]
            if val.lower() not in seen_excluded:
                seen_excluded.add(val.lower())
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_name",
                        value=val,
                        reason="Excluded greeting, recruiter, interviewer, faculty, or reference person",
                        source_section=ln.section_name,
                        evidence=txt,
                    )
                )

    candidates: List[FieldCandidate] = []
    seen_cand_lower: Set[str] = set()

    def add_candidate(val: str, section_name: str, evidence: str, strength: str, priority: int, checks: List[str]) -> None:
        key = val.lower()
        if key in seen_cand_lower:
            return
        seen_cand_lower.add(key)
        conf_lvl, conf_score = confidence_from_rubric(True, strength)
        candidates.append(
            FieldCandidate(
                value=val,
                field_category="candidate_name",
                source_section=section_name,
                evidence=evidence,
                confidence=conf_score,
                confidence_level=conf_lvl,
                status="verified" if conf_lvl == "high" else "needs_verification",
                validation_checks=checks + [f"priority:{priority}"],
            )
        )

    # Priority 1: Explicit Candidate Name Label in Header or Contact Information
    for idx, ln in enumerate(doc.lines):
        if ln.section_type not in {"header", "contact"}:
            continue
        txt = ln.text.strip()
        if NON_CANDIDATE_PERSON_CUES.search(txt) or DISALLOWED_NAME_LABEL_RE.search(txt):
            continue
        m = CANDIDATE_NAME_LABEL_RE.match(txt)
        if m:
            raw_val = re.split(r"\s*\|\s*|,\s*(?=[A-Za-z]+\s*:)", m.group(1).strip())[0]
            cand = clean_person_name_candidate(raw_val)
            ok, reason = is_plausible_candidate_name(cand)
            if ok:
                add_candidate(
                    cand,
                    ln.section_name,
                    f"Explicitly labeled as candidate name in {ln.section_name}: '{txt}'",
                    "strong",
                    1,
                    ["name_label:explicit", f"morphology:{reason}"],
                )

    # Priority 2 & 3: Resume Header or Contact Information block lines (non-labeled)
    if not candidates:
        header_lines = [ln for ln in doc.lines if ln.section_type == "header"]
        contact_lines = [ln for ln in doc.lines if ln.section_type == "contact"]
        header_has_contact = _section_has_contact_support(header_lines)
        contact_has_contact = _section_has_contact_support(contact_lines)

        for section_group, has_contact_support, prio in (
            (header_lines, header_has_contact, 2),
            (contact_lines, contact_has_contact, 3),
        ):
            for ln in section_group[:8]:
                txt = ln.text.strip()
                if ln.block_type in {"heading", "salutation"}:
                    continue
                if NON_CANDIDATE_PERSON_CUES.search(txt) or DISALLOWED_NAME_LABEL_RE.search(txt):
                    continue
                if EMAIL_REGEX.search(txt) and "|" not in txt:
                    continue
                if URL_REGEX.search(txt) and "|" not in txt:
                    continue
                if re.match(r"^(?:email|e-mail|phone|mobile|tel|dob|date\s+of\s+birth|github|linkedin|leetcode|location|address)\s*[:\-]", txt, re.IGNORECASE):
                    continue

                # Also treat contact section right below header as contact support
                effective_contact_support = has_contact_support or (
                    prio == 2 and any(s.section_type == "contact" and _section_has_contact_support(s.lines) for s in doc.sections)
                )

                cand = _extract_name_from_line_segment(txt, spacy_gpes=spacy_gpes)
                if cand:
                    in_spacy = cand.lower() in spacy_persons or any(w in spacy_persons for w in cand.lower().split())
                    # Strong if in header/contact with contact details nearby OR top header line supported by NER/morphology
                    strength = "strong" if (effective_contact_support or ln.line_index <= 2) else "incomplete"
                    checks = ["position:header_or_contact", f"contact_support:{effective_contact_support}"]
                    if in_spacy:
                        checks.append("spacy_ner:PERSON")
                    ev = (
                        f"Appears in {ln.section_name} alongside candidate contact details: '{txt}'"
                        if effective_contact_support
                        else f"Appears at top of {ln.section_name}: '{txt}'"
                    )
                    add_candidate(cand, ln.section_name, ev, strength, prio, checks)

    # Priority 4: Candidate Signature at the end (ONLY if no header/personal-info candidate found AND supportive signature cue exists)
    if not candidates:
        sig_lines = [ln for ln in doc.lines if ln.section_type == "signature"]
        for i, ln in enumerate(sig_lines):
            txt = ln.text.strip()
            if ln.block_type == "heading":
                continue
            if NON_CANDIDATE_PERSON_CUES.search(txt) or DISALLOWED_NAME_LABEL_RE.search(txt):
                continue
            # Handle "Signature: Arjun Mehta" or "Signed by: Arjun Mehta"
            sig_inline = re.match(r"^(?:signature|signed\s+by|candidate\s+signature)\s*[:\-]\s*(.+)$", txt, re.IGNORECASE)
            raw_cand = sig_inline.group(1).strip() if sig_inline else txt
            if re.match(r"^(?:place|date)\s*[:\-]", raw_cand, re.IGNORECASE):
                continue
            if ln.block_type == "signature_cue" and not sig_inline:
                continue
            cand = clean_person_name_candidate(raw_cand)
            ok, reason = is_plausible_candidate_name(cand)
            if ok:
                # Signature-only is medium confidence ("incomplete" header evidence -> needs user verification)
                add_candidate(
                    cand,
                    "Signature",
                    f"Appears only in closing resume signature block without header name: '{txt}'",
                    "incomplete",
                    4,
                    ["position:closing_signature", "requires_user_verification"],
                )

    if not candidates:
        return (
            ExtractedField(
                value=None,
                field_category="candidate_name",
                evidence="No verified candidate name found in resume header, contact block, or signature.",
                source_section=None,
                confidence=0.0,
                confidence_level="missing",
                status="missing",
                auto_prefill=False,
            ),
            excluded,
        )

    if len(candidates) > 1:
        # Check if multiple distinct candidate names conflict at top priority
        return (
            ExtractedField(
                value=None,
                field_category="candidate_name",
                evidence=f"Multiple ambiguous person names detected ({', '.join(c.value for c in candidates)}). User verification required.",
                source_section=candidates[0].source_section,
                confidence=0.35,
                confidence_level="low",
                status="ambiguous",
                auto_prefill=False,
                validation_checks=["ambiguity:multiple_candidate_names"],
                candidates=candidates,
            ),
            excluded,
        )

    winner = candidates[0]
    is_high = winner.confidence_level == "high"
    return (
        ExtractedField(
            value=winner.value,
            field_category="candidate_name",
            evidence=winner.evidence,
            source_section=winner.source_section,
            confidence=winner.confidence,
            confidence_level=winner.confidence_level,
            status="verified" if is_high else "needs_verification",
            auto_prefill=is_high,
            validation_checks=winner.validation_checks,
            candidates=candidates,
        ),
        excluded,
    )


def extract_candidate_email_contextual(
    doc: DocumentStructure, candidate_name: Optional[str] = None
) -> Tuple[ExtractedField, List[ExcludedEntity]]:
    """Extract emails with regex + RFC syntax validation + strict ownership disambiguation."""
    excluded: List[ExcludedEntity] = []
    if not doc.allow_autofill:
        return (
            ExtractedField(
                value=None,
                field_category="candidate_email",
                evidence=f"Automatic email extraction disabled for document type '{doc.document_type}'.",
                source_section=None,
                confidence=0.0,
                confidence_level="missing",
                status="blocked_non_resume",
                auto_prefill=False,
            ),
            excluded,
        )

    name_tokens = {
        tok.lower() for tok in re.findall(r"[A-Za-z]{3,}", candidate_name or "")
    }
    candidates: List[FieldCandidate] = []
    seen_emails: Set[str] = set()

    for idx, ln in enumerate(doc.lines):
        matches = EMAIL_REGEX.findall(ln.text)
        if not matches:
            continue
        ctx = _neighbor_context(doc.lines, idx, window=1)
        for raw_email in matches:
            valid, norm_email, checks = validate_email_syntax(raw_email)
            if not valid:
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_email",
                        value=raw_email,
                        reason="Failed RFC email syntax validation",
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue
            if norm_email in seen_emails:
                continue
            seen_emails.add(norm_email)

            is_role, role_reason = is_role_based_non_candidate_email(norm_email)
            if is_role:
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_email",
                        value=norm_email,
                        reason=role_reason,
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue

            if ln.section_type in {"references", "salutation", "job_posting"}:
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_email",
                        value=norm_email,
                        reason=f"Email located inside non-candidate section '{ln.section_name}'",
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue

            # Check line-level non-candidate ownership cues (e.g. "Recruiter: John <john@acme.com>")
            if NON_CANDIDATE_EMAIL_CUES.search(ln.text) or (
                ln.section_type not in {"header", "contact"} and NON_CANDIDATE_EMAIL_CUES.search(ctx)
            ):
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_email",
                        value=norm_email,
                        reason="Contextual ownership indicates HR, recruiter, hiring manager, company, or reference email",
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue

            local_part = norm_email.split("@", 1)[0]
            matches_name = any(tok in local_part for tok in name_tokens)
            in_primary_contact = ln.section_type in {"header", "contact"}
            explicit_personal = bool(re.search(r"\b(?:personal\s+email|candidate\s+email|email|e-mail|mail)\s*[:\-]", ln.text, re.IGNORECASE))

            if in_primary_contact or (explicit_personal and matches_name) or (ln.section_type == "signature" and matches_name):
                strength = "strong"
                ev = f"Email '{norm_email}' appears in candidate {ln.section_name}: '{ln.text}'"
            elif explicit_personal or ln.section_type == "signature":
                strength = "incomplete"
                ev = f"Email '{norm_email}' found in {ln.section_name} outside primary header: '{ln.text}'"
            else:
                # Email floating inside Experience/Projects without candidate ownership -> uncertain
                strength = "incomplete"
                ev = f"Email '{norm_email}' found in {ln.section_name} without explicit candidate header context: '{ln.text}'"

            conf_lvl, conf_score = confidence_from_rubric(True, strength)
            candidates.append(
                FieldCandidate(
                    value=norm_email,
                    field_category="candidate_email",
                    source_section=ln.section_name,
                    evidence=ev,
                    confidence=conf_score,
                    confidence_level=conf_lvl,
                    status="verified" if conf_lvl == "high" else "needs_verification",
                    validation_checks=checks + [f"section:{ln.section_type}", f"name_affinity:{matches_name}"],
                )
            )

    if not candidates:
        return (
            ExtractedField(
                value=None,
                field_category="candidate_email",
                evidence="No candidate-owned email address found.",
                source_section=None,
                confidence=0.0,
                confidence_level="missing",
                status="missing",
                auto_prefill=False,
            ),
            excluded,
        )

    if len(candidates) > 1:
        # If multiple candidate emails exist, do NOT randomly choose one — return all for user verification!
        return (
            ExtractedField(
                value=None,
                field_category="candidate_email",
                evidence=f"Multiple candidate email addresses detected ({', '.join(c.value for c in candidates)}). Select the preferred address.",
                source_section=candidates[0].source_section,
                confidence=0.45,
                confidence_level="medium",
                status="ambiguous",
                auto_prefill=False,
                validation_checks=["ambiguity:multiple_candidate_emails"],
                candidates=candidates,
            ),
            excluded,
        )

    winner = candidates[0]
    is_high = winner.confidence_level == "high"
    return (
        ExtractedField(
            value=winner.value,
            field_category="candidate_email",
            evidence=winner.evidence,
            source_section=winner.source_section,
            confidence=winner.confidence,
            confidence_level=winner.confidence_level,
            status="verified" if is_high else "needs_verification",
            auto_prefill=is_high,
            validation_checks=winner.validation_checks,
            candidates=candidates,
        ),
        excluded,
    )


def extract_candidate_phone_contextual(
    doc: DocumentStructure,
) -> Tuple[ExtractedField, List[ExcludedEntity]]:
    """Extract and validate phone numbers with country code, format, and ownership checks."""
    excluded: List[ExcludedEntity] = []
    if not doc.allow_autofill:
        return (
            ExtractedField(
                value=None,
                field_category="candidate_phone",
                evidence=f"Automatic phone extraction disabled for document type '{doc.document_type}'.",
                source_section=None,
                confidence=0.0,
                confidence_level="missing",
                status="blocked_non_resume",
                auto_prefill=False,
            ),
            excluded,
        )

    candidates: List[FieldCandidate] = []
    seen_digits: Set[str] = set()

    for idx, ln in enumerate(doc.lines):
        # Skip pure date/year-range/DOB lines
        if re.match(r"^(?:dob|date\s+of\s+birth|birth\s*date)\s*[:\-]", ln.text, re.IGNORECASE):
            continue

        matches = PHONE_REGEX.findall(ln.text)
        if not matches:
            continue

        ctx = _neighbor_context(doc.lines, idx, window=1)
        for raw_phone in matches:
            raw_phone_clean = raw_phone.strip()
            digits_only = re.sub(r"\D", "", raw_phone_clean)
            if len(digits_only) < 10:
                continue

            val_info = validate_phone_candidate(raw_phone_clean)
            if not val_info["accepted"]:
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_phone",
                        value=raw_phone_clean,
                        reason=", ".join(val_info["checks"]),
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue

            canonical_key = digits_only[-10:]
            if canonical_key in seen_digits:
                continue
            seen_digits.add(canonical_key)

            # Check non-candidate phone cues
            if ln.section_type in {"references", "salutation", "job_posting"}:
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_phone",
                        value=raw_phone_clean,
                        reason=f"Phone number located in non-candidate section '{ln.section_name}'",
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue

            if NON_CANDIDATE_PHONE_CUES.search(ln.text) or (
                ln.section_type not in {"header", "contact"} and NON_CANDIDATE_PHONE_CUES.search(ctx)
            ):
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_phone",
                        value=raw_phone_clean,
                        reason="Contextual ownership indicates company, HR, office landline, support, or reference phone",
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue

            in_primary = ln.section_type in {"header", "contact"}
            explicit_personal = bool(re.search(r"\b(?:phone|mobile|mob|cell|whatsapp|personal\s+phone|contact\s*(?:no|number)?)\s*[:\-]", ln.text, re.IGNORECASE))

            # If in Experience/Projects/Education without personal phone label, ownership is unclear -> return null / exclude
            if not in_primary and not explicit_personal and ln.section_type != "signature":
                excluded.append(
                    ExcludedEntity(
                        field_category="candidate_phone",
                        value=raw_phone_clean,
                        reason=f"Unclear ownership in section '{ln.section_name}' without candidate contact context",
                        source_section=ln.section_name,
                        evidence=ln.text,
                    )
                )
                continue

            if in_primary:
                strength = "strong"
                ev = f"Phone '{raw_phone_clean}' ({val_info['country_code'] or 'national'}) appears in candidate {ln.section_name}: '{ln.text}'"
            else:
                strength = "incomplete"
                ev = f"Phone '{raw_phone_clean}' found in {ln.section_name} outside primary header: '{ln.text}'"

            conf_lvl, conf_score = confidence_from_rubric(True, strength)
            if conf_lvl == "high" and val_info["strict_valid"]:
                conf_score = 0.98
            elif conf_lvl == "high":
                conf_score = 0.90

            candidates.append(
                FieldCandidate(
                    value=raw_phone_clean,
                    field_category="candidate_phone",
                    source_section=ln.section_name,
                    evidence=ev,
                    confidence=conf_score,
                    confidence_level=conf_lvl,
                    status="verified" if conf_lvl == "high" else "needs_verification",
                    validation_checks=val_info["checks"] + [f"section:{ln.section_type}"],
                )
            )

    if not candidates:
        return (
            ExtractedField(
                value=None,
                field_category="candidate_phone",
                evidence="No verified candidate phone number found.",
                source_section=None,
                confidence=0.0,
                confidence_level="missing",
                status="missing",
                auto_prefill=False,
            ),
            excluded,
        )

    if len(candidates) > 1:
        return (
            ExtractedField(
                value=None,
                field_category="candidate_phone",
                evidence=f"Multiple candidate phone numbers detected ({', '.join(c.value for c in candidates)}). User verification required.",
                source_section=candidates[0].source_section,
                confidence=0.45,
                confidence_level="medium",
                status="ambiguous",
                auto_prefill=False,
                validation_checks=["ambiguity:multiple_candidate_phones"],
                candidates=candidates,
            ),
            excluded,
        )

    winner = candidates[0]
    is_high = winner.confidence_level == "high"
    return (
        ExtractedField(
            value=winner.value,
            field_category="candidate_phone",
            evidence=winner.evidence,
            source_section=winner.source_section,
            confidence=winner.confidence,
            confidence_level=winner.confidence_level,
            status="verified" if is_high else "needs_verification",
            auto_prefill=is_high,
            validation_checks=winner.validation_checks,
            candidates=candidates,
        ),
        excluded,
    )


def extract_dob_location_social(
    doc: DocumentStructure, ner_entities: Dict[str, List[Tuple[str, str]]]
) -> Tuple[ExtractedField, ExtractedField, ExtractedField, ExtractedField, ExtractedField]:
    """Extract DOB, location, LinkedIn, GitHub, and optional LeetCode with provenance and verification."""
    if not doc.allow_autofill:
        blocked = lambda cat: ExtractedField(
            value=None,
            field_category=cat,
            evidence=f"Disabled for non-resume document '{doc.document_type}'.",
            confidence=0.0,
            confidence_level="missing",
            status="blocked_non_resume",
            auto_prefill=False,
        )
        return (
            blocked("date_of_birth"),
            blocked("location"),
            blocked("linkedin_profile"),
            blocked("github_profile"),
            blocked("leetcode_profile"),
        )

    # 1. DOB
    dob_field = ExtractedField(field_category="date_of_birth")
    dob_pats = [
        re.compile(r"\b(?:date\s+of\s+birth|dob|birth\s*date)\b\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4})", re.IGNORECASE),
    ]
    for ln in doc.lines:
        if ln.section_type not in {"header", "contact", "signature", "other"}:
            continue
        for pat in dob_pats:
            m = pat.search(ln.text)
            if m:
                raw_dob = m.group(1).strip()
                d_match = re.match(r"^(\d{2})/(\d{2})/(\d{4})$", raw_dob)
                std_dob = f"{d_match.group(3)}-{d_match.group(2)}-{d_match.group(1)}" if d_match else raw_dob
                dob_field = ExtractedField(
                    value=std_dob,
                    field_category="date_of_birth",
                    evidence=f"Explicitly labeled in {ln.section_name}: '{ln.text}'",
                    source_section=ln.section_name,
                    confidence=0.95,
                    confidence_level="high",
                    status="verified",
                    auto_prefill=True,
                    validation_checks=["dob:explicit_label"],
                )
                break
        if dob_field.value:
            break

    # 2. Location (Explicit Label -> City, State/Country in Header/Contact -> spaCy GPE)
    loc_field = ExtractedField(field_category="location")
    for ln in doc.lines:
        if ln.section_type not in {"header", "contact", "signature"}:
            continue
        m = re.search(r"\b(?:location|address|city|residing\s+at|based\s+in)\b\s*[:\-]\s*([^|\n]+)", ln.text, re.IGNORECASE)
        if m:
            loc_val = m.group(1).strip().rstrip(".,;")
            if 2 <= len(loc_val) <= 80:
                loc_field = ExtractedField(
                    value=loc_val,
                    field_category="location",
                    evidence=f"Labeled location in {ln.section_name}: '{ln.text}'",
                    source_section=ln.section_name,
                    confidence=0.92,
                    confidence_level="high",
                    status="verified",
                    auto_prefill=True,
                    validation_checks=["location:explicit_label"],
                )
                break

    if not loc_field.value:
        city_state_re = re.compile(
            r"^[A-Z][A-Za-z.\s]{1,28},\s*[A-Z][A-Za-z.\s]{1,32}(?:,\s*[A-Za-z.\s]{2,25})?(?:\s*[-–]\s*\d{5,6})?\.?$"
        )
        non_loc_kws = (
            "b.tech", "bachelor", "master", "diploma", "cgpa", "gpa", "engineer", "developer",
            "intern", "student", "python", "java", "react", "university", "college", "institute", "school",
        )
        for ln in doc.lines:
            if ln.section_type not in {"header", "contact"} or ln.block_type == "heading":
                continue
            segs = [s.strip() for s in re.split(r"\s*\|\s*|\s+•\s+", ln.text) if s.strip()]
            for seg in segs:
                if "@" in seg or URL_REGEX.search(seg):
                    continue
                if re.search(r"\d{5,}", seg):
                    # Allow only if looks like PIN code alongside comma
                    if "," not in seg:
                        continue
                seg_clean = seg.lstrip("•-*📍 ").strip().rstrip(".,;")
                if not seg_clean or any(k in seg_clean.lower() for k in non_loc_kws):
                    continue
                if city_state_re.match(seg_clean):
                    loc_field = ExtractedField(
                        value=seg_clean,
                        field_category="location",
                        evidence=f"Location formatted 'City, State/Country' in {ln.section_name}: '{ln.text}'",
                        source_section=ln.section_name,
                        confidence=0.90,
                        confidence_level="high",
                        status="verified",
                        auto_prefill=True,
                        validation_checks=["location:city_state_pattern", f"section:{ln.section_type}"],
                    )
                    break
            if loc_field.value:
                break

    if not loc_field.value:
        header_text = "\n".join(ln.text for ln in doc.lines if ln.section_type in {"header", "contact"})
        for gpe_text, gpe_sent in ner_entities.get("GPE", []):
            if gpe_text in header_text and 2 <= len(gpe_text) <= 45 and not any(k in gpe_text.lower() for k in ORG_OR_SCHOOL_HINTS):
                loc_field = ExtractedField(
                    value=gpe_text.rstrip(".,;"),
                    field_category="location",
                    evidence=f"Detected geographic entity '{gpe_text}' in Resume Header/Contact block.",
                    source_section="Resume Header",
                    confidence=0.70,
                    confidence_level="medium",
                    status="needs_verification",
                    auto_prefill=False,
                    validation_checks=["spacy_ner:GPE", "position:header_contact"],
                )
                break

    # Pre-merge contiguous wrapped URL lines inside Header/Contact
    merged_social_lines: List[Tuple[str, str, str]] = []  # (text, section_type, section_name)
    idx = 0
    while idx < len(doc.lines):
        ln = doc.lines[idx]
        txt = ln.text
        if (
            ln.section_type in {"header", "contact"}
            and idx + 1 < len(doc.lines)
            and doc.lines[idx + 1].section_type in {"header", "contact"}
            and re.search(r"(?:github\.com|linkedin\.com/in|leetcode\.com(?:/u)?)/$", txt.strip(), re.IGNORECASE)
            and not EMAIL_REGEX.search(doc.lines[idx + 1].text)
            and " " not in doc.lines[idx + 1].text.strip()
        ):
            txt = txt.strip() + doc.lines[idx + 1].text.strip()
            idx += 1
        merged_social_lines.append((txt, ln.section_type, ln.section_name))
        idx += 1

    # 3. LinkedIn (only candidate profile URL, never employer /company/ pages or references)
    li_field = ExtractedField(field_category="linkedin_profile")
    for txt, sec_type, sec_name in merged_social_lines:
        if sec_type in {"references", "job_posting"}:
            continue
        if NON_CANDIDATE_PERSON_CUES.search(txt):
            continue
        li_url = validate_linkedin_candidate(txt)
        if li_url:
            is_full = "linkedin.com/in/" in txt.lower()
            in_header = sec_type in {"header", "contact", "signature"}
            strength = "strong" if (is_full or in_header) else "incomplete"
            conf_lvl, conf_score = confidence_from_rubric(True, strength)
            li_field = ExtractedField(
                value=li_url,
                field_category="linkedin_profile",
                evidence=f"Personal LinkedIn profile in {sec_name}: '{txt}'",
                source_section=sec_name,
                confidence=conf_score,
                confidence_level=conf_lvl,
                status="verified" if conf_lvl == "high" else "needs_verification",
                auto_prefill=(conf_lvl == "high"),
                validation_checks=["url:linkedin_in_profile"],
            )
            break

    # 4. GitHub (prefer header/contact; exclude project repo URLs unless labeled or in header/contact)
    gh_field = ExtractedField(field_category="github_profile")
    for txt, sec_type, sec_name in merged_social_lines:
        if sec_type in {"references", "job_posting"}:
            continue
        if NON_CANDIDATE_PERSON_CUES.search(txt):
            continue
        if sec_type in {"header", "contact"} or re.search(r"\bgithub\b\s*[:\-]", txt, re.IGNORECASE):
            gh_url = validate_github_candidate(txt)
            if gh_url:
                in_header = sec_type in {"header", "contact"}
                is_full = "github.com/" in txt.lower()
                strength = "strong" if (in_header or is_full) else "incomplete"
                conf_lvl, conf_score = confidence_from_rubric(True, strength)
                gh_field = ExtractedField(
                    value=gh_url,
                    field_category="github_profile",
                    evidence=f"GitHub profile in {sec_name}: '{txt}'",
                    source_section=sec_name,
                    confidence=conf_score,
                    confidence_level=conf_lvl,
                    status="verified" if conf_lvl == "high" else "needs_verification",
                    auto_prefill=(conf_lvl == "high"),
                    validation_checks=["url:github_profile"],
                )
                break

    # 5. LeetCode (optional — extracted ONLY when explicitly present in resume)
    lc_field = ExtractedField(field_category="leetcode_profile")
    for txt, sec_type, sec_name in merged_social_lines:
        if sec_type in {"references", "job_posting"}:
            continue
        if NON_CANDIDATE_PERSON_CUES.search(txt):
            continue
        if sec_type in {"header", "contact", "achievements"} or "leetcode.com" in txt.lower() or re.search(r"\bleetcode\b\s*[:\-]", txt, re.IGNORECASE):
            lc_url = validate_leetcode_candidate(txt)
            if lc_url:
                in_header = sec_type in {"header", "contact"}
                is_full = "leetcode.com/" in txt.lower()
                strength = "strong" if (in_header or is_full) else "incomplete"
                conf_lvl, conf_score = confidence_from_rubric(True, strength)
                lc_field = ExtractedField(
                    value=lc_url,
                    field_category="leetcode_profile",
                    evidence=f"LeetCode profile in {sec_name}: '{txt}'",
                    source_section=sec_name,
                    confidence=conf_score,
                    confidence_level=conf_lvl,
                    status="verified" if conf_lvl == "high" else "needs_verification",
                    auto_prefill=(conf_lvl == "high"),
                    validation_checks=["url:leetcode_profile"],
                )
                break

    return dob_field, loc_field, li_field, gh_field, lc_field


def _parse_degree_and_department(text: str) -> Tuple[Optional[str], Optional[str]]:
    degree: Optional[str] = None
    for pat, label in DEGREE_PATTERNS:
        m = pat.search(text)
        if m:
            degree = m.group(0).strip() if label not in {"Higher Secondary (12th)", "Secondary (10th)"} else label
            break

    department: Optional[str] = None
    dept_match = re.search(
        r"(?:\bin\b|\bspecialization\b\s*[:\-]?|\bbranch\b\s*[:\-]?|\(|\-)\s*([A-Za-z &/,]{3,65}?)(?:\)|,|\||$|\b(?:at|from|with|cgpa|gpa|20\d{2}|19\d{2})\b)",
        text,
        re.IGNORECASE,
    )
    if dept_match:
        cand_dept = dept_match.group(1).strip(" ,-|()")
        if cand_dept and not any(k in cand_dept.lower() for k in EDU_INSTITUTION_KWS) and len(cand_dept.split()) <= 8:
            if any(kw in cand_dept.lower() for kw in ("computer", "science", "engineering", "technology", "intelligence", "data", "information", "electronics", "electrical", "mechanical", "civil", "commerce", "business", "finance", "arts", "design", "medical", "biology", "physics", "chemistry", "math")):
                department = cand_dept
    return degree, department


def _extract_institution_from_text(text: str) -> Optional[str]:
    # Split pipe/comma/dash parts and pick the segment containing an institution keyword
    segments = [s.strip() for s in re.split(r"\s*\|\s*|,\s*|\s+-\s+|\s+at\s+|\s+from\s+", text) if s.strip()]
    for seg in segments:
        seg_lower = seg.lower()
        if any(re.search(rf"\b{re.escape(kw)}\b", seg_lower) for kw in EDU_INSTITUTION_KWS):
            # Strip trailing year/CGPA from institution string
            cleaned = re.sub(r"\b(?:20\d{2}|19\d{2})\b.*$", "", seg).strip(" ,-|().")
            if cleaned:
                return cleaned
    return None


def extract_education_contextual(doc: DocumentStructure) -> List[EducationEntry]:
    """Extract structured education entries strictly from Education context (never as employers)."""
    if not doc.allow_autofill:
        return []

    edu_sections = [s for s in doc.sections if s.section_type == "education"]
    entries: List[EducationEntry] = []

    for sec in edu_sections:
        content_lines = [ln for ln in sec.lines if ln.block_type != "heading"]
        if not content_lines and len(sec.lines) == 1 and ":" in sec.lines[0].text:
            # Inline education line like "Education: B.Tech CSE, IIT Madras, 2025"
            inline_body = sec.lines[0].text.split(":", 1)[1].strip()
            if inline_body:
                content_lines = [
                    DocumentLine(
                        line_index=sec.lines[0].line_index,
                        text=inline_body,
                        raw_text=inline_body,
                        block_type="paragraph",
                        section_type="education",
                        section_name="Education",
                    )
                ]

        # Group multi-line education blocks (e.g. Degree line followed by Institution/Year/CGPA line)
        blocks: List[List[DocumentLine]] = []
        current_blk: List[DocumentLine] = []
        for ln in content_lines:
            txt = ln.text.strip()
            has_deg, _ = _parse_degree_and_department(txt)
            starts_new = bool(has_deg or ln.block_type == "bullet")
            if starts_new and current_blk:
                # Only split if current block already has a degree or institution
                cur_joined = " ".join(x.text for x in current_blk)
                cur_deg, _ = _parse_degree_and_department(cur_joined)
                cur_inst = _extract_institution_from_text(cur_joined)
                if cur_deg or cur_inst:
                    blocks.append(current_blk)
                    current_blk = [ln]
                    continue
            current_blk.append(ln)
        if current_blk:
            blocks.append(current_blk)

        for blk in blocks:
            combined = " | ".join(ln.text.lstrip("•-* ").strip() for ln in blk)
            combined = re.sub(r"\s*[-–]\s*\|\s*", " - ", combined)
            combined = re.sub(r"\s+\bin\s*\|\s*", " in ", combined, flags=re.IGNORECASE)
            degree, department = _parse_degree_and_department(combined)
            institution = _extract_institution_from_text(combined)
            yr_match = re.findall(r"\b((?:19|20)\d{2}(?:\s*[-–]\s*(?:(?:19|20)\d{2}|present|expected))?)\b", combined, re.IGNORECASE)
            grad_year = yr_match[-1].strip() if yr_match else None
            cgpa_match = re.search(
                r"\b(?:cgpa|gpa|percentage|score)\s*(?::|-|\|)?\s*(\d{1,3}(?:\.\d{1,2})?(?:\s*/\s*(?:10|4(?:\.0)?)|%)?)",
                combined,
                re.IGNORECASE,
            ) or re.search(
                r"\b(\d{1,2}(?:\.\d{1,2})?(?:\s*/\s*(?:10|4(?:\.0)?))?)\s*(?:cgpa|gpa)\b",
                combined,
                re.IGNORECASE,
            )
            cgpa = cgpa_match.group(1).strip() if cgpa_match else None
            if not cgpa:
                pct_m = re.search(r"\b(\d{2}(?:\.\d{1,2})?%)\b", combined)
                if pct_m:
                    cgpa = pct_m.group(1)

            if degree or institution or cgpa:
                has_both = bool(degree and institution)
                conf_lvl, conf_score = confidence_from_rubric(True, "strong" if has_both else "incomplete")
                entries.append(
                    EducationEntry(
                        degree=degree,
                        department=department,
                        institution=institution,
                        graduation_year=grad_year,
                        cgpa=cgpa,
                        raw_text=combined,
                        source_section=sec.section_name,
                        evidence=f"Extracted from {sec.section_name} section: '{combined[:180]}'",
                        confidence=conf_score,
                        confidence_level=conf_lvl,
                        status="verified" if has_both else "needs_verification",
                    )
                )

    return entries


def _is_institution_only(org: Optional[str]) -> bool:
    if not org:
        return False
    lower = org.lower()
    return any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in EDU_INSTITUTION_KWS) and not any(
        re.search(rf"\b{re.escape(ch)}\b", lower) for ch in COMPANY_HINTS
    )


def extract_experience_contextual(
    doc: DocumentStructure,
    ner_entities: Dict[str, List[Tuple[str, str]]],
    education_institutions: Set[str],
) -> List[ExperienceEntry]:
    """Extract structured work/internship experience, never confusing colleges with employers."""
    if not doc.allow_autofill:
        return []

    exp_sections = [s for s in doc.sections if s.section_type == "experience"]
    spacy_orgs = [org for org, _ in ner_entities.get("ORG", [])]
    entries: List[ExperienceEntry] = []

    date_range_re = re.compile(
        r"\b(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|(?:19|20)\d{2})\s*(?:-|–|to)\s*(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|(?:19|20)\d{2}|present|current|ongoing)\b",
        re.IGNORECASE,
    )

    for sec in exp_sections:
        content_lines = [ln for ln in sec.lines if ln.block_type != "heading"]
        if not content_lines and len(sec.lines) == 1 and ":" in sec.lines[0].text:
            inline = sec.lines[0].text.split(":", 1)[1].strip()
            if inline:
                content_lines = [
                    DocumentLine(
                        line_index=sec.lines[0].line_index,
                        text=inline,
                        raw_text=inline,
                        block_type="paragraph",
                        section_type="experience",
                        section_name=sec.section_name,
                    )
                ]

        # Segment experience roles by header lines (title/company/dates) followed by bullet responsibilities
        role_blocks: List[List[DocumentLine]] = []
        cur_blk: List[DocumentLine] = []
        for ln in content_lines:
            txt = ln.text.strip()
            has_date = bool(date_range_re.search(txt))
            has_title = any(re.search(rf"\b{re.escape(jt)}\b", txt.lower()) for jt in JOB_TITLE_TERMS)
            is_role_header = ln.block_type != "bullet" and (has_date or has_title or "|" in txt or " at " in txt.lower())
            if is_role_header and cur_blk and any(x.block_type == "bullet" for x in cur_blk):
                role_blocks.append(cur_blk)
                cur_blk = [ln]
            elif is_role_header and cur_blk and has_date and len(cur_blk) >= 1 and date_range_re.search(cur_blk[0].text):
                role_blocks.append(cur_blk)
                cur_blk = [ln]
            else:
                cur_blk.append(ln)
        if cur_blk:
            role_blocks.append(cur_blk)

        for blk in role_blocks:
            header_lines = [ln for ln in blk if ln.block_type != "bullet"]
            bullets = [ln.text.lstrip("•-* ").strip() for ln in blk if ln.block_type == "bullet" and ln.text.lstrip("•-* ").strip()]
            header_text = " | ".join(ln.text for ln in header_lines) if header_lines else blk[0].text

            # Reject if this block actually describes a degree/education entry
            deg_check, _ = _parse_degree_and_department(header_text)
            if deg_check and _is_institution_only(header_text) and not any(
                k in header_text.lower() for k in ("intern", "assistant", "engineer", "developer", "analyst", "instructor", "lecturer")
            ):
                continue

            period_m = date_range_re.search(header_text)
            period = period_m.group(0).strip() if period_m else None
            header_no_date = date_range_re.sub("", header_text)
            header_no_date = re.sub(r"\(\s*\)|\[\s*\]", "", header_no_date).strip(" |,-–")

            job_title: Optional[str] = None
            organization: Optional[str] = None

            # Patterns: "Software Engineer at Acme Corp", "Acme Corp - Software Engineer", "Software Engineer | Acme Corp"
            at_m = re.match(r"^(.+?)\s+(?:at|@)\s+(.+)$", header_no_date, re.IGNORECASE)
            if at_m:
                job_title = at_m.group(1).strip(" ,|-")
                organization = at_m.group(2).strip(" ,|-")
            else:
                parts = [p.strip() for p in re.split(r"\s*\|\s*|\s+-\s+|\s+–\s+|,\s+", header_no_date) if p.strip()]
                for p in parts:
                    p_low = p.lower()
                    is_title = any(re.search(rf"\b{re.escape(jt)}\b", p_low) for jt in JOB_TITLE_TERMS)
                    is_edu_only = _is_institution_only(p) or p_low in education_institutions
                    if is_title and not job_title:
                        job_title = p
                    elif not is_edu_only and not organization:
                        organization = p
                if not organization:
                    for org in spacy_orgs:
                        if org in header_no_date and not _is_institution_only(org) and org.lower() not in education_institutions:
                            organization = org
                            break

            # Ensure educational institution isn't treated as employer unless explicit academic job role exists
            if organization and _is_institution_only(organization):
                if not (job_title and any(k in job_title.lower() for k in ("assistant", "instructor", "professor", "lecturer", "researcher", "intern"))):
                    organization = None

            if job_title or organization:
                strong_ctx = bool(job_title and organization)
                conf_lvl, conf_score = confidence_from_rubric(True, "strong" if strong_ctx else "incomplete")
                entries.append(
                    ExperienceEntry(
                        organization=organization,
                        job_title=job_title,
                        employment_period=period,
                        responsibilities=bullets[:8],
                        raw_text=" ".join(ln.text for ln in blk)[:400],
                        source_section=sec.section_name,
                        evidence=f"Extracted from {sec.section_name}: '{header_text[:160]}'",
                        confidence=conf_score,
                        confidence_level=conf_lvl,
                        status="verified" if strong_ctx else "needs_verification",
                    )
                )

    return entries


def extract_skills_contextual(doc: DocumentStructure) -> Tuple[List[SkillEntry], List[ExcludedEntity]]:
    """Extract verified technical skills only from valid skills/project/experience context."""
    excluded: List[ExcludedEntity] = []
    if not doc.allow_autofill:
        return [], excluded

    skills_out: List[SkillEntry] = []
    seen_skills: Set[str] = set()

    # Sort taxonomy keys longest-first so multi-word skills like "machine learning", "power bi", "node.js" match first
    sorted_keys = sorted(SKILL_TAXONOMY.keys(), key=len, reverse=True)

    relevant_sections = {"skills", "projects", "experience", "summary", "certifications", "header"}
    for ln in doc.lines:
        if ln.section_type not in relevant_sections:
            continue
        if ln.section_type == "header" and ln.block_type == "contact_line" and "@" in ln.text:
            continue
        txt = ln.text
        txt_lower = txt.lower()

        for key in sorted_keys:
            canon_name, category = SKILL_TAXONOMY[key]
            if canon_name.lower() in seen_skills:
                continue
            # Use safe boundary matching supporting C++, C#, Node.js, UI/UX
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", re.IGNORECASE)
            if not pat.search(txt_lower):
                continue

            if validate_skill_in_context(key, txt, ln.section_type):
                seen_skills.add(canon_name.lower())
                strength = "strong" if ln.section_type in {"skills", "projects", "experience"} else "incomplete"
                conf_lvl, conf_score = confidence_from_rubric(True, strength)
                skills_out.append(
                    SkillEntry(
                        name=canon_name,
                        category=category,
                        source_section=ln.section_name,
                        evidence=f"Found in {ln.section_name}: '{txt[:150]}'",
                        confidence=conf_score,
                        confidence_level=conf_lvl,
                        status="verified" if conf_lvl == "high" else "needs_verification",
                    )
                )
            else:
                excluded.append(
                    ExcludedEntity(
                        field_category="skills",
                        value=canon_name,
                        reason="Appeared as ordinary English word without technical context",
                        source_section=ln.section_name,
                        evidence=txt[:140],
                    )
                )

    return skills_out, excluded


def extract_projects_contextual(
    doc: DocumentStructure,
    known_orgs: Set[str],
    known_institutions: Set[str],
) -> List[ProjectEntry]:
    """Extract structured projects from Projects section, never classifying companies or colleges as projects."""
    if not doc.allow_autofill:
        return []

    proj_sections = [s for s in doc.sections if s.section_type == "projects"]
    projects: List[ProjectEntry] = []

    for sec in proj_sections:
        content_lines = [ln for ln in sec.lines if ln.block_type != "heading"]
        if not content_lines and len(sec.lines) == 1 and ":" in sec.lines[0].text:
            inline = sec.lines[0].text.split(":", 1)[1].strip()
            if inline:
                content_lines = [
                    DocumentLine(
                        line_index=sec.lines[0].line_index,
                        text=inline,
                        raw_text=inline,
                        block_type="bullet",
                        section_type="projects",
                        section_name=sec.section_name,
                    )
                ]

        # Group project title + its description/bullets without falsely splitting wrapped prose
        action_verb_start = re.compile(
            r"^(?:built|developed|designed|implemented|engineered|created|architected|integrated|deployed|automated|optimized|reduced|increased|managed|led|trained|evaluated|utilized|used|enabled|powered|provides|uses)\b",
            re.IGNORECASE,
        )
        proj_font_sizes = sorted(ln.font_size for ln in content_lines if getattr(ln, "font_size", 0.0) > 0)
        body_font = proj_font_sizes[len(proj_font_sizes) // 2] if proj_font_sizes else 0.0
        proj_blocks: List[List[DocumentLine]] = []
        cur: List[DocumentLine] = []
        prev_ended_sentence = True
        for ln in content_lines:
            txt = ln.text.strip()
            stripped = txt.lstrip("•-*0123456789.) ").strip()
            words_list = stripped.split()
            starts_lower = bool(stripped and stripped[0].islower())
            starts_with_action = bool(action_verb_start.match(stripped)) and ":" not in stripped.split("http")[0]
            is_sub_meta = bool(re.match(r"^(?:tech(?:\s*stack)?|technologies|tools|stack|github|demo|link|url|description)\s*[:\-]", stripped, re.IGNORECASE))
            is_heading_styled = bool(getattr(ln, "is_bold", False) or (body_font > 0 and getattr(ln, "font_size", 0.0) > body_font + 0.5))
            cap_words = sum(1 for w in words_list if w and w[0].isupper())
            looks_like_standalone_title = (
                ln.block_type != "bullet"
                and not starts_lower
                and not stripped.endswith(".")
                and 2 <= len(words_list) <= 8
                and cap_words >= max(2, int(0.6 * len(words_list)))
                and (prev_ended_sentence or is_heading_styled)
            )
            is_title_like = (
                not is_sub_meta
                and not starts_with_action
                and (
                    ":" in stripped.split("http")[0]
                    or " | " in stripped
                    or " - " in stripped[:60]
                    or bool(re.match(r"^(?:\d+[.)]|•|-)\s+[A-Z0-9][^.]{2,70}(?::|\s[-–|]\s|$)", txt))
                    or looks_like_standalone_title
                    or (is_heading_styled and 1 <= len(words_list) <= 10 and not starts_lower and not stripped.endswith("."))
                )
            )

            if is_title_like and cur:
                proj_blocks.append(cur)
                cur = [ln]
            else:
                cur.append(ln)
            prev_ended_sentence = stripped.endswith((".", "!", ")")) or ln.block_type == "bullet"
        if cur:
            proj_blocks.append(cur)

        for blk in proj_blocks:
            first_raw = blk[0].text.lstrip("•-*0123456789.) ").strip()
            # Split "Project Title: description..." or "Project Title | Tech Stack"
            title = first_raw
            desc_parts: List[str] = []

            if ":" in first_raw and not first_raw.lower().startswith(("http:", "https:")):
                left, right = first_raw.split(":", 1)
                if 2 <= len(left.strip()) <= 80:
                    title = left.strip()
                    if right.strip():
                        desc_parts.append(right.strip())
            elif " | " in first_raw:
                parts = [p.strip() for p in first_raw.split("|") if p.strip()]
                title = parts[0]
                if len(parts) > 1:
                    desc_parts.extend(parts[1:])
            elif " - " in first_raw:
                left, right = first_raw.split(" - ", 1)
                if 2 <= len(left.strip()) <= 70:
                    title = left.strip()
                    if right.strip():
                        desc_parts.append(right.strip())

            for ln in blk[1:]:
                desc_parts.append(ln.text.lstrip("•-* ").strip())

            title_clean = re.sub(r"\s*\(https?://[^)]+\)", "", title).strip(" .:-")
            title_low = title_clean.lower()

            # Guard: Never classify a company or college or empty phrase as a project
            if not title_clean or len(title_clean) < 2:
                continue
            if title_low in known_orgs or title_low in known_institutions or _is_institution_only(title_clean):
                continue

            full_block_text = " ".join([first_raw] + desc_parts)
            url_m = re.search(r"https?://[^\s,;)>\]\"']+", full_block_text)
            proj_url = url_m.group(0).rstrip(".,)") if url_m else None

            tech_stack: List[str] = []
            seen_t: Set[str] = set()
            for key in sorted(SKILL_TAXONOMY.keys(), key=len, reverse=True):
                canon, _ = SKILL_TAXONOMY[key]
                if canon.lower() in seen_t:
                    continue
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", full_block_text, re.IGNORECASE):
                    if validate_skill_in_context(key, full_block_text, "projects"):
                        seen_t.add(canon.lower())
                        tech_stack.append(canon)

            description = " ".join(desc_parts).strip()
            conf_lvl, conf_score = confidence_from_rubric(True, "strong" if (description or tech_stack) else "incomplete")
            projects.append(
                ProjectEntry(
                    title=title_clean,
                    description=description[:400],
                    tech_stack=tech_stack[:12],
                    url=proj_url,
                    source_section=sec.section_name,
                    evidence=f"Extracted from {sec.section_name}: '{first_raw[:150]}'",
                    confidence=conf_score,
                    confidence_level=conf_lvl,
                    status="verified" if conf_lvl == "high" else "needs_verification",
                )
            )

    return projects


def extract_certifications_contextual(doc: DocumentStructure) -> List[CertificationEntry]:
    """Extract structured certifications from Certifications section or explicit certification lines."""
    if not doc.allow_autofill:
        return []

    certs: List[CertificationEntry] = []
    seen: Set[str] = set()
    cert_sections = [s for s in doc.sections if s.section_type == "certifications"]

    for sec in cert_sections:
        for ln in sec.lines:
            if ln.block_type == "heading" and ":" not in ln.text:
                continue
            txt = ln.text.split(":", 1)[1].strip() if ln.block_type == "heading" and ":" in ln.text else ln.text
            for item in re.split(r"\s*\|\s*|\n", txt):
                clean = item.lstrip("•-* ").strip()
                if not clean or len(clean) < 3 or clean.lower() in seen:
                    continue
                seen.add(clean.lower())
                yr_m = re.search(r"\b((?:19|20)\d{2})\b", clean)
                issuer_m = re.search(r"\b(?:by|from)\s+([A-Za-z0-9 &.-]{2,40})", clean, re.IGNORECASE)
                certs.append(
                    CertificationEntry(
                        name=clean,
                        issuer=issuer_m.group(1).strip() if issuer_m else None,
                        year=yr_m.group(1) if yr_m else None,
                        source_section=sec.section_name,
                        evidence=f"Listed in {sec.section_name}: '{clean[:140]}'",
                        confidence=0.92,
                        confidence_level="high",
                        status="verified",
                    )
                )

    return certs


def extract_additional_sections_contextual(doc: DocumentStructure) -> Dict[str, List[str]]:
    """Extract Soft Skills, Achievements, Languages, and Hobbies/Interests from dedicated resume sections."""
    out: Dict[str, List[str]] = {
        "soft_skills": [],
        "achievements": [],
        "languages": [],
        "interests": [],
    }
    if not doc.allow_autofill:
        return out

    seen: Dict[str, Set[str]] = {k: set() for k in out}

    for sec in doc.sections:
        if sec.section_type not in out:
            continue
        split_on_commas = sec.section_type in {"soft_skills", "languages", "interests"}
        for ln in sec.lines:
            if ln.block_type == "heading" and ":" not in ln.text:
                continue
            txt = ln.text.split(":", 1)[1].strip() if ln.block_type == "heading" and ":" in ln.text else ln.text
            sep_pat = r"\s*[,|/•]\s*|\n" if split_on_commas else r"\s*\|\s*|\n"
            for part in re.split(sep_pat, txt):
                clean = part.lstrip("•-*0123456789.) ").strip().rstrip(".")
                if not clean or len(clean) < 2:
                    continue
                low = clean.lower()
                if low not in seen[sec.section_type]:
                    seen[sec.section_type].add(low)
                    out[sec.section_type].append(clean)

    return {k: v[:15] for k, v in out.items()}
