"""Stage 1: Layout-aware document text extraction, structural segmentation, and document type classification."""

import io
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .schemas import DocumentType


@dataclass
class DocumentLine:
    """Single non-empty line in reading order with structural annotations."""

    line_index: int
    text: str
    raw_text: str
    block_type: str  # heading, salutation, signature_cue, bullet, table_row, contact_line, paragraph
    section_type: str  # header, contact, summary, education, experience, projects, skills, certifications, references, signature, salutation, job_posting, achievements, other
    section_name: str


@dataclass
class DocumentSection:
    """Contiguous section block preserving section boundaries and lines."""

    section_type: str
    section_name: str
    heading_text: str
    start_line: int
    end_line: int
    lines: List[DocumentLine] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


@dataclass
class DocumentStructure:
    """Complete structured representation of an extracted document."""

    raw_text: str
    normalized_text: str
    lines: List[DocumentLine]
    sections: List[DocumentSection]
    tables: List[List[List[str]]]
    has_signature_block: bool
    has_salutation: bool
    has_tables: bool
    bullet_count: int
    document_type: DocumentType
    allow_autofill: bool
    document_type_confidence: float
    document_type_evidence: str
    classification_signals: Dict[str, Any]


SECTION_HEADING_RULES: List[Tuple[str, str, re.Pattern]] = [
    (
        "contact",
        "Contact Information",
        re.compile(
            r"^(?:personal\s+details|personal\s+information|personal\s+profile|contact\s+information|contact\s+details|contact\s+info|contact|candidate\s+details|applicant\s+details)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "summary",
        "Summary / Objective",
        re.compile(
            r"^(?:career\s+objective|objective|professional\s+summary|profile\s+summary|executive\s+summary|summary|about\s+me|personal\s+statement|career\s+profile)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        "Education",
        re.compile(
            r"^(?:education|educational\s+qualifications?|academic\s+qualifications?|academic\s+background|academic\s+history|academic\s+profile|qualifications?)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "experience",
        "Work Experience",
        re.compile(
            r"^(?:work\s+experience|professional\s+experience|employment\s+history|work\s+history|career\s+history|experience|internships?|internship\s+experience|industrial\s+training|teaching\s+experience|research\s+experience)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "projects",
        "Projects",
        re.compile(
            r"^(?:projects|key\s+projects|academic\s+projects|personal\s+projects|featured\s+projects|major\s+projects|mini\s+projects|capstone\s+projects|technical\s+projects|selected\s+projects)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "skills",
        "Technical Skills",
        re.compile(
            r"^(?:technical\s+skills|skills|core\s+competencies|key\s+skills|skills\s*&?\s*tools|tools\s*&?\s*technologies|tech\s+stack|technologies|programming\s+skills|areas\s+of\s+expertise|skills\s+and\s+expertise)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "certifications",
        "Certifications",
        re.compile(
            r"^(?:certifications?|certificates?|licenses?\s*(?:&|and)?\s*certifications?|courses?\s*(?:&|and)?\s*certifications?|professional\s+certifications?)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "references",
        "References",
        re.compile(
            r"^(?:references?|referees?|academic\s+references?|professional\s+references?)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "job_posting",
        "Job Application / Posting",
        re.compile(
            r"^(?:job\s+description|role\s+overview|position\s+details|minimum\s+qualifications|preferred\s+qualifications|recruiter\s+contact|hiring\s+contact|application\s+details|interviewer\s+notes)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "achievements",
        "Achievements & Publications",
        re.compile(
            r"^(?:achievements?|awards?\s*(?:&|and)?\s*honors?|honors?|publications?|conferences?|grants?|research\s+interests?|extracurricular\s+activities|activities|languages|hobbies\s*(?:/|&)?\s*interests|soft\s+skills)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "signature",
        "Signature",
        re.compile(
            r"^(?:declaration|self[- ]declaration|signature)\s*:?$",
            re.IGNORECASE,
        ),
    ),
]

INLINE_HEADING_PREFIXES: List[Tuple[str, str, re.Pattern]] = [
    ("summary", "Summary / Objective", re.compile(r"^(?:career\s+objective|objective|professional\s+summary|profile\s+summary|summary)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("skills", "Technical Skills", re.compile(r"^(?:technical\s+skills|skills|core\s+competencies|tech\s+stack)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("education", "Education", re.compile(r"^(?:education|academic\s+background)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("experience", "Work Experience", re.compile(r"^(?:work\s+experience|experience|internships?)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("projects", "Projects", re.compile(r"^(?:projects|key\s+projects|academic\s+projects)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("certifications", "Certifications", re.compile(r"^(?:certifications?|certificates?)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
]

SALUTATION_RE = re.compile(
    r"^(?:dear\s+(?:hiring\s+manager|sir(?:/|\s+or\s+)madam|sir|madam|recruiter|team|talent\s+team|interviewer|hr|mr\.?|ms\.?|mrs\.?|dr\.?|prof\.?|[A-Z][a-z]+)|to\s+whom\s+it\s+may\s+concern|respected\s+(?:sir|madam|sir/madam)|attn\s*:|attention\s*:)",
    re.IGNORECASE,
)

SIGNATURE_CUE_RE = re.compile(
    r"^(?:(?:best|warm|kind|with)\s+regards?|regards|sincerely|yours\s+(?:truly|faithfully|sincerely)|thank\s+you(?:\s+for\s+your\s+(?:time|consideration))?|thanking\s+you|respectfully|signed\s+by|signature|declaration)\s*[:,]?\s*$",
    re.IGNORECASE,
)

EMAIL_HINT_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_HINT_RE = re.compile(r"(?:linkedin\.com|github\.com|gitlab\.com|https?://|www\.)", re.IGNORECASE)
PHONE_HINT_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?){2,}\d{2,5}")


def normalize_document_text(raw_text: str) -> str:
    """Repair common PDF ligatures and normalize bullets while preserving reading order and layout."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Standard Unicode ligatures
    ligatures = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
    }
    for k, v in ligatures.items():
        text = text.replace(k, v)

    # Repair broken replacement-char ligatures common in pypdf extraction
    ligature_repairs = [
        (r"arti[\s\ufffd]?cial", "Artificial"),
        (r"pro[\s\ufffd]?les", "profiles"),
        (r"pro[\s\ufffd]?le", "profile"),
        (r"certi[\s\ufffd]?cations", "Certifications"),
        (r"certi[\s\ufffd]?cation", "Certification"),
        (r"certi[\s\ufffd]?cates", "Certificates"),
        (r"certi[\s\ufffd]?cate", "Certificate"),
        (r"speci[\s\ufffd]?c", "specific"),
        (r"identi[\s\ufffd]?ed", "identified"),
        (r"quali[\s\ufffd]?ed", "qualified"),
        (r"signi[\s\ufffd]?cant", "significant"),
        (r"ef[\s\ufffd]?cient", "efficient"),
    ]
    for pat, repl in ligature_repairs:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)

    # Normalize bullets and dashes without collapsing line boundaries
    text = re.sub(r"[\uf0b7\u25cf\u2022\u25aa\u25ba\u27a2\u2023]", "• ", text)
    text = re.sub(r"[\u2013\u2014]", " - ", text)
    text = re.sub(r"[\ufffd\x00]", " ", text)

    # Collapse excessive horizontal spaces (but preserve pipes/tabs) and limit consecutive blank lines
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        if "\t" in line:
            line = " | ".join(part.strip() for part in line.split("\t") if part.strip())
        else:
            # Collapse 3+ spaces inside plain prose into separator " | " if it looks like a 2-col table row, else single space
            line = re.sub(r"[ ]{2,}", "  ", line).strip()
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _extract_pdf_page_column_aware(page) -> str:
    """Extract PDF page text preserving reading order across single or two-column layouts."""
    try:
        words = page.extract_words(keep_blank_chars=False, x_tolerance=2, y_tolerance=3) or []
    except Exception:
        words = []

    if not words or not page.width:
        return page.extract_text() or ""

    mid_x = page.width * 0.5
    left_only = [w for w in words if w["x1"] <= page.width * 0.46]
    right_only = [w for w in words if w["x0"] >= page.width * 0.52]
    crossing = [w for w in words if w["x0"] < page.width * 0.46 and w["x1"] > page.width * 0.52]

    # Detect two-column layout when both sides have substantial words and very few cross the center
    is_two_column = (
        len(left_only) >= 15
        and len(right_only) >= 15
        and len(crossing) <= max(4, int(0.08 * len(words)))
    )

    if not is_two_column:
        return page.extract_text() or ""

    # Determine Y boundary where columns begin (after full-width header)
    crossing_bottom = max((w["bottom"] for w in crossing), default=0.0)
    header_words = [w for w in words if w["top"] <= crossing_bottom + 2]
    left_body = [w for w in words if w["top"] > crossing_bottom + 2 and w["x0"] < mid_x]
    right_body = [w for w in words if w["top"] > crossing_bottom + 2 and w["x0"] >= mid_x]

    def group_lines(word_list: List[Dict[str, Any]]) -> List[str]:
        if not word_list:
            return []
        sorted_w = sorted(word_list, key=lambda w: (round(w["top"] / 3.0), w["x0"]))
        lines_out: List[str] = []
        current: List[Dict[str, Any]] = []
        current_top: Optional[float] = None
        for w in sorted_w:
            if current_top is None or abs(w["top"] - current_top) <= 4.0:
                current.append(w)
                if current_top is None:
                    current_top = w["top"]
            else:
                current.sort(key=lambda item: item["x0"])
                lines_out.append(" ".join(item["text"] for item in current))
                current = [w]
                current_top = w["top"]
        if current:
            current.sort(key=lambda item: item["x0"])
            lines_out.append(" ".join(item["text"] for item in current))
        return lines_out

    ordered_lines = group_lines(header_words) + group_lines(left_body) + group_lines(right_body)
    return "\n".join(ordered_lines)


def extract_text_and_tables_from_bytes(
    file_bytes: bytes, filename: str = "resume.txt"
) -> Tuple[str, List[List[List[str]]]]:
    """Extract text and tables from PDF, DOCX, or plain text bytes preserving reading order."""
    if not file_bytes:
        return "", []

    ext = os.path.splitext(filename or "")[1].lower()
    extracted_tables: List[List[List[str]]] = []

    if ext == ".pdf":
        # 1. Try pdfplumber for layout/column-aware extraction + tables
        try:
            import pdfplumber

            pages_text: List[str] = []
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    page_txt = _extract_pdf_page_column_aware(page)
                    if page_txt and page_txt.strip():
                        pages_text.append(page_txt.strip())
                    try:
                        tables = page.extract_tables() or []
                        for tbl in tables:
                            cleaned_tbl = [
                                [str(cell or "").strip() for cell in row]
                                for row in tbl
                                if row and any(str(c or "").strip() for c in row)
                            ]
                            if cleaned_tbl:
                                extracted_tables.append(cleaned_tbl)
                    except Exception:
                        pass
            joined = "\n\n".join(pages_text).strip()
            if joined:
                return normalize_document_text(joined), extracted_tables
        except Exception:
            pass

        # 2. Fallback to pypdf
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            joined = "\n\n".join([p for p in pages if p]).strip()
            if joined:
                return normalize_document_text(joined), extracted_tables
        except Exception:
            pass

        # 3. Last-resort printable ASCII scan for malformed PDFs
        ascii_clean = re.sub(r"[^\x20-\x7E\n\r\t]", " ", file_bytes.decode("latin1", errors="ignore"))
        return normalize_document_text(ascii_clean), extracted_tables

    if ext in {".docx"}:
        try:
            import docx
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            doc = docx.Document(io.BytesIO(file_bytes))
            parts: List[str] = []

            # Include Word header text if present (common place for candidate name/contact)
            seen_headers = set()
            for sec in doc.sections:
                for hdr_para in sec.header.paragraphs:
                    t = hdr_para.text.strip()
                    if t and t not in seen_headers:
                        seen_headers.add(t)
                        parts.append(t)

            # Iterate body children in true XML reading order
            for child in doc.element.body.iterchildren():
                if isinstance(child, CT_P):
                    para = Paragraph(child, doc)
                    t = para.text.strip()
                    if not t:
                        continue
                    # Preserve bullet list items
                    has_num = child.pPr is not None and child.pPr.numPr is not None
                    if has_num and not re.match(r"^[•\-*]", t):
                        t = f"• {t}"
                    parts.append(t)
                elif isinstance(child, CT_Tbl):
                    tbl = Table(child, doc)
                    tbl_rows: List[List[str]] = []
                    for row in tbl.rows:
                        cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                        # Deduplicate horizontally merged cells keeping order
                        dedup_cells: List[str] = []
                        for c in cells:
                            if c and (not dedup_cells or dedup_cells[-1] != c):
                                dedup_cells.append(c)
                        if dedup_cells:
                            tbl_rows.append(dedup_cells)
                            parts.append(" | ".join(dedup_cells))
                    if tbl_rows:
                        extracted_tables.append(tbl_rows)

            joined = "\n".join(parts).strip()
            if joined:
                return normalize_document_text(joined), extracted_tables
        except Exception:
            pass

    # Plain text / markdown / fallback
    for encoding in ("utf-8", "utf-16", "cp1252", "latin1"):
        try:
            decoded = file_bytes.decode(encoding)
            return normalize_document_text(decoded), extracted_tables
        except Exception:
            continue
    return normalize_document_text(file_bytes.decode("utf-8", errors="ignore")), extracted_tables


def _match_section_heading(line: str) -> Optional[Tuple[str, str]]:
    """Return (section_type, section_name) if line is a standalone section heading."""
    stripped = line.strip().strip("-=_*#|").strip()
    if not stripped or len(stripped) > 65 or len(stripped.split()) > 6:
        return None
    for sec_type, sec_name, pat in SECTION_HEADING_RULES:
        if pat.match(stripped):
            return sec_type, sec_name
    return None


def _match_inline_heading(line: str) -> Optional[Tuple[str, str, str]]:
    """Return (section_type, section_name, body_text) for inline headings like 'Skills: Python, SQL'."""
    stripped = line.strip()
    for sec_type, sec_name, pat in INLINE_HEADING_PREFIXES:
        m = pat.match(stripped)
        if m:
            return sec_type, sec_name, m.group(1).strip()
    return None


def classify_document_type(
    normalized_text: str,
    lines: List[DocumentLine],
    sections: List[DocumentSection],
    filename: str = "",
) -> Tuple[DocumentType, bool, float, str, Dict[str, Any]]:
    """Classify document as resume, cv, cover_letter, job_application, or other."""
    lower = normalized_text.lower()
    fn_lower = (filename or "").lower()
    section_types = {s.section_type for s in sections if s.lines}

    # Empty / too short check
    word_count = len(re.findall(r"\b\w+\b", normalized_text))
    if word_count < 6 or len(lines) < 2:
        return (
            "other",
            False,
            0.95,
            "Document text is too short or empty to represent a valid resume or CV.",
            {"word_count": word_count, "section_types": sorted(section_types)},
        )

    # 1. Marksheet / Transcript / Invoice / Timetable / Non-resume signals
    marksheet_kws = [
        "marksheet", "mark sheet", "grade sheet", "grade card", "statement of marks",
        "academic transcript", "grade transcript", "internal marks", "external marks",
        "subject code", "course code", "total marks", "credits earned", "controller of examinations",
        "consolidated mark sheet", "examination report", "report card", "result: pass", "result: fail",
        "end semester examination", "sgpa",
    ]
    non_resume_kws = [
        "timetable", "time table", "class schedule", "lecture schedule", "hall ticket",
        "admit card", "fee receipt", "tax invoice", "bill of supply", "syllabus copy",
        "aim of the experiment", "lab manual",
    ]
    marksheet_hits = [kw for kw in marksheet_kws if kw in lower or kw in fn_lower]
    non_resume_hits = [kw for kw in non_resume_kws if kw in lower or kw in fn_lower]
    has_work_or_proj = bool({"experience", "projects"} & section_types) or any(
        kw in lower for kw in ["work experience", "projects", "internship", "responsibilities"]
    )
    if len(marksheet_hits) >= 2 or (len(marksheet_hits) >= 1 and not has_work_or_proj) or len(non_resume_hits) >= 2:
        hit_preview = ", ".join((marksheet_hits + non_resume_hits)[:3])
        return (
            "other",
            False,
            0.95,
            f"Detected non-resume institutional/academic document markers ({hit_preview}).",
            {"marksheet_hits": marksheet_hits, "non_resume_hits": non_resume_hits},
        )

    # 2. Cover Letter detection
    has_salutation = any(line.block_type == "salutation" for line in lines[:12])
    cover_letter_phrases = [
        "i am writing to apply",
        "i am writing to express",
        "writing to apply for",
        "express my interest in",
        "express my strong interest",
        "please find attached my resume",
        "attached is my resume",
        "enclosed is my resume",
        "enclosed resume",
        "attached cv",
        "i would welcome the opportunity",
        "look forward to hearing from you",
        "thank you for your time and consideration",
        "thank you for considering my application",
        "cover letter",
    ]
    cl_phrase_hits = [p for p in cover_letter_phrases if p in lower]
    has_signoff = any(line.block_type == "signature_cue" for line in lines[-12:])
    core_resume_sections = section_types & {"education", "experience", "projects", "skills", "certifications"}

    if (has_salutation and (cl_phrase_hits or has_signoff) and len(core_resume_sections) <= 1) or (
        len(cl_phrase_hits) >= 2 and len(core_resume_sections) <= 1
    ):
        reasons = []
        if has_salutation:
            reasons.append("greeting salutation")
        if cl_phrase_hits:
            reasons.append(f"letter phrasing ('{cl_phrase_hits[0]}')")
        if has_signoff:
            reasons.append("letter sign-off")
        return (
            "cover_letter",
            False,
            0.95,
            f"Classified as cover letter based on {', '.join(reasons)} and absence of structured multi-section resume blocks.",
            {"salutation": has_salutation, "cover_letter_hits": cl_phrase_hits, "core_resume_sections": sorted(core_resume_sections)},
        )

    # 3. Job Application / Job Posting / HR Interview Packet detection
    job_app_phrases = [
        "job description",
        "position applied for",
        "application id",
        "requisition id",
        "minimum qualifications",
        "preferred qualifications",
        "equal opportunity employer",
        "we are looking for",
        "join our team",
        "about the role",
        "how to apply",
        "apply now",
        "hiring manager:",
        "recruiter contact:",
        "interviewer:",
        "compensation:",
        "salary range:",
    ]
    ja_hits = [p for p in job_app_phrases if p in lower]
    if (len(ja_hits) >= 2 and len(core_resume_sections) <= 1) or (
        "job_posting" in section_types and len(core_resume_sections) <= 1
    ):
        return (
            "job_application",
            False,
            0.92,
            f"Classified as job application/posting based on employer/application markers ({', '.join(ja_hits[:3])}).",
            {"job_application_hits": ja_hits, "core_resume_sections": sorted(core_resume_sections)},
        )

    # 4. CV vs Resume detection
    is_explicit_cv = bool(
        re.search(r"^\s*(?:curriculum\s+vitae|c\.?\s*v\.?)\s*$", normalized_text, re.IGNORECASE | re.MULTILINE)
        or re.search(r"\bcurriculum\s+vitae\b", lower)
    )
    academic_cv_markers = [
        "publications", "peer-reviewed", "conferences", "research interests",
        "teaching experience", "grants", "fellowships", "dissertation", "thesis",
    ]
    cv_marker_hits = [m for m in academic_cv_markers if m in lower]

    # Resume structural score
    has_bullet_or_table = any(l.block_type in {"bullet", "table_row"} for l in lines)
    has_degree = bool(
        re.search(
            r"\b(?:b\.?\s*tech|b\.?\s*e\.?|m\.?\s*tech|m\.?\s*e\.?|b\.?\s*sc|m\.?\s*sc|b\.?\s*com|m\.?\s*com|bba|mba|bca|mca|ph\.?\s*d|bachelor|master|diploma|cgpa|gpa)\b",
            lower,
        )
    )
    has_role_or_project = bool(
        re.search(
            r"\b(?:software\s+engineer|developer|intern|internship|project|built|building|developed|engineered|designed|analyst|scientist|student|fresher|applications?|microservices|architect)\b",
            lower,
        )
    )
    has_tech_signal = bool(
        re.search(
            r"\b(?:python|java|javascript|typescript|react|node\.js|fastapi|django|flask|pytorch|tensorflow|langchain|rag|sql|aws|docker|kubernetes|machine\s+learning|artificial\s+intelligence|deep\s+learning|data\s+science)\b",
            lower,
        )
    )
    has_contact_hint = bool(
        EMAIL_HINT_RE.search(normalized_text)
        or PHONE_HINT_RE.search(normalized_text)
        or "linkedin.com" in lower
        or "github.com" in lower
    )

    resume_signals = len(core_resume_sections) + int("summary" in section_types) + int("contact" in section_types)
    structural_resume = (
        resume_signals >= 2
        or (len(core_resume_sections) >= 1 and (has_bullet_or_table or has_degree or has_role_or_project or has_tech_signal))
        or (has_contact_hint and (has_degree or has_role_or_project or has_tech_signal) and ("summary" in section_types or has_bullet_or_table))
    )

    if structural_resume:
        if is_explicit_cv or len(cv_marker_hits) >= 2:
            ev = "Classified as CV based on Curriculum Vitae / academic CV markers alongside structured sections."
            return (
                "cv",
                True,
                0.95,
                ev,
                {"core_resume_sections": sorted(core_resume_sections), "cv_markers": cv_marker_hits},
            )
        ev = f"Classified as resume based on structured sections ({', '.join(sorted(section_types)) or 'header/summary'})."
        return (
            "resume",
            True,
            0.95,
            ev,
            {"core_resume_sections": sorted(core_resume_sections), "has_contact_hint": has_contact_hint},
        )

    # 5. Fallback: Non-resume document
    if has_salutation or has_signoff:
        return (
            "cover_letter",
            False,
            0.80,
            "Classified as letter/correspondence rather than a structured resume.",
            {"salutation": has_salutation, "signoff": has_signoff},
        )

    return (
        "other",
        False,
        0.85,
        "Document lacks recognizable resume or CV sections (Education, Skills, Experience, Projects).",
        {"word_count": word_count, "section_types": sorted(section_types)},
    )


def analyze_document_structure(raw_text: str, filename: str = "resume.txt") -> DocumentStructure:
    """Parse normalized document text into ordered lines, sections, tables, and document type."""
    normalized = normalize_document_text(raw_text)
    raw_lines = [ln for ln in normalized.splitlines() if ln.strip()]
    total_lines = len(raw_lines)

    parsed_lines: List[DocumentLine] = []
    sections: List[DocumentSection] = []

    current_sec_type = "header"
    current_sec_name = "Resume Header"
    current_sec_heading = ""
    current_sec_lines: List[DocumentLine] = []
    current_start_idx = 0
    seen_first_section = False

    def flush_section(end_idx: int) -> None:
        nonlocal current_sec_lines
        if current_sec_lines:
            sections.append(
                DocumentSection(
                    section_type=current_sec_type,
                    section_name=current_sec_name,
                    heading_text=current_sec_heading,
                    start_line=current_start_idx,
                    end_line=end_idx,
                    lines=list(current_sec_lines),
                )
            )
            current_sec_lines = []

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        is_bottom_region = total_lines >= 4 and idx >= int(total_lines * 0.60)

        # Check standalone section heading
        heading_match = _match_section_heading(stripped)
        if heading_match:
            sec_type, sec_name = heading_match
            # Signature / Declaration only becomes signature section in bottom region or explicitly Declaration/Signature
            if sec_type == "signature" and not is_bottom_region and "declaration" not in stripped.lower():
                heading_match = None

        if heading_match:
            flush_section(idx - 1)
            current_sec_type, current_sec_name = heading_match
            current_sec_heading = stripped
            current_start_idx = idx
            seen_first_section = True
            doc_line = DocumentLine(
                line_index=idx,
                text=stripped,
                raw_text=line,
                block_type="heading",
                section_type=current_sec_type,
                section_name=current_sec_name,
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

        # Check inline heading like "Skills: Python, SQL" or "Summary: ..."
        inline_match = _match_inline_heading(stripped)
        if inline_match:
            sec_type, sec_name, _ = inline_match
            flush_section(idx - 1)
            current_sec_type, current_sec_name = sec_type, sec_name
            current_sec_heading = stripped.split(":", 1)[0].strip()
            current_start_idx = idx
            seen_first_section = True
            doc_line = DocumentLine(
                line_index=idx,
                text=stripped,
                raw_text=line,
                block_type="heading",
                section_type=current_sec_type,
                section_name=current_sec_name,
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

        # Check salutation (typically near top)
        if idx < 12 and SALUTATION_RE.match(stripped):
            if not seen_first_section and current_sec_type == "header":
                flush_section(idx - 1)
                current_sec_type = "salutation"
                current_sec_name = "Salutation"
                current_sec_heading = ""
                current_start_idx = idx
            doc_line = DocumentLine(
                line_index=idx,
                text=stripped,
                raw_text=line,
                block_type="salutation",
                section_type="salutation",
                section_name="Salutation",
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

        # Check closing signature cue in bottom region (or explicit "Signed by:" / "Regards,")
        if is_bottom_region and SIGNATURE_CUE_RE.match(stripped):
            flush_section(idx - 1)
            current_sec_type = "signature"
            current_sec_name = "Signature"
            current_sec_heading = stripped
            current_start_idx = idx
            doc_line = DocumentLine(
                line_index=idx,
                text=stripped,
                raw_text=line,
                block_type="signature_cue",
                section_type="signature",
                section_name="Signature",
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

        # Classify line block type
        if re.match(r"^(?:•|-|\*|\+|\d+[.)])\s+", stripped):
            block_type = "bullet"
        elif "|" in stripped and stripped.count("|") >= 1 and not EMAIL_HINT_RE.search(stripped) and not URL_HINT_RE.search(stripped):
            block_type = "table_row"
        elif EMAIL_HINT_RE.search(stripped) or URL_HINT_RE.search(stripped) or re.match(
            r"^(?:email|e-mail|phone|mobile|tel|contact|location|address|dob|date\s+of\s+birth|linkedin|github)\s*[:\-]",
            stripped,
            re.IGNORECASE,
        ):
            block_type = "contact_line"
        else:
            block_type = "paragraph"

        # If in salutation and normal paragraph begins, transition to body ("other") unless it's a resume header
        if current_sec_type == "salutation" and block_type == "paragraph" and len(stripped.split()) >= 6:
            flush_section(idx - 1)
            current_sec_type = "other"
            current_sec_name = "Document Body"
            current_sec_heading = ""
            current_start_idx = idx

        doc_line = DocumentLine(
            line_index=idx,
            text=stripped,
            raw_text=line,
            block_type=block_type,
            section_type=current_sec_type,
            section_name=current_sec_name,
        )
        parsed_lines.append(doc_line)
        current_sec_lines.append(doc_line)

    flush_section(max(0, total_lines - 1))

    # Build tables detected from pipe rows
    detected_tables: List[List[List[str]]] = []
    cur_tbl: List[List[str]] = []
    for ln in parsed_lines:
        if ln.block_type == "table_row":
            cur_tbl.append([c.strip() for c in ln.text.split("|") if c.strip()])
        elif cur_tbl:
            if len(cur_tbl) >= 1:
                detected_tables.append(cur_tbl)
            cur_tbl = []
    if cur_tbl:
        detected_tables.append(cur_tbl)

    doc_type, allow_autofill, doc_conf, doc_evidence, signals = classify_document_type(
        normalized, parsed_lines, sections, filename=filename
    )

    return DocumentStructure(
        raw_text=raw_text or "",
        normalized_text=normalized,
        lines=parsed_lines,
        sections=sections,
        tables=detected_tables,
        has_signature_block=any(s.section_type == "signature" for s in sections),
        has_salutation=any(l.block_type == "salutation" for l in parsed_lines),
        has_tables=bool(detected_tables),
        bullet_count=sum(1 for l in parsed_lines if l.block_type == "bullet"),
        document_type=doc_type,
        allow_autofill=allow_autofill,
        document_type_confidence=doc_conf,
        document_type_evidence=doc_evidence,
        classification_signals=signals,
    )
