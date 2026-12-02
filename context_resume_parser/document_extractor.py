"""Stage 1: Layout-aware document extraction (PyMuPDF + pdfplumber + DOCX + RapidOCR),
adaptive multi-column reading order reconstruction, section segmentation, and multi-signal document classification."""

import io
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from .schemas import DocumentType


@dataclass
class DocumentLine:
    """Single non-empty line in reading order with structural & layout annotations."""

    line_index: int
    text: str
    raw_text: str
    block_type: str  # heading, salutation, signature_cue, bullet, table_row, contact_line, paragraph
    section_type: str  # header, contact, summary, education, experience, projects, skills, soft_skills, certifications, achievements, languages, interests, references, signature, salutation, job_posting, other
    section_name: str
    column_index: int = 0
    page_number: int = 1
    font_size: float = 0.0
    is_bold: bool = False
    extraction_method: str = "text"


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
    classification_evidence: List[str] = field(default_factory=list)
    classification_status: str = "verified"  # verified, uncertain, non_resume
    column_count: int = 1
    page_count: int = 1
    extraction_method: str = "text"


SECTION_HEADING_RULES: List[Tuple[str, str, re.Pattern]] = [
    (
        "contact",
        "Contact Information",
        re.compile(
            r"^(?:personal\s+details|personal\s+information|personal\s+profile|contact\s+information|contact\s+details|contact\s+info|contact|candidate\s+details|applicant\s+details|online\s+profiles?|social\s+profiles?)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "summary",
        "Summary / Objective",
        re.compile(
            r"^(?:profile|profile\s+summary|professional\s+summary|career\s+summary|executive\s+summary|summary|career\s+objective|objective|about\s+me|about|personal\s+statement|career\s+profile|profile\s*(?:&|and)\s*summary)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        "Education",
        re.compile(
            r"^(?:education|educational\s+qualifications?|academic\s+qualifications?|educational\s+background|academic\s+background|academic\s+history|academic\s+profile|academic\s+details|education\s+details|qualifications?)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "experience",
        "Work Experience",
        re.compile(
            r"^(?:work\s+experience|professional\s+experience|employment\s+history|work\s+history|career\s+history|experience|internships?|internship\s+experience|experience\s*(?:&|and)\s*internships?|industrial\s+training|practical\s+experience|teaching\s+experience|research\s+experience)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "projects",
        "Projects",
        re.compile(
            r"^(?:projects|key\s+projects|academic\s+projects|personal\s+projects|featured\s+projects|major\s+projects|mini\s+projects|capstone\s+projects|technical\s+projects|selected\s+projects|notable\s+projects|project\s+work|academic\s*(?:&|and)\s*personal\s+projects)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "skills",
        "Technical Skills",
        re.compile(
            r"^(?:technical\s+skills|tech\s+skills|skills|core\s+competencies|key\s+competencies|key\s+skills|core\s+skills|skills\s*(?:&|and)\s*tools|tools\s*(?:&|and)\s*technologies|tech\s+stack|technologies|programming\s+skills|areas\s+of\s+expertise|skills\s+and\s+expertise|technical\s+competencies|technical\s+proficiency|it\s+skills|computer\s+skills|ai\s*(?:&|and)\s*ml|academic\s+skills)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "soft_skills",
        "Soft Skills",
        re.compile(
            r"^(?:soft\s+skills|interpersonal\s+skills|people\s+skills|behavioral\s+skills|personal\s+skills)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "certifications",
        "Certifications",
        re.compile(
            r"^(?:certifications?|certificates?|licenses?\s*(?:&|and)\s*certifications?|courses?\s*(?:&|and)\s*certifications?|certifications?\s*(?:&|and)\s*courses?|professional\s+certifications?|online\s+courses?|training\s*(?:&|and)\s*certifications?)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "achievements",
        "Achievements & Awards",
        re.compile(
            r"^(?:achievements?|awards?\s*(?:&|and)\s*honors?|honors?\s*(?:&|and)\s*awards?|awards?|honors?|accomplishments?|publications?|conferences?|grants?)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "languages",
        "Languages",
        re.compile(
            r"^(?:languages?|known\s+languages?|languages?\s+known)\s*:?$",
            re.IGNORECASE,
        ),
    ),
    (
        "interests",
        "Hobbies & Interests",
        re.compile(
            r"^(?:hobbies\s*(?:/|&|and)?\s*interests?|interests?\s*(?:/|&|and)?\s*hobbies|hobbies|interests|research\s+interests?|extracurricular\s+activities|co-?curricular\s+activities|activities)\s*:?$",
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
        "signature",
        "Signature",
        re.compile(
            r"^(?:declaration|self[- ]declaration|signature)\s*:?$",
            re.IGNORECASE,
        ),
    ),
]

INLINE_HEADING_PREFIXES: List[Tuple[str, str, re.Pattern]] = [
    ("summary", "Summary / Objective", re.compile(r"^(?:career\s+objective|objective|professional\s+summary|profile\s+summary|profile|summary|about\s+me)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("skills", "Technical Skills", re.compile(r"^(?:technical\s+skills|tech\s+skills|skills|core\s+competencies|tech\s+stack)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("soft_skills", "Soft Skills", re.compile(r"^(?:soft\s+skills|interpersonal\s+skills)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("education", "Education", re.compile(r"^(?:education|academic\s+background|academic\s+qualifications)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("experience", "Work Experience", re.compile(r"^(?:work\s+experience|professional\s+experience|experience|internships?)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("projects", "Projects", re.compile(r"^(?:projects|key\s+projects|academic\s+projects|personal\s+projects)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("certifications", "Certifications", re.compile(r"^(?:certifications?|certificates?)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("achievements", "Achievements & Awards", re.compile(r"^(?:achievements?|awards?)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("languages", "Languages", re.compile(r"^(?:languages?|languages?\s+known)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
    ("interests", "Hobbies & Interests", re.compile(r"^(?:hobbies\s*(?:/|&)?\s*interests?|hobbies|interests)\s*[:\-]\s+(.+)$", re.IGNORECASE)),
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
URL_HINT_RE = re.compile(r"(?:linkedin\.com|github\.com|gitlab\.com|leetcode\.com|https?://|www\.)", re.IGNORECASE)
PHONE_HINT_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?){2,}\d{2,5}")

# PUA/icon characters frequently emitted by Canva, Overleaf, FontAwesome PDFs
_PUA_AND_ICON_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000fffff\U00100000-\U0010ffff]")


def _collapse_spaced_letters(text: str) -> str:
    """Collapse CSS/PDF wide-tracked single-letter headings like 'E D U C A T I O N'."""
    if not text or len(text) < 5:
        return text
    groups = re.split(r"\s{2,}", text.strip())
    rebuilt: List[str] = []
    changed = False
    for grp in groups:
        tokens = grp.split()
        if len(tokens) >= 4 and all(len(t) == 1 and t.isalpha() for t in tokens):
            rebuilt.append("".join(tokens))
            changed = True
        else:
            rebuilt.append(grp)
    if changed:
        return " ".join(rebuilt)
    # Also handle single-space spaced uppercase word e.g. "P R O F I L E"
    tokens = text.strip().split()
    if len(tokens) >= 5 and sum(1 for t in tokens if len(t) == 1 and t.isalpha()) >= int(0.8 * len(tokens)):
        return "".join(tokens)
    return text


def _clean_pdf_symbol_glyphs(text: str) -> str:
    """Replace PUA icon glyphs cleanly instead of turning them into broken replacement chars."""
    if not text:
        return ""
    text = re.sub(r"[\uf0b7\u25cf\u2022\u25aa\u25ba\u27a2\u2023\uf0a7]", "• ", text)
    text = _PUA_AND_ICON_RE.sub(" ", text)
    return text


def normalize_document_text(raw_text: str) -> str:
    """Repair common PDF ligatures and normalize bullets while preserving reading order and layout."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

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

    text = _clean_pdf_symbol_glyphs(text)
    text = re.sub(r"[\u2013\u2014]", " - ", text)
    text = re.sub(r"[\ufffd\x00]", " ", text)

    cleaned_lines: List[str] = []
    for line in text.splitlines():
        if "\t" in line:
            line = " | ".join(part.strip() for part in line.split("\t") if part.strip())
        else:
            line = re.sub(r"[ ]{2,}", "  ", line).strip()
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _reconstruct_positioned_tokens(
    tokens: List[Dict[str, Any]],
    page_width: float,
    page_height: float,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Adaptive multi-column PDF reading order reconstruction.
    Detects symmetric or asymmetric column gutters (e.g., 30/70, 35/65, 40/60, 50/50),
    keeps full-width header/banner spans intact, and reads each column top-to-bottom without mixing.
    Returns (ordered_line_dicts, detected_column_count).
    """
    if not tokens or page_width <= 0:
        return [], 1

    # Filter stray empty tokens
    clean_tokens = [t for t in tokens if str(t.get("text", "")).strip()]
    if not clean_tokens:
        return [], 1

    # Group tokens into preliminary visual rows by baseline/top coordinate
    sorted_by_y = sorted(clean_tokens, key=lambda t: (t["top"], t["x0"]))
    vis_rows: List[List[Dict[str, Any]]] = []
    cur_row: List[Dict[str, Any]] = []
    cur_top: Optional[float] = None
    for tok in sorted_by_y:
        tok_h = max(6.0, tok.get("bottom", tok["top"] + 10) - tok["top"])
        y_tol = min(6.5, max(3.5, tok_h * 0.45))
        if cur_top is None or abs(tok["top"] - cur_top) <= y_tol:
            cur_row.append(tok)
            if cur_top is None:
                cur_top = tok["top"]
        else:
            cur_row.sort(key=lambda item: item["x0"])
            vis_rows.append(cur_row)
            cur_row = [tok]
            cur_top = tok["top"]
    if cur_row:
        cur_row.sort(key=lambda item: item["x0"])
        vis_rows.append(cur_row)

    # Identify significant inter-column horizontal gaps (within central band 20%..78% of page width)
    gap_candidates: List[Tuple[int, float, float, float]] = []  # (row_idx, gap_left, gap_right, gap_center)
    min_gap = max(16.0, page_width * 0.028)
    for r_idx, row in enumerate(vis_rows):
        best_gap: Optional[Tuple[float, float, float]] = None
        best_width = 0.0
        for i in range(len(row) - 1):
            g_left = row[i]["x1"]
            g_right = row[i + 1]["x0"]
            g_width = g_right - g_left
            g_center = (g_left + g_right) * 0.5
            if (
                g_width >= min_gap
                and page_width * 0.20 <= g_center <= page_width * 0.78
                and g_width > best_width
            ):
                best_width = g_width
                best_gap = (g_left, g_right, g_center)
        if best_gap:
            gap_candidates.append((r_idx, best_gap[0], best_gap[1], best_gap[2]))

    def _build_line_dict(row_tokens: List[Dict[str, Any]], col_idx: int) -> Dict[str, Any]:
        row_tokens.sort(key=lambda item: item["x0"])
        # Rejoin tokens preserving clean single space (or tab separator if wide intra-column table gap)
        pieces: List[str] = []
        for idx, t in enumerate(row_tokens):
            txt = str(t["text"]).strip()
            if not txt:
                continue
            if idx > 0 and (t["x0"] - row_tokens[idx - 1]["x1"]) > max(18.0, page_width * 0.04):
                pieces.append(" | " + txt)
            else:
                pieces.append((" " if pieces else "") + txt)
        line_str = "".join(pieces).strip()
        sizes = [float(t.get("size", 0.0)) for t in row_tokens if t.get("size", 0.0) > 0]
        avg_size = round(sum(sizes) / len(sizes), 2) if sizes else 0.0
        bold_chars = sum(len(str(t["text"])) for t in row_tokens if t.get("bold"))
        total_chars = max(1, sum(len(str(t["text"])) for t in row_tokens))
        return {
            "text": line_str,
            "column_index": col_idx,
            "font_size": avg_size,
            "is_bold": (bold_chars / total_chars) >= 0.6,
        }

    # 1. Primary gutter detection: find the widest vertical low-occupancy corridor in body area
    split_x: Optional[float] = None
    gutter_tol = max(30.0, page_width * 0.055)
    body_tokens = [t for t in clean_tokens if t["top"] > page_height * 0.10]
    if len(clean_tokens) >= 16 and len(body_tokens) >= 12:
        x_min = int(page_width * 0.22)
        x_max = int(page_width * 0.78)
        hit_map: List[Tuple[int, int]] = []
        for x in range(x_min, x_max, 2):
            hits = sum(1 for t in body_tokens if t["x0"] <= x <= t["x1"])
            hit_map.append((x, hits))
        if hit_map:
            min_hits = min(h for _, h in hit_map)
            allowed = max(min_hits, max(1, int(0.03 * len(body_tokens))))
            # Find widest contiguous run with hits <= allowed
            best_run: Tuple[int, int] = (0, -1)
            cur_start: Optional[int] = None
            for x, h in hit_map:
                if h <= allowed:
                    if cur_start is None:
                        cur_start = x
                elif cur_start is not None:
                    if (x - 2 - cur_start) > (best_run[1] - best_run[0]):
                        best_run = (cur_start, x - 2)
                    cur_start = None
            if cur_start is not None and (hit_map[-1][0] - cur_start) > (best_run[1] - best_run[0]):
                best_run = (cur_start, hit_map[-1][0])

            corridor_w = best_run[1] - best_run[0]
            if corridor_w >= max(10.0, page_width * 0.018):
                cand_mid = (best_run[0] + best_run[1]) * 0.5
                left_cnt = sum(1 for t in body_tokens if (t["x0"] + t["x1"]) * 0.5 < cand_mid)
                right_cnt = sum(1 for t in body_tokens if (t["x0"] + t["x1"]) * 0.5 >= cand_mid)
                if left_cnt >= 6 and right_cnt >= 6:
                    split_x = cand_mid

    # 2. Secondary gutter detection via clustered inter-token row gaps
    if split_x is None and len(gap_candidates) >= 3:
        best_cluster: List[Tuple[int, float, float, float]] = []
        for _, _, _, center in gap_candidates:
            cluster = [g for g in gap_candidates if abs(g[3] - center) <= gutter_tol]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster

        if len(best_cluster) >= max(3, int(len(vis_rows) * 0.14)):
            # Intersect gap edges where possible so wider right margins aren't pulled into left column
            lo_edge = sorted(g[1] for g in best_cluster)[int(0.8 * (len(best_cluster) - 1))]
            hi_edge = sorted(g[2] for g in best_cluster)[int(0.2 * (len(best_cluster) - 1))]
            cand_split = (lo_edge + hi_edge) * 0.5 if hi_edge >= lo_edge else median([g[3] for g in best_cluster])
            left_count = sum(1 for t in clean_tokens if (t["x0"] + t["x1"]) * 0.5 < cand_split)
            right_count = sum(1 for t in clean_tokens if (t["x0"] + t["x1"]) * 0.5 >= cand_split)
            if left_count >= 6 and right_count >= 6:
                split_x = cand_split

    if split_x is None:
        return [_build_line_dict(r, 0) for r in vis_rows], 1

    # Detect top header boundary where right column begins so top banner (name/title) emits before columns
    first_right_top = min(
        (t["top"] for t in clean_tokens if t["x0"] >= split_x + 4.0),
        default=0.0,
    )

    # Split page into vertical bands: spanning (full-width header/banner) vs two-column bands
    bands: List[Tuple[str, List[List[Dict[str, Any]]]]] = []  # ("span" | "cols", rows)
    for row in vis_rows:
        row_min_x = min(t["x0"] for t in row)
        row_max_x = max(t["x1"] for t in row)
        row_top = min(t["top"] for t in row)
        spans_center = row_min_x < split_x - 16.0 and row_max_x > split_x + 16.0
        has_gutter_gap = False
        for i in range(len(row) - 1):
            g_l = row[i]["x1"]
            g_r = row[i + 1]["x0"]
            g_mid = (g_l + g_r) * 0.5
            if (g_r - g_l) >= max(10.0, page_width * 0.018) and abs(g_mid - split_x) <= gutter_tol:
                has_gutter_gap = True
                break
        crossing_token = any(t["x0"] < split_x - 14.0 and t["x1"] > split_x + 14.0 for t in row)

        is_top_banner = row_top + 4.0 < first_right_top and row_max_x < split_x + 30.0
        is_spanning = (spans_center and not has_gutter_gap) or crossing_token or is_top_banner
        # Ignore decorative single short divider lines (< 2 alnum chars)
        row_text_alnum = "".join(ch for t in row for ch in str(t["text"]) if ch.isalnum())
        if len(row_text_alnum) == 0:
            continue

        kind = "span" if is_spanning else "cols"
        if bands and bands[-1][0] == kind:
            bands[-1][1].append(row)
        else:
            bands.append((kind, [row]))

    # Reassemble ordered lines per band:
    # For "cols" bands, emit ALL Left Column lines top-to-bottom, THEN ALL Right Column lines top-to-bottom!
    ordered: List[Dict[str, Any]] = []
    detected_cols = 1
    for kind, band_rows in bands:
        if kind == "span":
            for r in band_rows:
                ordered.append(_build_line_dict(r, 0))
            continue

        left_rows: List[List[Dict[str, Any]]] = []
        right_rows: List[List[Dict[str, Any]]] = []
        for r in band_rows:
            # Partition row cleanly around split_x (prefer exact gap near split_x if present)
            gap_split = split_x
            for i in range(len(r) - 1):
                g_l, g_r = r[i]["x1"], r[i + 1]["x0"]
                if (g_r - g_l) >= 10.0 and abs((g_l + g_r) * 0.5 - split_x) <= gutter_tol:
                    gap_split = (g_l + g_r) * 0.5
                    break
            l_toks = [t for t in r if (t["x0"] + t["x1"]) * 0.5 < gap_split]
            r_toks = [t for t in r if (t["x0"] + t["x1"]) * 0.5 >= gap_split]
            if l_toks:
                left_rows.append(l_toks)
            if r_toks:
                right_rows.append(r_toks)

        if left_rows and right_rows:
            detected_cols = max(detected_cols, 2)
        for lr in left_rows:
            ordered.append(_build_line_dict(lr, 1))
        for rr in right_rows:
            ordered.append(_build_line_dict(rr, 2))

    return ordered, detected_cols


@lru_cache(maxsize=1)
def _get_rapidocr_engine():
    """Lazy-cached offline RapidOCR engine for scanned/outlined PDF fallback."""
    try:
        from rapidocr_onnxruntime import RapidOCR

        return RapidOCR()
    except Exception:
        return None


def _attach_pdf_hyperlink_hints(
    ordered_lines: List[Dict[str, Any]],
    uri_links: List[str],
    combined_text_lower: str,
) -> List[str]:
    """Preserve clickable PDF hyperlink URLs (GitHub, LinkedIn, LeetCode, mailto) if hidden behind icon/label."""
    extra_lines: List[str] = []
    seen = set()
    for raw_uri in uri_links:
        uri = str(raw_uri or "").strip()
        if not uri or uri.lower() in seen:
            continue
        seen.add(uri.lower())
        if uri.lower().startswith("mailto:"):
            email = uri[7:].split("?")[0].strip()
            if email and email.lower() not in combined_text_lower:
                extra_lines.append(f"Email: {email}")
        elif any(dom in uri.lower() for dom in ("github.com/", "linkedin.com/in/", "leetcode.com/")):
            # Only append if exact handle/slug isn't already visible in text
            slug = uri.rstrip("/").rsplit("/", 1)[-1].lower()
            if uri.lower() not in combined_text_lower and (not slug or slug not in combined_text_lower):
                if "github.com/" in uri.lower():
                    extra_lines.append(f"GitHub: {uri}")
                elif "linkedin.com/in/" in uri.lower():
                    extra_lines.append(f"LinkedIn: {uri}")
                elif "leetcode.com/" in uri.lower():
                    extra_lines.append(f"LeetCode: {uri}")
    return extra_lines


def _extract_pdf_with_pymupdf(
    file_bytes: bytes,
) -> Tuple[List[Dict[str, Any]], List[List[List[str]]], int, int]:
    """Primary PDF extractor using PyMuPDF spans, font metadata, columns, tables, and hyperlinks."""
    import pymupdf

    all_line_meta: List[Dict[str, Any]] = []
    tables: List[List[List[str]]] = []
    max_cols = 1
    page_count = 0

    with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
        page_count = len(pdf)
        for p_idx, page in enumerate(pdf, start=1):
            rect = page.rect
            p_dict = page.get_text("dict")
            tokens: List[Dict[str, Any]] = []

            for block in p_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for ln in block.get("lines", []):
                    for span in ln.get("spans", []):
                        raw_s = span.get("text", "")
                        if not raw_s or not raw_s.strip():
                            continue
                        bbox = span.get("bbox", [0, 0, 0, 0])
                        flags = int(span.get("flags", 0))
                        font_name = str(span.get("font", "")).lower()
                        is_bold = bool((flags & 16) or "bold" in font_name or "black" in font_name or "heavy" in font_name)
                        span_size = float(span.get("size", 0.0))

                        # Split multi-word span into word-level boxes proportionally for accurate gutter detection
                        clean_s = _clean_pdf_symbol_glyphs(raw_s).strip()
                        if not clean_s:
                            continue
                        span_w = max(1.0, bbox[2] - bbox[0])
                        total_len = max(1, len(clean_s))
                        for m_w in re.finditer(r"\S+", clean_s):
                            word_txt = m_w.group(0)
                            w_start = m_w.start()
                            w_end = m_w.end()
                            x0 = bbox[0] + (w_start / max(total_len, w_end)) * span_w
                            x1 = bbox[0] + (w_end / max(total_len, w_end)) * span_w
                            tokens.append(
                                {
                                    "x0": x0,
                                    "x1": max(x0 + 2.0, x1),
                                    "top": float(bbox[1]),
                                    "bottom": float(bbox[3]),
                                    "text": word_txt,
                                    "size": span_size,
                                    "bold": is_bold,
                                }
                            )

            ordered, cols = _reconstruct_positioned_tokens(tokens, float(rect.width), float(rect.height))
            max_cols = max(max_cols, cols)

            uris = [lk.get("uri", "") for lk in (page.get_links() or []) if lk.get("uri")]
            joined_lower = "\n".join(item["text"] for item in ordered).lower()
            extra_link_lines = _attach_pdf_hyperlink_hints(ordered, uris, joined_lower)

            for item in ordered:
                item["page_number"] = p_idx
                item["extraction_method"] = "pymupdf_layout"
                all_line_meta.append(item)

            if extra_link_lines:
                insert_pos = len(all_line_meta)
                # Insert right before section body if possible (kept at end of page lines cleanly tagged)
                for ex in extra_link_lines:
                    all_line_meta.append(
                        {
                            "text": ex,
                            "column_index": 0,
                            "font_size": 0.0,
                            "is_bold": False,
                            "page_number": p_idx,
                            "extraction_method": "pymupdf_hyperlink",
                        }
                    )

            # Extract tables via PyMuPDF find_tables if supported
            try:
                tf = page.find_tables()
                if tf and tf.tables:
                    for t in tf.tables:
                        rows = t.extract() or []
                        cleaned = [
                            [str(c or "").replace("\n", " ").strip() for c in r]
                            for r in rows
                            if r and any(str(c or "").strip() for c in r)
                        ]
                        if cleaned:
                            tables.append(cleaned)
            except Exception:
                pass

    return all_line_meta, tables, max_cols, page_count


def _extract_pdf_with_pdfplumber(
    file_bytes: bytes,
) -> Tuple[List[Dict[str, Any]], List[List[List[str]]], int, int]:
    """Secondary PDF extractor using pdfplumber adaptive columns, tables, and hyperlinks."""
    import pdfplumber

    all_line_meta: List[Dict[str, Any]] = []
    tables: List[List[List[str]]] = []
    max_cols = 1
    page_count = 0

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        page_count = len(pdf.pages)
        for p_idx, page in enumerate(pdf.pages, start=1):
            try:
                words = page.extract_words(
                    keep_blank_chars=False,
                    x_tolerance=2,
                    y_tolerance=3,
                    extra_attrs=["size", "fontname"],
                ) or []
            except Exception:
                words = page.extract_words(keep_blank_chars=False, x_tolerance=2, y_tolerance=3) or []

            tokens: List[Dict[str, Any]] = []
            for w in words:
                txt = _clean_pdf_symbol_glyphs(str(w.get("text", ""))).strip()
                if not txt:
                    continue
                fname = str(w.get("fontname", "")).lower()
                tokens.append(
                    {
                        "x0": float(w["x0"]),
                        "x1": float(w["x1"]),
                        "top": float(w["top"]),
                        "bottom": float(w["bottom"]),
                        "text": txt,
                        "size": float(w.get("size", 0.0)),
                        "bold": ("bold" in fname or "black" in fname or "heavy" in fname),
                    }
                )

            ordered, cols = _reconstruct_positioned_tokens(tokens, float(page.width or 600), float(page.height or 800))
            max_cols = max(max_cols, cols)

            uris = [hl.get("uri", "") for hl in (getattr(page, "hyperlinks", None) or []) if isinstance(hl, dict) and hl.get("uri")]
            joined_lower = "\n".join(item["text"] for item in ordered).lower()
            extra_link_lines = _attach_pdf_hyperlink_hints(ordered, uris, joined_lower)

            for item in ordered:
                item["page_number"] = p_idx
                item["extraction_method"] = "pdfplumber_layout"
                all_line_meta.append(item)
            for ex in extra_link_lines:
                all_line_meta.append(
                    {
                        "text": ex,
                        "column_index": 0,
                        "font_size": 0.0,
                        "is_bold": False,
                        "page_number": p_idx,
                        "extraction_method": "pdfplumber_hyperlink",
                    }
                )

            try:
                for tbl in page.extract_tables() or []:
                    cleaned_tbl = [
                        [str(cell or "").strip() for cell in row]
                        for row in tbl
                        if row and any(str(c or "").strip() for c in row)
                    ]
                    if cleaned_tbl:
                        tables.append(cleaned_tbl)
            except Exception:
                pass

    return all_line_meta, tables, max_cols, page_count


def _extract_pdf_with_ocr(
    file_bytes: bytes,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Offline OCR fallback for scanned/image-only/outlined PDFs using PyMuPDF + RapidOCR."""
    ocr_engine = _get_rapidocr_engine()
    if ocr_engine is None:
        return [], 1, 0

    import numpy as np
    import pymupdf
    from PIL import Image

    all_line_meta: List[Dict[str, Any]] = []
    max_cols = 1
    page_count = 0

    with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
        page_count = len(pdf)
        for p_idx in range(1, min(6, page_count) + 1):
            page = pdf[p_idx - 1]
            pix = page.get_pixmap(dpi=200, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img_arr = np.array(img)
            result, _ = ocr_engine(img_arr)
            if not result:
                continue

            tokens: List[Dict[str, Any]] = []
            for item in result:
                box, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
                if not txt or conf < 0.35:
                    continue
                xs = [pt[0] for pt in box]
                ys = [pt[1] for pt in box]
                tokens.append(
                    {
                        "x0": float(min(xs)),
                        "x1": float(max(xs)),
                        "top": float(min(ys)),
                        "bottom": float(max(ys)),
                        "text": txt,
                        "size": float(max(ys) - min(ys)),
                        "bold": False,
                    }
                )

            ordered, cols = _reconstruct_positioned_tokens(tokens, float(pix.width), float(pix.height))
            max_cols = max(max_cols, cols)
            for item in ordered:
                item["page_number"] = p_idx
                item["extraction_method"] = "ocr_rapidocr"
                all_line_meta.append(item)

    return all_line_meta, max_cols, page_count


def _is_poor_pdf_extraction(line_meta: List[Dict[str, Any]], page_count: int) -> bool:
    """Detect whether PDF text extraction failed (scanned image, outlined fonts, CID corruption)."""
    if not line_meta:
        return True
    joined = " ".join(m["text"] for m in line_meta)
    alnum_count = sum(1 for ch in joined if ch.isalnum())
    cid_count = len(re.findall(r"\(cid:\d+\)", joined))
    if alnum_count < max(25, page_count * 20):
        return True
    if cid_count >= 5 and alnum_count < 120:
        return True
    return False


def extract_document_with_layout(
    file_bytes: bytes, filename: str = "resume.txt"
) -> Dict[str, Any]:
    """
    Extract document text, tables, column count, and per-line layout metadata
    preserving multi-column reading order cleanly.
    """
    if not file_bytes:
        return {
            "text": "",
            "tables": [],
            "line_meta": [],
            "column_count": 1,
            "page_count": 1,
            "extraction_method": "empty",
        }

    ext = os.path.splitext(filename or "")[1].lower()
    tables: List[List[List[str]]] = []

    if ext == ".pdf" or file_bytes[:4] == b"%PDF":
        best_meta: List[Dict[str, Any]] = []
        best_cols = 1
        page_count = 1
        method = "pymupdf_layout"

        # 1. PyMuPDF primary layout extractor (handles columns, fonts, links, tables)
        try:
            best_meta, pymu_tables, best_cols, page_count = _extract_pdf_with_pymupdf(file_bytes)
            tables.extend(pymu_tables)
        except Exception:
            best_meta = []

        # 2. pdfplumber complement / fallback (especially great for bordered PDF tables & validation)
        try:
            plumber_meta, plumber_tables, p_cols, p_cnt = _extract_pdf_with_pdfplumber(file_bytes)
            if plumber_tables and not tables:
                tables.extend(plumber_tables)
            if _is_poor_pdf_extraction(best_meta, page_count) and not _is_poor_pdf_extraction(plumber_meta, p_cnt):
                best_meta = plumber_meta
                best_cols = p_cols
                page_count = p_cnt or page_count
                method = "pdfplumber_layout"
        except Exception:
            pass

        # 3. pypdf fallback if both primary layout engines failed
        if _is_poor_pdf_extraction(best_meta, page_count):
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(file_bytes))
                pypdf_pages = [(page.extract_text() or "").strip() for page in reader.pages]
                joined = "\n\n".join(p for p in pypdf_pages if p).strip()
                if len(re.findall(r"\w+", joined)) >= 12:
                    best_meta = [
                        {
                            "text": ln.strip(),
                            "column_index": 0,
                            "font_size": 0.0,
                            "is_bold": False,
                            "page_number": 1,
                            "extraction_method": "pypdf",
                        }
                        for ln in joined.splitlines()
                        if ln.strip()
                    ]
                    page_count = len(reader.pages) or page_count
                    method = "pypdf"
            except Exception:
                pass

        # 4. Offline OCR fallback for scanned / image-based / outlined PDFs
        if _is_poor_pdf_extraction(best_meta, page_count):
            try:
                ocr_meta, o_cols, o_cnt = _extract_pdf_with_ocr(file_bytes)
                if ocr_meta:
                    best_meta = ocr_meta
                    best_cols = o_cols
                    page_count = o_cnt or page_count
                    method = "ocr_rapidocr"
            except Exception:
                pass

        # 5. Last-resort printable ASCII scan for malformed test PDFs
        if not best_meta:
            ascii_clean = re.sub(r"[^\x20-\x7E\n\r\t]", " ", file_bytes.decode("latin1", errors="ignore"))
            norm = normalize_document_text(ascii_clean)
            return {
                "text": norm,
                "tables": tables,
                "line_meta": [],
                "column_count": 1,
                "page_count": page_count,
                "extraction_method": "ascii_fallback",
            }

        raw_joined = "\n".join(m["text"] for m in best_meta)
        normalized = normalize_document_text(raw_joined)
        return {
            "text": normalized,
            "tables": tables,
            "line_meta": best_meta,
            "column_count": best_cols,
            "page_count": max(1, page_count),
            "extraction_method": method,
        }

    if ext == ".docx":
        try:
            import docx
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            doc = docx.Document(io.BytesIO(file_bytes))
            line_meta: List[Dict[str, Any]] = []
            parts: List[str] = []

            seen_headers = set()
            for sec in doc.sections:
                for hdr_para in sec.header.paragraphs:
                    t = hdr_para.text.strip()
                    if t and t not in seen_headers:
                        seen_headers.add(t)
                        parts.append(t)
                        line_meta.append(
                            {
                                "text": t,
                                "column_index": 0,
                                "font_size": 0.0,
                                "is_bold": any(r.bold for r in hdr_para.runs if r.text.strip()),
                                "page_number": 1,
                                "extraction_method": "docx",
                            }
                        )

            for child in doc.element.body.iterchildren():
                if isinstance(child, CT_P):
                    para = Paragraph(child, doc)
                    t = para.text.strip()
                    if not t:
                        continue
                    has_num = child.pPr is not None and child.pPr.numPr is not None
                    if has_num and not re.match(r"^[•\-*]", t):
                        t = f"• {t}"
                    parts.append(t)
                    line_meta.append(
                        {
                            "text": t,
                            "column_index": 0,
                            "font_size": 0.0,
                            "is_bold": any(r.bold for r in para.runs if r.text.strip()),
                            "page_number": 1,
                            "extraction_method": "docx",
                        }
                    )
                elif isinstance(child, CT_Tbl):
                    tbl = Table(child, doc)
                    tbl_rows: List[List[str]] = []
                    for row in tbl.rows:
                        cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                        dedup_cells: List[str] = []
                        for c in cells:
                            if c and (not dedup_cells or dedup_cells[-1] != c):
                                dedup_cells.append(c)
                        if dedup_cells:
                            tbl_rows.append(dedup_cells)
                            row_line = " | ".join(dedup_cells)
                            parts.append(row_line)
                            line_meta.append(
                                {
                                    "text": row_line,
                                    "column_index": 0,
                                    "font_size": 0.0,
                                    "is_bold": False,
                                    "page_number": 1,
                                    "extraction_method": "docx_table",
                                }
                            )
                    if tbl_rows:
                        tables.append(tbl_rows)

            joined = "\n".join(parts).strip()
            if joined:
                return {
                    "text": normalize_document_text(joined),
                    "tables": tables,
                    "line_meta": line_meta,
                    "column_count": 1,
                    "page_count": 1,
                    "extraction_method": "docx",
                }
        except Exception:
            pass

    # Plain text / markdown fallback
    for encoding in ("utf-8", "utf-16", "cp1252", "latin1"):
        try:
            decoded = file_bytes.decode(encoding)
            return {
                "text": normalize_document_text(decoded),
                "tables": tables,
                "line_meta": [],
                "column_count": 1,
                "page_count": 1,
                "extraction_method": "text",
            }
        except Exception:
            continue
    return {
        "text": normalize_document_text(file_bytes.decode("utf-8", errors="ignore")),
        "tables": tables,
        "line_meta": [],
        "column_count": 1,
        "page_count": 1,
        "extraction_method": "text",
    }


def extract_text_and_tables_from_bytes(
    file_bytes: bytes, filename: str = "resume.txt"
) -> Tuple[str, List[List[List[str]]]]:
    """Backward-compatible wrapper returning (normalized_text, tables)."""
    res = extract_document_with_layout(file_bytes, filename=filename)
    return res["text"], res["tables"]


def _normalize_heading_candidate(line: str) -> str:
    """Clean icons, bullets, numbering, and spaced letters before matching a heading."""
    cleaned = _clean_pdf_symbol_glyphs(line or "")
    cleaned = cleaned.strip().strip("-=_*#|•·▪●►▸■□◆◇✓✔★☆").strip()
    cleaned = re.sub(r"^\d+[.)]\s+", "", cleaned).strip()
    cleaned = _collapse_spaced_letters(cleaned)
    return cleaned


def _match_section_heading(line: str) -> Optional[Tuple[str, str]]:
    """Return (section_type, section_name) if line is a standalone section heading."""
    stripped = _normalize_heading_candidate(line)
    if not stripped or len(stripped) > 70 or len(stripped.split()) > 6:
        return None
    for sec_type, sec_name, pat in SECTION_HEADING_RULES:
        if pat.match(stripped):
            return sec_type, sec_name
    return None


def _match_inline_heading(line: str) -> Optional[Tuple[str, str, str]]:
    """Return (section_type, section_name, body_text) for inline headings like 'Skills: Python, SQL'."""
    stripped = _clean_pdf_symbol_glyphs(line or "").strip()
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
    column_count: int = 1,
) -> Tuple[DocumentType, bool, float, str, Dict[str, Any], List[str], str]:
    """
    Calibrated Multi-Signal Document Classifier combining:
    - Signal A: Document structure (sections, candidate header/contact)
    - Signal B: Semantic understanding (education/career/skills framing vs letter/posting/marksheet)
    - Signal C: Layout analysis (column count, heading count, bullets/tables)
    - Signal D: Content validation (contact tokens, degrees, tech terms, projects)
    Returns (document_type, allow_autofill, confidence, summary_evidence, signals, evidence_list, classification_status).
    """
    lower = normalized_text.lower()
    fn_lower = (filename or "").lower()
    section_types = {s.section_type for s in sections if s.lines}

    # All resume-indicative section categories (including Soft Skills, Achievements, Languages, Interests)
    resume_core_sections = section_types & {"education", "experience", "projects", "skills", "certifications"}
    resume_supporting_sections = section_types & {"contact", "summary", "soft_skills", "achievements", "languages", "interests"}
    all_resume_sections = resume_core_sections | resume_supporting_sections

    word_count = len(re.findall(r"\b\w+\b", normalized_text))
    if word_count < 6 or len(lines) < 2:
        return (
            "other",
            False,
            0.95,
            "Document text is too short or unreadable to represent a valid resume or CV.",
            {"word_count": word_count, "section_types": sorted(section_types), "column_count": column_count},
            ["Insufficient readable text (< 6 words)."],
            "non_resume",
        )

    # Signal D components
    has_contact_hint = bool(
        EMAIL_HINT_RE.search(normalized_text)
        or PHONE_HINT_RE.search(normalized_text)
        or "linkedin.com" in lower
        or "github.com" in lower
        or "leetcode.com" in lower
    )
    has_degree = bool(
        re.search(
            r"\b(?:b\.?\s*tech|b\.?\s*e\.?|m\.?\s*tech|m\.?\s*e\.?|b\.?\s*sc|m\.?\s*sc|b\.?\s*com|m\.?\s*com|bba|mba|bca|mca|ph\.?\s*d|bachelor(?:\s+of\s+[a-z]+)?|master(?:\s+of\s+[a-z]+)?|diploma|high\s+school|cgpa|gpa)\b",
            lower,
        )
    )
    has_edu_inst = bool(
        re.search(r"\b(?:university|college|institute\s+of|school|polytechnic|iit|nit|iiit)\b", lower)
    )
    has_role_or_project = bool(
        re.search(
            r"\b(?:software\s+engineer|developer|intern|internship|project|projects|built|developed|engineered|designed|implemented|analyst|scientist|student|fresher|application|microservices|system)\b",
            lower,
        )
    )
    has_tech_signal = bool(
        re.search(
            r"\b(?:python|java|javascript|typescript|react|node\.js|fastapi|django|flask|pytorch|tensorflow|langchain|rag|sql|html|css|json|chromadb|aws|docker|kubernetes|machine\s+learning|artificial\s+intelligence|large\s+language\s+models?|deep\s+learning|data\s+science|git|github|vs\s+code|excel)\b",
            lower,
        )
    )
    heading_count = sum(1 for l in lines if l.block_type == "heading")
    bullet_or_table_count = sum(1 for l in lines if l.block_type in {"bullet", "table_row"})

    # Signal B1: Marksheet / Invoice / Timetable exclusion (NEVER trigger on CGPA inside genuine resumes!)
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
    has_work_or_proj_or_skills = bool({"experience", "projects", "skills", "certifications"} & section_types)

    if (len(marksheet_hits) >= 2 and not has_work_or_proj_or_skills) or (
        len(marksheet_hits) >= 1 and not has_work_or_proj_or_skills and len(resume_core_sections) == 0
    ) or len(non_resume_hits) >= 2:
        hit_preview = ", ".join((marksheet_hits + non_resume_hits)[:3])
        return (
            "other",
            False,
            0.95,
            f"Detected non-resume institutional/academic document markers ({hit_preview}).",
            {"marksheet_hits": marksheet_hits, "non_resume_hits": non_resume_hits, "column_count": column_count},
            [f"Non-resume markers detected: {hit_preview}"],
            "non_resume",
        )

    # Signal B2: Cover Letter detection (salutation + letter prose + absence of multi-section resume structure)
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

    if (has_salutation and (cl_phrase_hits or has_signoff) and len(all_resume_sections) <= 1) or (
        len(cl_phrase_hits) >= 2 and len(all_resume_sections) <= 1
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
            {"salutation": has_salutation, "cover_letter_hits": cl_phrase_hits, "resume_sections": sorted(all_resume_sections)},
            [f"Detected correspondence markers ({', '.join(reasons)}) without multi-section resume structure."],
            "non_resume",
        )

    # Signal B3: Job Application / Job Posting detection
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
    if (len(ja_hits) >= 2 and len(all_resume_sections) <= 1) or (
        "job_posting" in section_types and len(all_resume_sections) <= 1
    ):
        return (
            "job_application",
            False,
            0.92,
            f"Classified as job application/posting based on employer/application markers ({', '.join(ja_hits[:3])}).",
            {"job_application_hits": ja_hits, "resume_sections": sorted(all_resume_sections)},
            [f"Detected employer/job posting cues ({', '.join(ja_hits[:3])})."],
            "non_resume",
        )

    # Build Multi-Signal Resume Score & Transparent Classification Evidence
    evidence_list: List[str] = []
    header_like_lines = [l for l in lines[:8] if l.section_type in {"header", "contact"} and l.block_type != "heading"]
    has_header_name_shape = any(
        2 <= len(re.findall(r"[A-Za-z]+", l.text)) <= 5
        and "@" not in l.text
        and not any(ch.isdigit() for ch in l.text)
        and not SALUTATION_RE.match(l.text)
        for l in header_like_lines
    )

    if has_header_name_shape:
        evidence_list.append("Candidate name detected near document header.")
    if "contact" in section_types:
        evidence_list.append("Contact section detected.")
    elif has_contact_hint:
        evidence_list.append("Candidate contact details detected (email, phone, or profile link).")
    if "summary" in section_types:
        evidence_list.append("Profile / Career Summary section detected.")
    if "education" in section_types or (has_degree and has_edu_inst):
        evidence_list.append("Education section or academic degree details detected.")
    if "skills" in section_types or has_tech_signal:
        evidence_list.append("Technical skills detected.")
    if "projects" in section_types:
        evidence_list.append("Project section detected.")
    elif has_role_or_project and bullet_or_table_count > 0:
        evidence_list.append("Project or role experience details detected.")
    if "experience" in section_types:
        evidence_list.append("Work experience / internship section detected.")
    if "certifications" in section_types:
        evidence_list.append("Certifications section detected.")
    if column_count >= 2:
        evidence_list.append("Multi-column resume layout preserved cleanly.")

    # Signal scoring across 4 dimensions (max = 10 pts)
    structure_pts = 0
    if len(all_resume_sections) >= 3:
        structure_pts += 3
    elif len(all_resume_sections) == 2:
        structure_pts += 2
    elif len(all_resume_sections) == 1:
        structure_pts += 1
    if has_header_name_shape:
        structure_pts += 1

    content_pts = 0
    if has_contact_hint:
        content_pts += 1
    if has_degree or has_edu_inst:
        content_pts += 1
    if has_tech_signal:
        content_pts += 1
    if has_role_or_project:
        content_pts += 1

    layout_pts = 0
    if bullet_or_table_count >= 2 or heading_count >= 2:
        layout_pts += 1
    if column_count >= 2:
        layout_pts += 1

    semantic_bonus = 1 if (not has_salutation and not ja_hits and word_count >= 25 and (has_degree or has_tech_signal) and (has_role_or_project or has_contact_hint)) else 0
    total_signal_score = structure_pts + content_pts + layout_pts + semantic_bonus

    is_explicit_cv = bool(
        re.search(r"^\s*(?:curriculum\s+vitae|c\.?\s*v\.?)\s*$", normalized_text, re.IGNORECASE | re.MULTILINE)
        or re.search(r"\bcurriculum\s+vitae\b", lower)
    )
    academic_cv_markers = [
        "publications", "peer-reviewed", "conferences", "research interests",
        "teaching experience", "grants", "fellowships", "dissertation", "thesis",
    ]
    cv_marker_hits = [m for m in academic_cv_markers if m in lower]

    signals = {
        "word_count": word_count,
        "column_count": column_count,
        "heading_count": heading_count,
        "bullet_or_table_count": bullet_or_table_count,
        "section_types": sorted(section_types),
        "core_resume_sections": sorted(resume_core_sections),
        "supporting_resume_sections": sorted(resume_supporting_sections),
        "has_contact_hint": has_contact_hint,
        "has_degree": has_degree or has_edu_inst,
        "has_tech_signal": has_tech_signal,
        "has_role_or_project": has_role_or_project,
        "structure_pts": structure_pts,
        "content_pts": content_pts,
        "layout_pts": layout_pts,
        "total_signal_score": total_signal_score,
    }

    # Verified Resume / CV (works cleanly even when Experience OR Summary OR Contact is omitted!)
    strong_resume = (
        len(all_resume_sections) >= 2
        or (len(resume_core_sections) >= 1 and total_signal_score >= 3)
        or (total_signal_score >= 4 and (has_degree or has_tech_signal or has_contact_hint))
    )

    if strong_resume:
        if is_explicit_cv or len(cv_marker_hits) >= 2:
            ev = "Classified as CV based on multi-signal structure and Curriculum Vitae / academic markers."
            return "cv", True, 0.95, ev, signals, evidence_list, "verified"
        ev = f"Classified as Resume using multi-signal structural and content evidence ({', '.join(sorted(all_resume_sections)) or 'contact/skills/education'})."
        return "resume", True, 0.95, ev, signals, evidence_list, "verified"

    # Uncertain / Borderline potential resume (Req 7: Do NOT automatically reject a potentially valid resume!)
    uncertain_resume = (
        not has_salutation
        and not cl_phrase_hits
        and not ja_hits
        and not marksheet_hits
        and total_signal_score >= 2
        and (has_contact_hint or has_degree or has_tech_signal or has_role_or_project)
    )
    if uncertain_resume:
        doc_t: DocumentType = "cv" if is_explicit_cv else "resume"
        ev = (
            "Document appears to be a minimal or uniquely formatted resume with partial section headings. "
            "Review extracted fields carefully before saving."
        )
        return doc_t, True, 0.65, ev, signals, evidence_list, "uncertain"

    if has_salutation or has_signoff:
        return (
            "cover_letter",
            False,
            0.80,
            "Classified as letter/correspondence rather than a structured resume.",
            signals,
            ["Letter greeting or closing salutation detected without structured resume sections."],
            "non_resume",
        )

    return (
        "other",
        False,
        0.85,
        "Document lacks recognizable resume or CV sections (Contact, Summary, Education, Skills, Projects, or Experience).",
        signals,
        ["Insufficient structural and semantic resume signals."],
        "non_resume",
    )


def analyze_document_structure(
    raw_text: str,
    filename: str = "resume.txt",
    line_meta: Optional[List[Dict[str, Any]]] = None,
    column_count: int = 1,
    page_count: int = 1,
    extraction_method: str = "text",
) -> DocumentStructure:
    """Parse normalized document text & optional layout metadata into ordered sections and document classification."""
    normalized = normalize_document_text(raw_text)
    raw_lines = [ln for ln in normalized.splitlines() if ln.strip()]

    # Align optional layout metadata by line text if counts match
    meta_by_line: List[Dict[str, Any]] = []
    if line_meta and len(line_meta) == len(raw_lines):
        meta_by_line = line_meta
    else:
        meta_by_line = [{} for _ in raw_lines]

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
        meta = meta_by_line[idx] if idx < len(meta_by_line) else {}
        col_idx = int(meta.get("column_index", 0) or 0)
        p_num = int(meta.get("page_number", 1) or 1)
        f_size = float(meta.get("font_size", 0.0) or 0.0)
        is_bold = bool(meta.get("is_bold", False))
        ext_m = str(meta.get("extraction_method", extraction_method) or extraction_method)

        is_bottom_region = total_lines >= 4 and idx >= int(total_lines * 0.60)

        heading_match = _match_section_heading(stripped)
        if heading_match:
            sec_type, sec_name = heading_match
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
                column_index=col_idx,
                page_number=p_num,
                font_size=f_size,
                is_bold=is_bold,
                extraction_method=ext_m,
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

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
                column_index=col_idx,
                page_number=p_num,
                font_size=f_size,
                is_bold=is_bold,
                extraction_method=ext_m,
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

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
                column_index=col_idx,
                page_number=p_num,
                font_size=f_size,
                is_bold=is_bold,
                extraction_method=ext_m,
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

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
                column_index=col_idx,
                page_number=p_num,
                font_size=f_size,
                is_bold=is_bold,
                extraction_method=ext_m,
            )
            parsed_lines.append(doc_line)
            current_sec_lines.append(doc_line)
            continue

        if re.match(r"^(?:•|-|\*|\+|\d+[.)])\s+", stripped):
            block_type = "bullet"
        elif "|" in stripped and stripped.count("|") >= 1 and not EMAIL_HINT_RE.search(stripped) and not URL_HINT_RE.search(stripped):
            block_type = "table_row"
        elif EMAIL_HINT_RE.search(stripped) or URL_HINT_RE.search(stripped) or re.match(
            r"^(?:email|e-mail|phone|mobile|tel|contact|location|address|dob|date\s+of\s+birth|linkedin|github|leetcode)\s*[:\-]",
            stripped,
            re.IGNORECASE,
        ):
            block_type = "contact_line"
        else:
            block_type = "paragraph"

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
            column_index=col_idx,
            page_number=p_num,
            font_size=f_size,
            is_bold=is_bold,
            extraction_method=ext_m,
        )
        parsed_lines.append(doc_line)
        current_sec_lines.append(doc_line)

    flush_section(max(0, total_lines - 1))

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

    doc_type, allow_autofill, doc_conf, doc_evidence, signals, evidence_list, class_status = classify_document_type(
        normalized, parsed_lines, sections, filename=filename, column_count=column_count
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
        classification_evidence=evidence_list,
        classification_status=class_status,
        column_count=column_count,
        page_count=page_count,
        extraction_method=extraction_method,
    )
