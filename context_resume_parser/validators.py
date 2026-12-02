"""Stage 4: Strict validation rules, email/phone/URL checks, skill filtering, and evidence verification."""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

import phonenumbers
from email_validator import EmailNotValidError, validate_email

from .schemas import ConfidenceLevel

# Canonical technical skills taxonomy organized by category
SKILL_TAXONOMY: Dict[str, Dict[str, str]] = {
    # Programming Languages
    "python": ("Python", "Programming Language"),
    "java": ("Java", "Programming Language"),
    "javascript": ("JavaScript", "Programming Language"),
    "typescript": ("TypeScript", "Programming Language"),
    "c++": ("C++", "Programming Language"),
    "cpp": ("C++", "Programming Language"),
    "c#": ("C#", "Programming Language"),
    "golang": ("Go", "Programming Language"),
    "go": ("Go", "Programming Language"),
    "c": ("C", "Programming Language"),
    "r": ("R", "Programming Language"),
    "rust": ("Rust", "Programming Language"),
    "kotlin": ("Kotlin", "Programming Language"),
    "swift": ("Swift", "Programming Language"),
    "dart": ("Dart", "Programming Language"),
    "scala": ("Scala", "Programming Language"),
    "ruby": ("Ruby", "Programming Language"),
    "php": ("PHP", "Programming Language"),
    "sql": ("SQL", "Database & Query"),
    "bash": ("Bash", "Scripting & Shell"),
    "powershell": ("PowerShell", "Scripting & Shell"),
    "matlab": ("MATLAB", "Scientific Computing"),
    "julia": ("Julia", "Programming Language"),
    "html": ("HTML", "Web Technology"),
    "html5": ("HTML5", "Web Technology"),
    "css": ("CSS", "Web Technology"),
    "css3": ("CSS3", "Web Technology"),
    # Web & Backend Frameworks
    "react": ("React", "Frontend Framework"),
    "react.js": ("React", "Frontend Framework"),
    "reactjs": ("React", "Frontend Framework"),
    "react native": ("React Native", "Mobile Framework"),
    "next.js": ("Next.js", "Frontend Framework"),
    "nextjs": ("Next.js", "Frontend Framework"),
    "vue": ("Vue.js", "Frontend Framework"),
    "vue.js": ("Vue.js", "Frontend Framework"),
    "angular": ("Angular", "Frontend Framework"),
    "svelte": ("Svelte", "Frontend Framework"),
    "tailwind": ("Tailwind CSS", "CSS Framework"),
    "tailwind css": ("Tailwind CSS", "CSS Framework"),
    "bootstrap": ("Bootstrap", "CSS Framework"),
    "node.js": ("Node.js", "Backend Runtime"),
    "nodejs": ("Node.js", "Backend Runtime"),
    "express": ("Express.js", "Backend Framework"),
    "express.js": ("Express.js", "Backend Framework"),
    "fastapi": ("FastAPI", "Backend Framework"),
    "django": ("Django", "Backend Framework"),
    "flask": ("Flask", "Backend Framework"),
    "spring": ("Spring Boot", "Backend Framework"),
    "spring boot": ("Spring Boot", "Backend Framework"),
    "graphql": ("GraphQL", "API Technology"),
    "rest api": ("REST APIs", "API Technology"),
    "rest apis": ("REST APIs", "API Technology"),
    "restful api": ("REST APIs", "API Technology"),
    "restful apis": ("REST APIs", "API Technology"),
    "grpc": ("gRPC", "API Technology"),
    "websocket": ("WebSockets", "API Technology"),
    "json": ("JSON", "Data Format"),
    # AI / ML / Data Science
    "machine learning": ("Machine Learning", "AI & ML"),
    "deep learning": ("Deep Learning", "AI & ML"),
    "artificial intelligence": ("Artificial Intelligence", "AI & ML"),
    "large language models": ("Large Language Models", "AI & ML"),
    "large language model": ("Large Language Models", "AI & ML"),
    "llms": ("Large Language Models", "AI & ML"),
    "llm": ("Large Language Models", "AI & ML"),
    "natural language processing": ("Natural Language Processing", "AI & ML"),
    "nlp": ("NLP", "AI & ML"),
    "computer vision": ("Computer Vision", "AI & ML"),
    "generative ai": ("Generative AI", "AI & ML"),
    "genai": ("Generative AI", "AI & ML"),
    "rag": ("RAG", "AI & ML"),
    "langchain": ("LangChain", "AI & ML"),
    "langgraph": ("LangGraph", "AI & ML"),
    "pytorch": ("PyTorch", "AI & ML"),
    "tensorflow": ("TensorFlow", "AI & ML"),
    "keras": ("Keras", "AI & ML"),
    "scikit-learn": ("Scikit-learn", "AI & ML"),
    "sklearn": ("Scikit-learn", "AI & ML"),
    "xgboost": ("XGBoost", "AI & ML"),
    "lightgbm": ("LightGBM", "AI & ML"),
    "huggingface": ("Hugging Face", "AI & ML"),
    "hugging face": ("Hugging Face", "AI & ML"),
    "transformers": ("Transformers", "AI & ML"),
    "spacy": ("spaCy", "AI & ML"),
    "nltk": ("NLTK", "AI & ML"),
    "opencv": ("OpenCV", "Computer Vision"),
    "faiss": ("FAISS", "Vector Database"),
    "pinecone": ("Pinecone", "Vector Database"),
    "chromadb": ("ChromaDB", "Vector Database"),
    "chroma db": ("ChromaDB", "Vector Database"),
    "pandas": ("Pandas", "Data Engineering & Analytics"),
    "numpy": ("NumPy", "Data Engineering & Analytics"),
    "scipy": ("SciPy", "Data Engineering & Analytics"),
    "matplotlib": ("Matplotlib", "Data Visualization"),
    "seaborn": ("Seaborn", "Data Visualization"),
    "plotly": ("Plotly", "Data Visualization"),
    "tableau": ("Tableau", "Data Visualization"),
    "power bi": ("Power BI", "Data Visualization"),
    "microsoft excel": ("Microsoft Excel", "Data Analytics"),
    "ms excel": ("Microsoft Excel", "Data Analytics"),
    "excel": ("Microsoft Excel", "Data Analytics"),
    "google colab": ("Google Colab", "Developer Tools"),
    "colab": ("Google Colab", "Developer Tools"),
    "vs code": ("VS Code", "Developer Tools"),
    "vscode": ("VS Code", "Developer Tools"),
    "visual studio code": ("VS Code", "Developer Tools"),
    "jupyter": ("Jupyter Notebook", "Developer Tools"),
    "jupyter notebook": ("Jupyter Notebook", "Developer Tools"),
    "spss": ("SPSS", "Statistical Analysis"),
    "pyspark": ("PySpark", "Big Data"),
    "spark": ("Apache Spark", "Big Data"),
    "apache spark": ("Apache Spark", "Big Data"),
    "hadoop": ("Hadoop", "Big Data"),
    "kafka": ("Apache Kafka", "Data Streaming"),
    "airflow": ("Apache Airflow", "Data Orchestration"),
    # Databases
    "database management": ("Database Management", "Database"),
    "database management system": ("Database Management", "Database"),
    "database management systems": ("Database Management", "Database"),
    "dbms": ("Database Management", "Database"),
    "postgresql": ("PostgreSQL", "Database"),
    "postgres": ("PostgreSQL", "Database"),
    "mysql": ("MySQL", "Database"),
    "sqlite": ("SQLite", "Database"),
    "mongodb": ("MongoDB", "Database"),
    "redis": ("Redis", "Database"),
    "elasticsearch": ("Elasticsearch", "Database"),
    "oracle": ("Oracle DB", "Database"),
    "firebase": ("Firebase", "Cloud & Database"),
    "supabase": ("Supabase", "Cloud & Database"),
    "bigquery": ("BigQuery", "Data Warehouse"),
    "snowflake": ("Snowflake", "Data Warehouse"),
    # Cloud & DevOps
    "aws": ("AWS", "Cloud Platform"),
    "amazon web services": ("AWS", "Cloud Platform"),
    "azure": ("Microsoft Azure", "Cloud Platform"),
    "gcp": ("Google Cloud Platform", "Cloud Platform"),
    "google cloud": ("Google Cloud Platform", "Cloud Platform"),
    "docker": ("Docker", "DevOps & Containers"),
    "kubernetes": ("Kubernetes", "DevOps & Containers"),
    "k8s": ("Kubernetes", "DevOps & Containers"),
    "terraform": ("Terraform", "Infrastructure as Code"),
    "ansible": ("Ansible", "DevOps"),
    "jenkins": ("Jenkins", "CI/CD"),
    "github actions": ("GitHub Actions", "CI/CD"),
    "ci/cd": ("CI/CD", "DevOps"),
    "linux": ("Linux", "Operating Systems"),
    "git": ("Git", "Version Control"),
    "github": ("GitHub", "Version Control"),
    "gitlab": ("GitLab", "Version Control"),
    "nginx": ("Nginx", "Web Server"),
    "prometheus": ("Prometheus", "Observability"),
    "grafana": ("Grafana", "Observability"),
    # Mobile, Security, Design, Blockchain
    "flutter": ("Flutter", "Mobile Framework"),
    "android": ("Android", "Mobile Development"),
    "android studio": ("Android Studio", "Mobile Development"),
    "ios": ("iOS", "Mobile Development"),
    "xcode": ("Xcode", "Mobile Development"),
    "swiftui": ("SwiftUI", "Mobile Framework"),
    "figma": ("Figma", "UI/UX Design"),
    "adobe xd": ("Adobe XD", "UI/UX Design"),
    "photoshop": ("Adobe Photoshop", "Design Tools"),
    "illustrator": ("Adobe Illustrator", "Design Tools"),
    "ui/ux": ("UI/UX Design", "Design"),
    "wireframing": ("Wireframing", "UI/UX Design"),
    "penetration testing": ("Penetration Testing", "Cybersecurity"),
    "owasp": ("OWASP", "Cybersecurity"),
    "wireshark": ("Wireshark", "Cybersecurity"),
    "cryptography": ("Cryptography", "Cybersecurity"),
    "solidity": ("Solidity", "Blockchain"),
    "ethereum": ("Ethereum", "Blockchain"),
    "web3": ("Web3", "Blockchain"),
    "pytest": ("Pytest", "Testing"),
    "jest": ("Jest", "Testing"),
    "selenium": ("Selenium", "Testing"),
    "playwright": ("Playwright", "Testing"),
    "pydantic": ("Pydantic", "Python Libraries"),
    "sqlalchemy": ("SQLAlchemy", "ORM"),
    "streamlit": ("Streamlit", "Data Apps"),
    "autocad": ("AutoCAD", "Engineering CAD"),
    "bls": ("BLS", "Clinical Certification"),
    "acls": ("ACLS", "Clinical Certification"),
}

# Skills that are also ordinary English words — require either explicit Skills section
# OR explicit technical context / capitalization / adjacent tech terms.
AMBIGUOUS_ENGLISH_SKILLS: Set[str] = {
    "go", "c", "r", "swift", "spring", "express", "spark", "rust", "flask",
    "react", "airflow", "make", "dash", "next", "nest", "ruby", "julia", "dart",
    "scala", "android", "oracle", "excel", "transformers",
}

ORDINARY_ENGLISH_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "done", "for", "from", "good", "great", "had", "has", "have",
    "having", "he", "her", "here", "his", "how", "i", "in", "into", "is", "it", "its",
    "just", "know", "knowledge", "like", "made", "make", "many", "may", "me", "more",
    "most", "my", "new", "no", "not", "now", "of", "on", "one", "only", "or", "other",
    "our", "out", "over", "own", "please", "she", "should", "so", "some", "strong",
    "such", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "up", "use", "used", "using",
    "very", "was", "we", "well", "were", "what", "when", "where", "which", "who",
    "will", "with", "work", "worked", "working", "works", "would", "you", "your",
    "team", "project", "projects", "company", "college", "university", "school",
    "experience", "experiences", "education", "skills", "skill", "summary", "objective",
    "career", "resume", "cv", "candidate", "applicant", "position", "role", "title",
    "developed", "built", "designed", "managed", "created", "led", "engineered",
    "implemented", "achieved", "improved", "increased", "reduced", "responsible",
    "responsibilities", "duties", "ability", "able", "fast", "learner", "motivated",
    "passionate", "enthusiastic", "detail", "oriented", "communication", "problem",
    "solving", "management", "system", "systems", "application", "applications",
    "software", "hardware", "technology", "technologies", "tools", "language", "languages",
    "framework", "frameworks", "database", "databases", "year", "years", "month", "months",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "dear", "hiring", "manager", "sir", "madam",
    "sincerely", "regards", "best", "thank", "thanks", "hello", "hi", "etc",
}

NON_CANDIDATE_EMAIL_PREFIXES: Set[str] = {
    "hr", "careers", "career", "jobs", "job", "recruiting", "recruitment", "talent",
    "hiring", "apply", "internships", "internship", "support", "customersupport",
    "helpdesk", "info", "contact", "admin", "administrator", "noreply", "no-reply",
    "donotreply", "admissions", "placement", "placements", "office", "enquiry",
    "inquiry", "sales", "billing", "press", "media", "feedback", "hello", "team",
}

RESERVED_GITHUB_PATHS: Set[str] = {
    "features", "topics", "explore", "about", "pricing", "login", "signup",
    "settings", "marketplace", "orgs", "sponsors", "trending", "collections",
}

RESERVED_LEETCODE_PATHS: Set[str] = {
    "problemset", "problems", "explore", "contest", "discuss", "interview",
    "store", "subscribe", "accounts", "studyplan", "company", "tag",
}

NON_NAME_TITLES: Set[str] = {
    "resume", "curriculum vitae", "cv", "profile", "contact", "contact information",
    "contact details", "personal details", "personal information", "personal profile",
    "candidate profile", "summary", "objective", "career objective", "professional summary",
    "profile summary", "about me", "personal statement", "software engineer",
    "senior software engineer", "junior software engineer", "software developer",
    "full stack developer", "full-stack developer", "fullstack developer",
    "frontend developer", "front-end developer", "backend developer", "back-end developer",
    "web developer", "mobile developer", "android developer", "ios developer",
    "data scientist", "data analyst", "data engineer", "machine learning engineer",
    "ai engineer", "ml engineer", "devops engineer", "cloud engineer", "site reliability engineer",
    "ui ux designer", "ui/ux designer", "product designer", "graphic designer",
    "product manager", "project manager", "business analyst", "research assistant",
    "teaching assistant", "intern", "student", "candidate", "fresher", "applicant",
    "education", "experience", "work experience", "projects", "skills", "technical skills",
    "certifications", "achievements", "publications", "references", "declaration",
    "bio data", "biodata", "portfolio", "cover letter", "job description", "job application",
    "dear hiring manager", "dear sir", "dear madam", "hiring manager", "talent acquisition",
}

ORG_OR_SCHOOL_HINTS: Set[str] = {
    "university", "college", "institute", "school", "academy", "polytechnic",
    "iit", "nit", "iiit", "bits", "inc", "ltd", "llc", "corp", "corporation",
    "technologies", "solutions", "systems", "services", "consulting", "labs",
    "studios", "ventures", "pvt", "private", "limited", "hospital", "clinic",
    "department", "faculty", "engineering", "science", "sciences", "computer",
}


def validate_email_syntax(email: str) -> Tuple[bool, str, List[str]]:
    """Validate email address syntax strictly without requiring network DNS lookups."""
    if not email:
        return False, "", ["email:empty"]
    cleaned = email.strip().rstrip(".,;:)>]}")
    try:
        info = validate_email(cleaned, check_deliverability=False)
        normalized = info.normalized.lower()
        return True, normalized, ["email_validator:valid_syntax"]
    except EmailNotValidError as exc:
        return False, cleaned.lower(), [f"email_validator:invalid:{exc}"]


def is_role_based_non_candidate_email(email: str) -> Tuple[bool, str]:
    """Check if email local-part indicates HR, recruitment, company info, or support."""
    if "@" not in email:
        return False, ""
    local = email.split("@", 1)[0].lower().strip()
    local_clean = re.sub(r"[^a-z0-9\-]", "", local)
    if local in NON_CANDIDATE_EMAIL_PREFIXES or local_clean in NON_CANDIDATE_EMAIL_PREFIXES:
        return True, f"Role-based non-candidate address prefix ('{local}@')"
    for prefix in ("hr.", "hr_", "careers.", "recruiting.", "talent.", "support.", "noreply"):
        if local.startswith(prefix):
            return True, f"Role-based non-candidate address prefix ('{local}@')"
    return False, ""


def looks_like_non_phone_number(raw: str, line_text: str) -> Optional[str]:
    """Reject dates, year ranges, PIN codes, salaries, CGPA, and IDs misread as phones."""
    s = raw.strip()
    # Date formats like 2008-07-04, 12/05/2026, 2020-2024
    if re.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$", s) or re.match(r"^\d{1,2}[-/.]\d{1,2}[-/.]\d{4}$", s):
        return "Matches calendar date format rather than phone number"
    if re.match(r"^(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2}$", s):
        return "Matches year range rather than phone number"
    # Bare 4-8 digit numbers without formatting or country code are usually years/PINs
    digits = re.sub(r"\D", "", s)
    if len(digits) < 10 or len(digits) > 15:
        return f"Digit count ({len(digits)}) outside valid international phone range (10-15)"
    # All same digits
    if len(set(digits)) <= 2:
        return "Repeated/placeholder digit sequence"
    # Salary / currency context
    if re.search(rf"(?:\$|₹|€|£|inr|usd|salary|ctc|stipend)\s*{re.escape(s)}", line_text, re.IGNORECASE):
        return "Appears in salary/currency context"
    return None


def validate_phone_candidate(
    raw_phone: str, default_regions: Tuple[str, ...] = ("IN", "US", "GB")
) -> Dict[str, Any]:
    """Validate phone candidate using Google phonenumbers library + structural checks."""
    cleaned = raw_phone.strip().rstrip(".,;:)")
    reject_reason = looks_like_non_phone_number(cleaned, cleaned)
    if reject_reason:
        return {
            "accepted": False,
            "strict_valid": False,
            "possible": False,
            "country_code": None,
            "e164": None,
            "display": cleaned,
            "number_type": "REJECTED",
            "checks": [f"phone:rejected:{reject_reason}"],
        }

    regions_to_try: List[Optional[str]] = [None] if (cleaned.startswith("+") or cleaned.startswith("00")) else list(default_regions)
    best_valid: Optional[Dict[str, Any]] = None
    best_possible: Optional[Dict[str, Any]] = None

    for region in regions_to_try:
        try:
            parsed = phonenumbers.parse(cleaned, region)
        except phonenumbers.NumberParseException:
            continue

        is_possible = phonenumbers.is_possible_number(parsed)
        is_valid = phonenumbers.is_valid_number(parsed)
        num_type = phonenumbers.number_type(parsed)

        # Reject toll-free, premium rate, UAN, shared cost, pager, voicemail
        disallowed_types = {
            phonenumbers.PhoneNumberType.TOLL_FREE,
            phonenumbers.PhoneNumberType.PREMIUM_RATE,
            phonenumbers.PhoneNumberType.SHARED_COST,
            phonenumbers.PhoneNumberType.VOICEMAIL,
            phonenumbers.PhoneNumberType.PAGER,
            phonenumbers.PhoneNumberType.UAN,
        }
        if num_type in disallowed_types:
            return {
                "accepted": False,
                "strict_valid": False,
                "possible": False,
                "country_code": f"+{parsed.country_code}",
                "e164": None,
                "display": cleaned,
                "number_type": str(num_type),
                "checks": [f"phone:rejected_disallowed_type:{num_type}"],
            }

        e164 = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
        type_name = {
            phonenumbers.PhoneNumberType.MOBILE: "MOBILE",
            phonenumbers.PhoneNumberType.FIXED_LINE: "FIXED_LINE",
            phonenumbers.PhoneNumberType.FIXED_LINE_OR_MOBILE: "FIXED_LINE_OR_MOBILE",
        }.get(num_type, "UNKNOWN")

        info = {
            "accepted": True,
            "strict_valid": is_valid,
            "possible": is_possible,
            "country_code": f"+{parsed.country_code}" if parsed.country_code else None,
            "e164": e164,
            "display": cleaned,
            "number_type": type_name,
            "checks": [
                f"phonenumbers:country=+{parsed.country_code}",
                f"phonenumbers:type={type_name}",
                "phonenumbers:strict_valid" if is_valid else "phonenumbers:possible_format",
            ],
        }

        if is_valid:
            best_valid = info
            break
        if is_possible and best_possible is None:
            best_possible = info

    if best_valid:
        return best_valid
    if best_possible:
        digits = re.sub(r"\D", "", cleaned)
        if 10 <= len(digits) <= 13:
            return best_possible

    return {
        "accepted": False,
        "strict_valid": False,
        "possible": False,
        "country_code": None,
        "e164": None,
        "display": cleaned,
        "number_type": "INVALID",
        "checks": ["phonenumbers:invalid_format"],
    }


def validate_github_candidate(raw: str) -> Optional[str]:
    """Normalize and validate a GitHub profile URL or handle."""
    if not raw:
        return None
    m = re.search(r"(?:https?://)?(?:www\.)?github\.com/([a-zA-Z0-9](?:[a-zA-Z0-9]|-(?=[a-zA-Z0-9])){0,38})(?:/([a-zA-Z0-9._-]+))?", raw, re.IGNORECASE)
    if m:
        user = m.group(1).strip().rstrip("/.")
        if user.lower() not in RESERVED_GITHUB_PATHS:
            return f"https://github.com/{user}"
        return None
    m2 = re.search(r"\bgithub\b\s*[:\-]\s*@?([a-zA-Z0-9](?:[a-zA-Z0-9]|-(?=[a-zA-Z0-9])){1,38})", raw, re.IGNORECASE)
    if m2:
        user = m2.group(1).strip()
        if user.lower() not in {"profile", "link", "url", "repo", "account", "none", "na", "n/a"} and user.lower() not in RESERVED_GITHUB_PATHS:
            return f"https://github.com/{user}"
    return None


def validate_linkedin_candidate(raw: str) -> Optional[str]:
    """Normalize and validate a personal LinkedIn profile URL (excluding /company/ pages)."""
    if not raw:
        return None
    m = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/([a-zA-Z0-9_.\-]{2,60})", raw, re.IGNORECASE)
    if m:
        slug = m.group(1).strip().rstrip("/.")
        return f"https://www.linkedin.com/in/{slug}"
    if "/company/" in raw.lower():
        return None
    m2 = re.search(r"\blinkedin\b\s*[:\-]\s*(?:in/|@)?([a-zA-Z0-9_\-]{3,60})", raw, re.IGNORECASE)
    if m2:
        slug = m2.group(1).strip()
        if slug.lower() not in {"profile", "link", "url", "account", "none", "na", "n/a"}:
            return f"https://www.linkedin.com/in/{slug}"
    return None


def validate_leetcode_candidate(raw: str) -> Optional[str]:
    """Normalize and validate a personal LeetCode profile URL or handle."""
    if not raw:
        return None
    m = re.search(
        r"(?:https?://)?(?:www\.)?leetcode\.com/(?:u/)?([a-zA-Z0-9_.\-]{2,40})",
        raw,
        re.IGNORECASE,
    )
    if m:
        handle = m.group(1).strip().rstrip("/.")
        if handle.lower() not in RESERVED_LEETCODE_PATHS:
            return f"https://leetcode.com/u/{handle}"
        return None
    m2 = re.search(r"\bleetcode\b\s*[:\-]\s*(?:u/|@)?([a-zA-Z0-9_.\-]{2,40})", raw, re.IGNORECASE)
    if m2:
        handle = m2.group(1).strip()
        if handle.lower() not in {"profile", "link", "url", "account", "none", "na", "n/a"} and handle.lower() not in RESERVED_LEETCODE_PATHS:
            return f"https://leetcode.com/u/{handle}"
    return None


def clean_person_name_candidate(raw: str) -> str:
    """Normalize whitespace and capitalization while preserving single-letter initials."""
    cleaned = re.sub(r"[^A-Za-z\s.'\-]", " ", raw or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    words = [w for w in cleaned.split() if w]
    formatted: List[str] = []
    for w in words:
        if len(w) == 1 or (len(w) == 2 and w.endswith(".")):
            formatted.append(w.upper())
        elif w.isupper() or w.islower():
            formatted.append(w.capitalize())
        else:
            formatted.append(w)
    return " ".join(formatted)


def is_plausible_candidate_name(raw: str) -> Tuple[bool, str]:
    """Validate whether a string is plausibly a person's name rather than a title, greeting, or org."""
    if not raw or any(ch.isdigit() for ch in raw) or "@" in raw or "http" in raw.lower() or ".com" in raw.lower():
        return False, "Contains digits, email, or URL markers"

    cleaned = re.sub(r"[^A-Za-z\s.'\-]", " ", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 50:
        return False, "Invalid character length for a person name"

    lower = cleaned.lower()
    if lower in NON_NAME_TITLES or any(lower == t for t in NON_NAME_TITLES):
        return False, f"Matches non-name section or job title ('{cleaned}')"

    words = [w for w in cleaned.split() if w]
    if not (2 <= len(words) <= 4):
        return False, f"Unexpected word count ({len(words)}) for candidate name"

    # Reject if any word is an organization/college keyword or technical skill
    lower_words = [w.strip(".").lower() for w in words]
    if any(w in ORG_OR_SCHOOL_HINTS for w in lower_words):
        return False, "Contains organization or educational institution keyword"

    if any(w in {"in", "at", "for", "with", "and", "the", "of", "to", "on", "by", "is", "an", "a", "from", "dear", "mr", "ms", "mrs", "dr", "prof", "sir", "madam", "hiring", "manager", "recruiter", "interviewer", "seeking", "aspiring", "motivated", "passionate", "experienced"} for w in lower_words):
        return False, "Contains greeting, title, or prose stopword"

    if any(w in {"github", "linkedin", "leetcode", "hackerrank", "codechef", "codeforces", "kaggle", "portfolio", "profile", "link", "url", "website", "resume", "cv", "contact", "email", "phone", "mobile", "address", "location", "skills", "projects", "education", "certifications", "achievements", "languages", "hobbies", "interests", "summary", "objective"} for w in lower_words):
        return False, "Contains platform, contact label, or resume heading keyword"

    if any(w in SKILL_TAXONOMY for w in lower_words) and len(lower_words) <= 3:
        # e.g., "Machine Learning" or "Python Developer"
        if lower in SKILL_TAXONOMY or any(w in {"python", "java", "react", "sql", "aws", "docker", "machine", "artificial", "deep", "data", "full", "front", "back", "web"} for w in lower_words):
            return False, "Matches technical skill or role phrase"

    return True, "Valid person name morphology"


def validate_skill_in_context(skill_key: str, context_line: str, section_type: str) -> bool:
    """Ensure ordinary English homographs are only accepted as technical skills with technical context."""
    key = skill_key.lower().strip()
    if key not in SKILL_TAXONOMY:
        return False

    if key not in AMBIGUOUS_ENGLISH_SKILLS:
        return True

    # Inside explicit skills section, short technical list tokens are legitimate
    if section_type == "skills":
        # Guard against prose sentences even inside skills section
        if len(context_line.split()) <= 18 or "," in context_line or "|" in context_line or ":" in context_line:
            return True

    # Outside Skills section: require explicit technical syntax or co-occurring tech context
    if key == "go":
        return bool(re.search(r"\b(?:golang|go\s+lang|go\s+programming)\b|(?:\bGo\b(?:\s*[,/|]|\s+(?:API|backend|microservice|service)))", context_line))
    if key == "c":
        return bool(re.search(r"\bC\s*/\s*C\+\+|\bC\s+programming\b|\bC,\s*(?:C\+\+|Python|Java)", context_line))
    if key == "r":
        return bool(re.search(r"\bRStudio\b|\bR\s+programming\b|\bR,\s*(?:Python|SQL|SAS)", context_line))
    if key == "express":
        return bool(re.search(r"\bExpress\.js\b|\bExpressJS\b|\bNode\.js\s*(?:&|/|and|,)\s*Express\b|\bMERN\b", context_line, re.IGNORECASE))
    if key == "spring":
        return bool(re.search(r"\bSpring\s*Boot\b|\bSpring\s+Framework\b|\bJava\s*(?:&|/|and|,)\s*Spring\b", context_line, re.IGNORECASE))
    if key == "spark":
        return bool(re.search(r"\bApache\s+Spark\b|\bPySpark\b|\bSpark\s+SQL\b|\bHadoop\s*(?:&|/|and|,)\s*Spark\b", context_line, re.IGNORECASE))
    if key == "flask":
        return bool(re.search(r"\bFlask\b", context_line) and re.search(r"\b(?:python|api|backend|django|fastapi|web|server|rest)\b", context_line, re.IGNORECASE))
    if key == "react":
        return bool(re.search(r"\bReact(?:\.js|JS)?\b", context_line) and (
            "React" in context_line or re.search(r"\b(?:frontend|node|typescript|javascript|redux|next|tailwind|web|ui)\b", context_line, re.IGNORECASE)
        ))
    if key == "swift":
        return bool(re.search(r"\bSwiftUI\b|\bSwift\b.*\b(?:ios|xcode|uikit|apple|mobile|app)\b|\b(?:ios|xcode)\b.*\bSwift\b", context_line, re.IGNORECASE))
    if key == "rust":
        return bool(re.search(r"\bRust\b.*\b(?:cargo|tokio|systems|webassembly|wasm|c\+\+)\b", context_line, re.IGNORECASE))
    if key == "android":
        return bool(re.search(r"\bAndroid\b", context_line))
    if key == "oracle":
        return bool(re.search(r"\bOracle\s+(?:DB|Database|SQL|Cloud)\b", context_line, re.IGNORECASE))
    if key == "excel":
        return bool(re.search(r"\b(?:MS|Microsoft)\s+Excel\b|\bExcel\b.*\b(?:SQL|Tableau|Power\s*BI|VBA|pivot)\b", context_line, re.IGNORECASE))
    if key == "transformers":
        return bool(re.search(r"\b(?:Hugging\s*Face|BERT|GPT|LLM|NLP|PyTorch|TensorFlow)\b", context_line, re.IGNORECASE))

    # Other ambiguous homographs require explicit tech neighborhood
    return bool(re.search(r"[,/|]|\b(?:framework|library|api|backend|frontend|sdk|programming|stack)\b", context_line, re.IGNORECASE))


def verify_evidence_grounding(value: Any, evidence: Optional[str], normalized_text: str) -> bool:
    """Confirm that an extracted value and its evidence actually exist in the source document."""
    if value is None or value == "" or not evidence:
        return False

    norm_doc = re.sub(r"\s+", " ", normalized_text).lower()
    norm_ev = re.sub(r"\s+", " ", evidence).lower()

    # Check if either the verbatim quote portion or value appears in document
    val_str = str(value).strip().lower()
    if val_str in norm_doc:
        return True

    # For formatted URLs or normalized numbers, check digits or handle slug
    if val_str.startswith("https://github.com/"):
        slug = val_str.rsplit("/", 1)[-1]
        return slug in norm_doc
    if val_str.startswith("https://www.linkedin.com/"):
        slug = val_str.rsplit("/", 1)[-1]
        return slug in norm_doc
    if val_str.startswith("https://leetcode.com/"):
        slug = val_str.rsplit("/", 1)[-1]
        return slug in norm_doc
    digits = re.sub(r"\D", "", val_str)
    if len(digits) >= 10:
        doc_digits = re.sub(r"\D", "", normalized_text)
        return digits in doc_digits or digits[-10:] in doc_digits

    # Check longest quoted segment in evidence
    quoted = re.findall(r"['\"]([^'\"]{3,})['\"]", norm_ev)
    return any(q in norm_doc for q in quoted)


def confidence_from_rubric(
    is_valid_format: bool,
    contextual_strength: str,  # "strong", "incomplete", "weak"
    is_ambiguous: bool = False,
) -> Tuple[ConfidenceLevel, float]:
    """Compute deterministic confidence level and rubric score (never arbitrary LLM percentages)."""
    if is_ambiguous:
        return "low", 0.35
    if not is_valid_format:
        return "low", 0.25
    if contextual_strength == "strong":
        return "high", 0.95
    if contextual_strength == "incomplete":
        return "medium", 0.65
    return "low", 0.35
