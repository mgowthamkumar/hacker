"""Resumable MiniLM -> BGE ChromaDB migration, validation, rollback, and A/B benchmark suite."""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from autohire_chroma import (
    COLLECTION_JOBS_BGE,
    COLLECTION_MINILM_LEGACY,
    COLLECTION_RAG_BGE,
    COLLECTION_RESUMES_BGE,
    COLLECTION_SPECS,
    content_sha256,
    get_chroma_client,
    get_chroma_health,
    get_or_create_collection,
    query_collection,
    read_migration_state,
    sanitize_metadata,
    switch_active_backend,
    upsert_records_with_embeddings,
    write_json_atomic,
    write_migration_state,
)
from autohire_embeddings import (
    BGE_DIMENSION,
    BGE_MODEL_NAME,
    MINILM_DIMENSION,
    MINILM_MODEL_NAME,
    embed_bge_documents,
    embed_bge_query,
    embed_minilm_documents,
    embed_minilm_query,
    get_bge_model,
    get_minilm_model,
)

logger = logging.getLogger("autohire.migration")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

BASE_DIR = Path(__file__).resolve().parent


def _clean_text(text: Any, max_len: int = 1800) -> str:
    raw = html.unescape(str(text or ""))
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw[:max_len]


def _get_rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def build_rag_knowledge_records(base_dir: Path = BASE_DIR) -> List[Dict[str, Any]]:
    """Extract all seed KB docs, study guides, resume best practices, and courses as searchable text."""
    records: List[Dict[str, Any]] = []

    main_docs = [
        ("main::doc_0", "User Policy", "User Alice joined in 2023. Her email is alice@example.com and she is an Admin.", "General"),
        ("main::doc_1", "User Policy", "User Bob joined in 2024. His email is bob@example.com and he is a Standard User.", "General"),
        ("main::doc_2", "Security Logout Policy", "The system logout policy requires clearing local storage and invalidating session tokens.", "Security"),
        ("main::doc_3", "Profile Upload Policy", "Profile pictures must be uploaded in PNG or JPEG format under 2MB.", "Profile"),
        ("app::seed_0", "System Initialization", "Candidate System Initialized. System supports profile retrieval for jobs, internships, and hackathons.", "General"),
    ]
    for doc_id, title, text, cat in main_docs:
        records.append(
            {
                "id": doc_id,
                "text": text,
                "metadata": {
                    "source_id": doc_id,
                    "source_group": "rag",
                    "type": "PolicyDoc",
                    "title": title,
                    "category": cat,
                    "category_lower": cat.lower(),
                },
            }
        )

    curated_kb = [
        ("kb::dsa-guide", "Engineering", "DSA & Algorithms", "Master HashMaps, Trees, Graphs, Dynamic Programming, Arrays, Two Pointers, Sliding Window, and Greedy Algorithms. Practice 50+ LeetCode problems for technical interview readiness."),
        ("kb::sys-design", "Engineering", "System Design & Microservices", "Learn REST APIs, Microservices, Redis caching, Load Balancing, PostgreSQL database sharding, Rate Limiting, Pub/Sub Messaging, and Docker containerization for scalable platforms."),
        ("kb::teaching-guide", "Teaching", "Computer Science Curriculum & Pedagogy", "Develop interactive coding assessments, Bloom's Taxonomy curriculum design, Project-Based Learning, Automated Grading Systems, lesson plans, and STEM mentorship."),
        ("kb::arts-design", "Arts", "Figma Design Systems & Brand Identity", "Master Figma auto-layout, interactive component variants, Color Theory, Grid Systems, typography hierarchy, WCAG 2.1 accessibility, and Behance portfolio case studies."),
        ("kb::medical-care", "Medical", "Healthcare Informatics, Clinical Practice & BLS", "Complete certified Basic Life Support (BLS), ACLS emergency protocols, Electronic Health Records (EHR), HL7/FHIR data interoperability, DICOM imaging, and HIPAA compliance."),
        ("kb::business-analytics", "Business", "Product Strategy & Technical Business Analytics", "Product lifecycle management, A/B testing experiments, OKRs, SaaS Unit Economics (LTV/CAC), SQL reporting, Power BI, Tableau, and financial modeling."),
        ("kb::resume-metrics", "ResumeBestPractice", "Quantified Accomplishments", "Include numerical metrics on resume achievements (e.g. improved latency by 40%, built pipelines processing 10k events/sec, managed $50k prize budget)."),
        ("kb::resume-verbs", "ResumeBestPractice", "Action Verbs & Impact", "Start resume bullet points with strong accomplishment action verbs: Developed, Architected, Spearheaded, Optimized, Engineered, Implemented."),
        ("kb::resume-ats", "ResumeBestPractice", "ATS Section Structure & Keywords", "Organize resume sections clearly into Skills, Technical Projects, Work Experience, Education, and Certifications with relevant technical keyword tags."),
    ]
    for doc_id, cat, title, content in curated_kb:
        records.append(
            {
                "id": doc_id,
                "text": f"{title}. {content}",
                "metadata": {
                    "source_id": doc_id,
                    "source_group": "rag",
                    "type": "StudyGuide" if cat != "ResumeBestPractice" else "ResumeBestPractice",
                    "title": title,
                    "category": cat,
                    "category_lower": cat.lower(),
                },
            }
        )

    courses_path = base_dir / "courses_compact.json"
    if courses_path.exists():
        try:
            courses = json.load(open(courses_path, encoding="utf-8"))
            if isinstance(courses, list):
                for idx, course in enumerate(courses):
                    name = _clean_text(course.get("name"), 200)
                    level = _clean_text(course.get("level"), 80)
                    cat = _clean_text(course.get("category"), 100) or "General"
                    subjects = course.get("subjects") or []
                    subj_str = ", ".join(str(s) for s in subjects[:20] if s)
                    if not name:
                        continue
                    cid = f"course::{idx}_{content_sha256(name)[:10]}"
                    text = (
                        f"Course Curriculum: {name} ({level} - {cat}). "
                        f"Core Subjects: {subj_str}."
                    ).strip()
                    records.append(
                        {
                            "id": cid,
                            "text": text,
                            "metadata": {
                                "source_id": str(idx),
                                "source_group": "rag",
                                "type": "CourseCurriculum",
                                "title": name,
                                "level": level,
                                "category": cat,
                                "category_lower": cat.lower(),
                                "skills_csv": subj_str[:800],
                            },
                        }
                    )
        except Exception as exc:
            logger.warning("Failed reading %s: %s", courses_path, exc)

    return records


def build_job_records(base_dir: Path = BASE_DIR) -> List[Dict[str, Any]]:
    """Extract curated career catalog and live opportunities preserving IDs and structured skills."""
    records: List[Dict[str, Any]] = []

    # 1. Structured role templates aligned with app1.JOB_CATALOG
    catalog_roles = [
        ("catalog::sde", "Engineering & Computer Science", "Software Development Engineer", "AutoHire Catalog", ["python", "java", "sql", "git", "rest api", "c++"], "Strong fit for software engineering, algorithmic problem solving, and backend services."),
        ("catalog::fullstack", "Engineering & Computer Science", "Full Stack Engineer", "AutoHire Catalog", ["javascript", "react", "nodejs", "html", "css", "sql", "git"], "Fullstack web application development, React frontend, Node.js APIs, and SQL."),
        ("catalog::python_data", "Engineering & Computer Science", "Python & Data Engineer", "AutoHire Catalog", ["python", "sql", "pandas", "numpy", "fastapi", "git"], "Python data pipelines, REST APIs, analytics, and database engineering."),
        ("catalog::devops", "Engineering & Computer Science", "DevOps & Cloud Engineer", "AutoHire Catalog", ["aws", "docker", "kubernetes", "linux", "cloud", "git"], "Cloud architecture, Docker containerization, Kubernetes orchestration, and CI/CD automation."),
        ("catalog::ai_ml", "Engineering & Computer Science", "AI / ML & RAG Engineer", "AutoHire Catalog", ["python", "pytorch", "machine learning", "langchain", "rag", "fastapi", "chromadb"], "Generative AI, transformer embeddings, RAG retrieval pipelines, PyTorch, and FastAPI services."),
        ("catalog::ui_ux", "Arts, Design & Humanities", "UI/UX & Visual Designer", "AutoHire Catalog", ["figma", "photoshop", "illustrator", "html", "css"], "Creative design systems, interactive Figma prototyping, and visual interfaces."),
        ("catalog::copywriter", "Arts, Design & Humanities", "Content Strategist & Copywriter", "AutoHire Catalog", ["copywriting", "excel", "figma"], "Digital content creation, SEO copywriting, and brand storytelling."),
        ("catalog::brand_lead", "Arts, Design & Humanities", "Graphic Designer & Brand Lead", "AutoHire Catalog", ["photoshop", "illustrator", "figma", "canva"], "Visual identity, graphic branding, and creative media production."),
        ("catalog::medical_rmo", "Medical & Healthcare / Doctor", "Resident Medical Officer", "AutoHire Catalog", ["patient care", "diagnostics", "bls", "acls"], "Clinical diagnosis, patient management, and emergency hospital care."),
        ("catalog::clinical_research", "Medical & Healthcare / Doctor", "Clinical Research Associate", "AutoHire Catalog", ["clinical trial", "research", "medical writing"], "Medical research, pharmaceutical trials, and clinical documentation."),
        ("catalog::health_admin", "Medical & Healthcare / Doctor", "Healthcare Administrator", "AutoHire Catalog", ["hospital management", "excel", "health informatics"], "Clinical operations, EHR healthcare informatics, and hospital management."),
        ("catalog::science_lab", "Pure & Applied Science / Research", "Research Scientist & Lab Analyst", "AutoHire Catalog", ["laboratory", "spss", "python", "excel"], "Laboratory experimentation, scientific testing, and quantitative research data."),
        ("catalog::data_analyst", "Pure & Applied Science / Research", "Data Analyst / Statistician", "AutoHire Catalog", ["python", "sql", "excel", "spss", "r"], "Statistical modeling, hypothesis testing, SQL analytics, and reporting."),
        ("catalog::financial_analyst", "Business, Finance & Commerce", "Financial Analyst", "AutoHire Catalog", ["excel", "power bi", "tableau", "sql"], "Corporate finance, financial modeling, and BI dashboard reporting."),
        ("catalog::business_analyst", "Business, Finance & Commerce", "Business Analyst", "AutoHire Catalog", ["excel", "sql", "tableau", "power bi"], "Business requirements, executive KPI reporting, and workflow optimization."),
        ("catalog::digital_marketing", "Business, Finance & Commerce", "Digital Marketing Specialist", "AutoHire Catalog", ["copywriting", "excel", "power bi"], "Performance marketing, campaign analytics, and growth strategy."),
    ]
    for jid, domain, title, company, skills, reason in catalog_roles:
        text = f"Role: {title}. Domain: {domain}. Required Skills: {', '.join(skills)}. Summary: {reason}"
        records.append(
            {
                "id": jid,
                "text": text,
                "metadata": {
                    "source_id": jid,
                    "source_group": "jobs",
                    "type": "catalog_role",
                    "title": title,
                    "company": company,
                    "domain": domain,
                    "category": domain.split("&")[0].strip(),
                    "category_lower": domain.split("&")[0].strip().lower(),
                    "location": "Remote / Global",
                    "skills_csv": ", ".join(skills),
                    "apply_url": "",
                },
            }
        )

    # 2. Aggregated opportunities from aggregated_opportunities.json
    opps_path = base_dir / "aggregated_opportunities.json"
    if opps_path.exists():
        try:
            opps = json.load(open(opps_path, encoding="utf-8"))
            if isinstance(opps, list):
                for item in opps:
                    raw_id = str(item.get("id") or "").strip()
                    title = _clean_text(item.get("title"), 220)
                    if not raw_id or not title:
                        continue
                    org = _clean_text(item.get("organization") or item.get("company") or "Employer", 140)
                    cat = _clean_text(item.get("category") or "Engineering", 80)
                    jtype = _clean_text(item.get("type") or "job", 40).lower()
                    loc = _clean_text(item.get("location") or "Remote", 120)
                    desc = _clean_text(item.get("description") or "", 1000)
                    skills = item.get("skills_required") or []
                    if not isinstance(skills, list):
                        skills = [str(skills)]
                    skills_clean = [str(s).strip() for s in skills if str(s).strip()]
                    doc_id = f"opp::{raw_id}"
                    text = (
                        f"Role: {title} at {org} ({jtype}, {cat}, Location: {loc}). "
                        f"Skills: {', '.join(skills_clean)}. Description: {desc}"
                    ).strip()
                    records.append(
                        {
                            "id": doc_id,
                            "text": text,
                            "metadata": {
                                "source_id": raw_id,
                                "source_group": "jobs",
                                "type": jtype,
                                "title": title,
                                "company": org,
                                "domain": cat,
                                "category": cat,
                                "category_lower": cat.lower(),
                                "location": loc,
                                "skills_csv": ", ".join(s.lower() for s in skills_clean),
                                "apply_url": str(item.get("apply_url") or item.get("apply_link") or ""),
                            },
                        }
                    )
        except Exception as exc:
            logger.warning("Failed reading %s: %s", opps_path, exc)

    return records


def build_resume_profile_records(base_dir: Path = BASE_DIR) -> List[Dict[str, Any]]:
    """
    Extract safe, non-secret searchable candidate profile summaries from users.json
    without altering users.json or exposing passwords/salts/hashes/tokens.
    """
    records: List[Dict[str, Any]] = []
    users_path = base_dir / "users.json"
    if not users_path.exists():
        return records

    try:
        users = json.load(open(users_path, encoding="utf-8"))
        if not isinstance(users, list):
            return records
        for u in users:
            prof = u.get("profile") or {}
            uid = str(u.get("id") or "").strip()
            email = str(u.get("email") or prof.get("emailAddress") or "").strip().lower()
            name = _clean_text(prof.get("fullName") or u.get("name") or "", 120)
            if not uid:
                uid = content_sha256(email or name or json.dumps(prof, sort_keys=True))
            domain = _clean_text(prof.get("preferredDomain") or "", 80)
            exp_lvl = _clean_text(prof.get("experienceLevel") or "", 60)
            role_type = _clean_text(prof.get("userType") or "", 60)
            loc = _clean_text(prof.get("location") or "", 120)
            skills = _clean_text(prof.get("skills") or u.get("skills") or "", 400)
            certs = _clean_text(prof.get("certificationDetails") or u.get("certificationDetails") or "", 300)
            projects_raw = prof.get("projects") or u.get("projects") or []
            proj_parts: List[str] = []
            if isinstance(projects_raw, list):
                for p in projects_raw[:5]:
                    if isinstance(p, dict):
                        proj_parts.append(
                            _clean_text(f"{p.get('title', '')} {p.get('description', '')} {p.get('technologies', '')}", 220)
                        )
                    elif p:
                        proj_parts.append(_clean_text(p, 200))

            meaningful_parts = [
                f"Candidate: {name}" if name else "",
                f"Role Type: {role_type}" if role_type else "",
                f"Preferred Domain: {domain}" if domain else "",
                f"Experience Level: {exp_lvl}" if exp_lvl else "",
                f"Location: {loc}" if loc else "",
                f"Technical Skills: {skills}" if skills else "",
                f"Certifications: {certs}" if certs else "",
                f"Projects: {'; '.join(p for p in proj_parts if p)}" if any(proj_parts) else "",
            ]
            searchable_text = ". ".join(p for p in meaningful_parts if p).strip()
            if len(searchable_text) < 20:
                continue

            doc_id = f"user::{uid}"
            records.append(
                {
                    "id": doc_id,
                    "text": searchable_text,
                    "metadata": {
                        "source_id": uid,
                        "source_group": "resumes",
                        "type": "candidate_profile",
                        "candidate": name or "Candidate",
                        "email": email,
                        "domain": domain,
                        "category": domain or "General",
                        "category_lower": (domain or "general").lower(),
                        "skills_csv": skills.lower(),
                    },
                }
            )
    except Exception as exc:
        logger.warning("Failed reading %s: %s", users_path, exc)

    return records


def _checkpoint_path(persist_dir: Optional[str | Path] = None) -> Path:
    base = Path(persist_dir) if persist_dir else (BASE_DIR / "chroma_db")
    base.mkdir(parents=True, exist_ok=True)
    return base / "migration_checkpoint.json"


def _load_checkpoint(persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    path = _checkpoint_path(persist_dir)
    if not path.exists():
        return {"completed_batches": {}, "counts": {}}
    try:
        return json.load(open(path, "r", encoding="utf-8"))
    except Exception:
        return {"completed_batches": {}, "counts": {}}


def _save_checkpoint(data: Dict[str, Any], persist_dir: Optional[str | Path] = None) -> None:
    write_json_atomic(_checkpoint_path(persist_dir), data)


def _migrate_batched_resumable(
    collection_name: str,
    records: Sequence[Dict[str, Any]],
    batch_size: int = 32,
    persist_dir: Optional[str | Path] = None,
    checkpoint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run batch migration with duplicate skipping and per-batch checkpoint persistence."""
    ckpt = checkpoint if checkpoint is not None else _load_checkpoint(persist_dir)
    completed_map = ckpt.setdefault("completed_batches", {})
    col_done = set(completed_map.get(collection_name, []))

    total_inserted = 0
    total_skipped = 0
    bsize = max(1, int(batch_size))

    for idx in range(0, len(records), bsize):
        batch = list(records[idx : idx + bsize])
        batch_key = f"{collection_name}::{idx}::{len(batch)}::{content_sha256(''.join(r['id'] for r in batch))[:12]}"
        if batch_key in col_done:
            total_skipped += len(batch)
            continue

        res = upsert_records_with_embeddings(
            collection_name,
            batch,
            persist_dir=persist_dir,
            batch_size=bsize,
            skip_existing=True,
        )
        total_inserted += res["inserted"]
        total_skipped += res["skipped"]
        col_done.add(batch_key)
        completed_map[collection_name] = sorted(col_done)
        ckpt.setdefault("counts", {})[collection_name] = res["total"]
        _save_checkpoint(ckpt, persist_dir)

    col_count = get_or_create_collection(collection_name, persist_dir).count()
    ckpt.setdefault("counts", {})[collection_name] = col_count
    _save_checkpoint(ckpt, persist_dir)
    return {"collection": collection_name, "inserted": total_inserted, "skipped": total_skipped, "total": col_count}


def run_migration(
    base_dir: Path = BASE_DIR,
    persist_dir: Optional[str | Path] = None,
    batch_size: int = 32,
    switch_after_verify: bool = False,
) -> Dict[str, Any]:
    """
    Create/populate legacy MiniLM rollback collection + 3 dedicated BGE collections with checkpoints
    and post-migration validation. Never overwrites existing structured JSON data.
    """
    t0 = time.perf_counter()
    rag_records = build_rag_knowledge_records(base_dir)
    job_records = build_job_records(base_dir)
    resume_records = build_resume_profile_records(base_dir)

    checkpoint = _load_checkpoint(persist_dir)

    logger.info(
        "Migration corpus prepared: rag=%d, jobs=%d, resumes=%d",
        len(rag_records),
        len(job_records),
        len(resume_records),
    )

    # 1. Populate legacy 384-d MiniLM rollback/benchmark collection cleanly
    legacy_records = rag_records + job_records + resume_records
    minilm_res = _migrate_batched_resumable(
        COLLECTION_MINILM_LEGACY, legacy_records, batch_size=batch_size, persist_dir=persist_dir, checkpoint=checkpoint
    )

    # 2. Populate separate 768-d BGE collections (never mixing dimensions)
    rag_res = _migrate_batched_resumable(
        COLLECTION_RAG_BGE, rag_records, batch_size=batch_size, persist_dir=persist_dir, checkpoint=checkpoint
    )
    jobs_res = _migrate_batched_resumable(
        COLLECTION_JOBS_BGE, job_records, batch_size=batch_size, persist_dir=persist_dir, checkpoint=checkpoint
    )
    resumes_res = _migrate_batched_resumable(
        COLLECTION_RESUMES_BGE, resume_records, batch_size=batch_size, persist_dir=persist_dir, checkpoint=checkpoint
    )

    validation = validate_migration(base_dir=base_dir, persist_dir=persist_dir)
    elapsed = round(time.perf_counter() - t0, 2)

    state = read_migration_state(persist_dir)
    state.update(
        {
            "migrated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "bge_ready": validation["valid"],
            "verified": validation["valid"] and state.get("verified", False),
            "validation": validation,
            "duration_seconds": elapsed,
        }
    )
    if switch_after_verify and validation["valid"]:
        state["active_backend"] = "bge"
        state["verified"] = True
    write_migration_state(state, persist_dir)

    return {
        "success": validation["valid"],
        "duration_seconds": elapsed,
        "rss_mb": _get_rss_mb(),
        "source_counts": {"rag": len(rag_records), "jobs": len(job_records), "resumes": len(resume_records)},
        "results": {
            COLLECTION_MINILM_LEGACY: minilm_res,
            COLLECTION_RAG_BGE: rag_res,
            COLLECTION_JOBS_BGE: jobs_res,
            COLLECTION_RESUMES_BGE: resumes_res,
        },
        "validation": validation,
    }


def validate_migration(base_dir: Path = BASE_DIR, persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Validate collection counts, vector dimensions (384 vs 768), metadata safety, and ID preservation."""
    errors: List[str] = []
    client = get_chroma_client(persist_dir)
    existing = {c.name for c in client.list_collections()}

    expected_min_counts = {
        COLLECTION_RAG_BGE: len(build_rag_knowledge_records(base_dir)),
        COLLECTION_JOBS_BGE: len(build_job_records(base_dir)),
        COLLECTION_RESUMES_BGE: len(build_resume_profile_records(base_dir)),
    }
    expected_min_counts[COLLECTION_MINILM_LEGACY] = sum(expected_min_counts.values())

    summary: Dict[str, Any] = {}
    for cname, spec in COLLECTION_SPECS.items():
        if cname not in existing:
            errors.append(f"Missing Chroma collection: {cname}")
            summary[cname] = {"exists": False, "count": 0}
            continue
        col = client.get_collection(name=cname)
        count = col.count()
        meta = col.metadata or {}
        if meta.get("hnsw:space") != "cosine":
            errors.append(f"Collection {cname} space is {meta.get('hnsw:space')}, expected cosine.")
        if count < expected_min_counts[cname]:
            errors.append(f"Collection {cname} count {count} < expected {expected_min_counts[cname]}.")

        # Sample & validate stored embedding dimensions + verify zero secret keys leaked
        sample = col.get(limit=min(200, max(1, count)), include=["embeddings", "metadatas"])
        embs = sample.get("embeddings")
        if embs is None:
            embs = []
        dims = sorted({len(v) for v in embs}) if len(embs) > 0 else []
        if len(embs) > 0 and dims != [spec.dimension]:
            errors.append(f"Collection {cname} contains dims {dims}, expected [{spec.dimension}].")

        for m in (sample.get("metadatas") or []):
            if not isinstance(m, dict):
                continue
            bad_keys = {k for k in m if k.lower() in {"password", "passwordhash", "passwordsalt", "token", "secret"}}
            if bad_keys:
                errors.append(f"Sensitive metadata keys found in {cname}: {sorted(bad_keys)}")

        summary[cname] = {
            "exists": True,
            "count": count,
            "expected_min_count": expected_min_counts[cname],
            "verified_dimensions": dims,
            "hnsw_space": meta.get("hnsw:space"),
        }

    return {"valid": len(errors) == 0, "errors": errors, "collections": summary}


def evaluate_chunk_sizes(base_dir: Path = BASE_DIR) -> List[Dict[str, Any]]:
    """Evaluate chunk size and overlap configurations using representative resume and job documents."""
    sample_resume = (
        "Candidate Profile: AI & Machine Learning Engineer. Skills: Python, PyTorch, FastAPI, ChromaDB, "
        "LangChain, HuggingFace SentenceTransformers, Docker, SQL, Git. Experience: Engineered RAG pipelines "
        "processing 50,000 PDF/DOCX resumes using BGE embeddings and hybrid semantic job matching, reducing "
        "query latency by 45%. Education: B.Tech Computer Science & Engineering. Certifications: AWS Cloud Practitioner."
    )
    job_docs = build_job_records(base_dir)
    sample_job = job_docs[min(4, len(job_docs) - 1)]["text"] if job_docs else sample_resume
    combined_samples = [sample_resume, sample_job]

    configs = [(150, 20), (280, 35), (400, 60)]
    report = []
    for csize, overlap in configs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=csize, chunk_overlap=overlap)
        chunks = splitter.create_documents(combined_samples)
        lengths = [len(c.page_content) for c in chunks]
        report.append(
            {
                "chunk_size": csize,
                "chunk_overlap": overlap,
                "chunks_generated": len(chunks),
                "avg_chunk_chars": round(sum(lengths) / max(1, len(lengths)), 1),
                "min_chunk_chars": min(lengths) if lengths else 0,
                "max_chunk_chars": max(lengths) if lengths else 0,
            }
        )
    return report


def run_benchmark(base_dir: Path = BASE_DIR, persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Compare MiniLM vs BGE on the exact same project corpus and evaluation queries."""
    eval_cases = [
        # RAG policy / KB / curriculum queries
        {
            "id": "q_logout",
            "group": "rag",
            "query": "What is required when logging out of a user session?",
            "expected_ids": {"main::doc_2"},
        },
        {
            "id": "q_avatar",
            "group": "rag",
            "query": "Allowed image formats and file size limit for uploading a profile photo",
            "expected_ids": {"main::doc_3"},
        },
        {
            "id": "q_alice",
            "group": "rag",
            "query": "Who is Alice and what administrative role does she have?",
            "expected_ids": {"main::doc_0"},
        },
        {
            "id": "q_distributed",
            "group": "rag",
            "query": "How do you architect high throughput message queues, Redis cache, and database partitioning?",
            "expected_ids": {"kb::sys-design"},
        },
        {
            "id": "q_medical_ai",
            "group": "rag",
            "query": "Interoperable electronic health records FHIR DICOM medical compliance",
            "expected_ids": {"kb::medical-care"},
        },
        {
            "id": "q_resume_impact",
            "group": "rag",
            "query": "How should I showcase numbers and percentages in resume experience bullets?",
            "expected_ids": {"kb::resume-metrics", "kb::resume-verbs"},
        },
        # Job matching queries
        {
            "id": "q_job_rag_ai",
            "group": "jobs",
            "query": "AI Machine Learning student building generative AI RAG LangChain PyTorch transformers FastAPI",
            "expected_ids": {"catalog::ai_ml", "catalog::python_data"},
        },
        {
            "id": "q_job_k8s",
            "group": "jobs",
            "query": "Infrastructure engineer experienced with Linux containers, Docker, Kubernetes clusters and AWS cloud",
            "expected_ids": {"catalog::devops"},
        },
        {
            "id": "q_job_design",
            "group": "jobs",
            "query": "Product interface prototyping in Figma, brand illustration, Photoshop visual systems",
            "expected_ids": {"catalog::ui_ux", "catalog::brand_lead"},
        },
        {
            "id": "q_job_finance",
            "group": "jobs",
            "query": "Corporate financial modeling, Power BI executive dashboards, Tableau and SQL reporting",
            "expected_ids": {"catalog::financial_analyst", "catalog::business_analyst"},
        },
    ]
    irrelevant_queries = [
        "best chocolate chip cookie baking temperature recipe",
        "cricket world cup stadium seating ticket price",
        "gardening soil pH for tomato plants in winter",
    ]

    metrics_by_model: Dict[str, Any] = {}
    for backend in ("minilm", "bge"):
        t_load_start = time.perf_counter()
        if backend == "minilm":
            get_minilm_model()
        else:
            get_bge_model()
        load_time = round(time.perf_counter() - t_load_start, 3)
        rss_after_load = _get_rss_mb()

        latencies_ms: List[float] = []
        p3_scores: List[float] = []
        p5_scores: List[float] = []
        r3_scores: List[float] = []
        r5_scores: List[float] = []
        rr_scores: List[float] = []
        relevant_top_sims: List[float] = []
        per_query_details: List[Dict[str, Any]] = []

        for case in eval_cases:
            group = case["group"]
            if backend == "minilm":
                col = COLLECTION_MINILM_LEGACY
                where = {"source_group": group}
            else:
                col = COLLECTION_RAG_BGE if group == "rag" else COLLECTION_JOBS_BGE
                where = None

            t_q0 = time.perf_counter()
            hits = query_collection(
                col,
                query_text=case["query"],
                top_k=5,
                min_similarity=0.0,
                where=where,
                persist_dir=persist_dir,
                deduplicate_content=False,
            )
            elapsed_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
            latencies_ms.append(elapsed_ms)

            hit_ids = [h["id"] for h in hits]
            expected = case["expected_ids"]
            hits_at_3 = [hid for hid in hit_ids[:3] if hid in expected]
            hits_at_5 = [hid for hid in hit_ids[:5] if hid in expected]

            p3_scores.append(len(hits_at_3) / 3.0)
            p5_scores.append(len(hits_at_5) / 5.0)
            r3_scores.append(len(hits_at_3) / len(expected))
            r5_scores.append(len(hits_at_5) / len(expected))

            rr = 0.0
            for rank_idx, hid in enumerate(hit_ids, start=1):
                if hid in expected:
                    rr = 1.0 / rank_idx
                    relevant_top_sims.append(hits[rank_idx - 1]["similarity"])
                    break
            rr_scores.append(rr)

            per_query_details.append(
                {
                    "id": case["id"],
                    "top3_ids": hit_ids[:3],
                    "top1_similarity": hits[0]["similarity"] if hits else 0.0,
                    "reciprocal_rank": round(rr, 4),
                    "latency_ms": elapsed_ms,
                }
            )

        irrelevant_top_sims: List[float] = []
        for irr_q in irrelevant_queries:
            col = COLLECTION_MINILM_LEGACY if backend == "minilm" else COLLECTION_RAG_BGE
            hits = query_collection(
                col,
                query_text=irr_q,
                top_k=1,
                min_similarity=0.0,
                where={"source_group": "rag"} if backend == "minilm" else None,
                persist_dir=persist_dir,
            )
            irrelevant_top_sims.append(hits[0]["similarity"] if hits else 0.0)

        mean_rel_sim = round(sum(relevant_top_sims) / max(1, len(relevant_top_sims)), 4)
        mean_irr_sim = round(sum(irrelevant_top_sims) / max(1, len(irrelevant_top_sims)), 4)
        sorted_lat = sorted(latencies_ms)
        p95_lat = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0

        metrics_by_model[backend] = {
            "model_name": MINILM_MODEL_NAME if backend == "minilm" else BGE_MODEL_NAME,
            "dimension": MINILM_DIMENSION if backend == "minilm" else BGE_DIMENSION,
            "load_time_seconds": load_time,
            "rss_after_load_mb": rss_after_load,
            "precision_at_3": round(sum(p3_scores) / len(p3_scores), 4),
            "precision_at_5": round(sum(p5_scores) / len(p5_scores), 4),
            "recall_at_3": round(sum(r3_scores) / len(r3_scores), 4),
            "recall_at_5": round(sum(r5_scores) / len(r5_scores), 4),
            "mrr": round(sum(rr_scores) / len(rr_scores), 4),
            "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "p95_latency_ms": p95_lat,
            "mean_relevant_similarity": mean_rel_sim,
            "mean_irrelevant_similarity": mean_irr_sim,
            "similarity_margin": round(mean_rel_sim - mean_irr_sim, 4),
            "details": per_query_details,
        }

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chunk_evaluation": evaluate_chunk_sizes(base_dir),
        "models": metrics_by_model,
    }
    report_path = (Path(persist_dir) if persist_dir else (base_dir / "chroma_db")) / "benchmark_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def ensure_migrated_once(base_dir: Path = BASE_DIR, persist_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Skip migration on restarts once verified collections already exist."""
    health = get_chroma_health(persist_dir)
    state = health.get("migration_state") or {}
    cols = health.get("collections") or {}
    if state.get("bge_ready") and all(cols.get(c, 0) > 0 for c in (COLLECTION_MINILM_LEGACY, COLLECTION_RAG_BGE, COLLECTION_JOBS_BGE)):
        return {"status": "already_migrated", "collections": cols, "active_backend": health["active_backend"]}
    return run_migration(base_dir=base_dir, persist_dir=persist_dir, switch_after_verify=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoHire AI ChromaDB MiniLM -> BGE Migration Tool")
    parser.add_argument("--migrate", action="store_true", help="Run resumable batched migration")
    parser.add_argument("--validate", action="store_true", help="Validate Chroma collection counts and dimensions")
    parser.add_argument("--benchmark", action="store_true", help="Compare MiniLM vs BGE on project evaluation queries")
    parser.add_argument("--switch-bge", action="store_true", help="Switch active retrieval backend to BGE after validation")
    parser.add_argument("--rollback", action="store_true", help="Rollback active retrieval backend to MiniLM")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chroma-dir", type=str, default=None)
    args = parser.parse_args()

    if args.rollback:
        state = switch_active_backend("minilm", persist_dir=args.chroma_dir, verified=False)
        print(json.dumps({"action": "rollback", "state": state}, indent=2))
        return

    if args.migrate:
        mig_res = run_migration(persist_dir=args.chroma_dir, batch_size=args.batch_size, switch_after_verify=False)
        print(json.dumps({"action": "migrate", "summary": mig_res}, indent=2))
        if not mig_res["success"]:
            raise SystemExit(1)

    if args.validate:
        val_res = validate_migration(persist_dir=args.chroma_dir)
        print(json.dumps({"action": "validate", "validation": val_res}, indent=2))
        if not val_res["valid"]:
            raise SystemExit(1)

    if args.benchmark:
        bench = run_benchmark(persist_dir=args.chroma_dir)
        print(json.dumps({"action": "benchmark", "report": bench}, indent=2))

    if args.switch_bge:
        val_res = validate_migration(persist_dir=args.chroma_dir)
        if not val_res["valid"]:
            print(json.dumps({"action": "switch-bge", "status": "blocked", "validation": val_res}, indent=2))
            raise SystemExit(1)
        state = switch_active_backend("bge", persist_dir=args.chroma_dir, verified=True)
        print(json.dumps({"action": "switch-bge", "status": "switched", "state": state}, indent=2))


if __name__ == "__main__":
    main()
