"""Comprehensive test suite for Context-Aware AI Resume Parser and FastAPI integrations."""

import glob
import io
import json
import os
import unittest
from unittest.mock import patch

import docx
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from fastapi.testclient import TestClient

from app1 import app as app1_fastapi
from backendreal import app as backendreal_app
from context_resume_parser.parser import parse_resume_context_aware
from resume_profile_utils import parse_and_embed_resume


def _build_minimal_pdf_bytes(lines):
    """Construct a valid single-page text PDF in memory without extra dependencies."""
    escaped = []
    y = 760
    for ln in lines:
        safe = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        escaped.append(f"BT /F1 11 Tf 45 {y} Td ({safe}) Tj ET")
        y -= 16
    stream_data = "\n".join(escaped).encode("latin1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin1")
        + stream_data
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objs:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    body.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1")
    )
    return bytes(body)


def _build_docx_bytes(paragraphs, table_rows=None):
    """Build an in-memory DOCX document preserving paragraphs and tables."""
    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    if table_rows:
        tbl = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


class ContextAwareResumeParserTests(unittest.TestCase):
    def test_01_resume_with_name_in_header(self):
        doc_text = """
        Gowtham Kumar
        Chennai, India
        Email: gowtham.kumar@gmail.com | Mobile: +91 9876543210
        LinkedIn: https://www.linkedin.com/in/gowtham-kumar
        GitHub: https://github.com/mgowthamkumar

        Career Objective
        AI Engineer specializing in NLP and Document Intelligence.

        Education
        B.Tech in Computer Science and Engineering, Anna University, 2026, CGPA: 9.1/10

        Technical Skills
        Python, FastAPI, Pydantic, spaCy, Docker, PostgreSQL

        Projects
        - AutoHire AI: Context-aware resume parser built with FastAPI and spaCy (https://github.com/mgowthamkumar/autohire)
        """
        res = parse_and_embed_resume(doc_text, "gowtham_header.txt")
        self.assertEqual(res["document_type"], "resume")
        self.assertTrue(res["allow_autofill"])
        self.assertEqual(res["candidate"]["full_name"]["value"], "Gowtham Kumar")
        self.assertEqual(res["candidate"]["full_name"]["confidence_level"], "high")
        self.assertTrue(res["candidate"]["full_name"]["auto_prefill"])
        self.assertEqual(res["candidate"]["full_name"]["source_section"], "Resume Header")
        self.assertEqual(res["data"]["fullName"], "Gowtham Kumar")
        self.assertEqual(res["data"]["emailAddress"], "gowtham.kumar@gmail.com")
        self.assertEqual(res["data"]["mobileNumber"], "+91 9876543210")

    def test_02_resume_with_name_only_in_signature(self):
        doc_text = """
        CURRICULUM VITAE
        Email: arjun.mehta@gmail.com
        Phone: +91 9811223344

        Education
        B.E. in Computer Science, RV College of Engineering, 2024

        Work Experience
        Backend Intern - CloudScale Solutions (Jan 2024 - Jun 2024)
        - Built REST APIs using FastAPI and PostgreSQL.

        Technical Skills
        Python, FastAPI, PostgreSQL, Docker

        Declaration
        I hereby declare that the details furnished above are true.
        Best regards,
        Arjun Mehta
        """
        res = parse_and_embed_resume(doc_text, "signature_only_cv.txt")
        self.assertEqual(res["document_type"], "cv")
        self.assertTrue(res["allow_autofill"])
        self.assertEqual(res["candidate"]["full_name"]["value"], "Arjun Mehta")
        self.assertEqual(res["candidate"]["full_name"]["source_section"], "Signature")
        self.assertEqual(res["candidate"]["full_name"]["confidence_level"], "medium")
        self.assertFalse(res["candidate"]["full_name"]["auto_prefill"])
        # Medium-confidence signature name must NOT be auto-filled blindly without user verification
        self.assertEqual(res["data"]["fullName"], "")

    def test_03_resume_with_no_candidate_name(self):
        doc_text = """
        RESUME
        Email: anonymous.dev123@gmail.com
        Phone: +91 9123456780

        Education
        B.Tech in Information Technology, NIT Trichy, 2025

        Technical Skills
        Python, React, PostgreSQL, Git

        Projects
        - Budget Tracker: Fullstack expense manager using React and FastAPI.
        """
        res = parse_and_embed_resume(doc_text, "no_name_resume.txt")
        self.assertEqual(res["document_type"], "resume")
        self.assertTrue(res["allow_autofill"])
        self.assertIsNone(res["candidate"]["full_name"]["value"])
        self.assertEqual(res["candidate"]["full_name"]["status"], "missing")
        self.assertEqual(res["candidate"]["full_name"]["confidence"], 0)
        self.assertEqual(res["data"]["fullName"], "")
        self.assertIn("full_name", res["missing_fields"])

    def test_04_cover_letter_starting_with_dear_hiring_manager(self):
        cover_letter = """
        Dear Hiring Manager,

        I am writing to apply for the Senior Python Engineer position at Acme Technologies.
        Please find enclosed my resume for your review. I have strong experience with Python,
        FastAPI, and PostgreSQL, and I look forward to hearing from you.

        You may contact HR at hr@acmetech.com or +1 800-555-0199.

        Thank you for your time and consideration.

        Sincerely,
        Rohan Verma
        """
        res = parse_and_embed_resume(cover_letter, "cover_letter.txt")
        self.assertEqual(res["document_type"], "cover_letter")
        self.assertFalse(res["allow_autofill"])
        self.assertIsNone(res["candidate"]["full_name"]["value"])
        self.assertIsNone(res["candidate"]["email"]["value"])
        self.assertIsNone(res["candidate"]["phone"]["value"])
        self.assertEqual(res["data"]["fullName"], "")
        self.assertEqual(res["data"]["emailAddress"], "")
        self.assertEqual(res["data"]["mobileNumber"], "")
        self.assertIsNotNone(res["warning_message"])

    def test_05_resume_containing_recruiter_and_reference_names(self):
        doc_text = """
        Priya Nair
        priya.nair@gmail.com | +91 9845012345

        Summary
        Machine Learning Engineer with hands-on NLP experience.

        Education
        M.Tech Artificial Intelligence, IIT Hyderabad, 2025

        Technical Skills
        Python, PyTorch, spaCy, Docker

        References
        Dr. Suresh Menon, Professor, IIT Hyderabad (suresh.menon@iith.ac.in, +91 9000011111)
        Recruiter Contact: Sarah Jenkins (sarah.jenkins@techcorp.com, hr@techcorp.com, +1 415-555-0100)
        """
        res = parse_and_embed_resume(doc_text, "with_recruiter_and_ref.txt")
        self.assertEqual(res["document_type"], "resume")
        self.assertEqual(res["candidate"]["full_name"]["value"], "Priya Nair")
        self.assertEqual(res["candidate"]["email"]["value"], "priya.nair@gmail.com")
        self.assertEqual(res["candidate"]["phone"]["value"], "+91 9845012345")
        excluded_vals = " ".join(e["value"] for e in res["excluded_entities"])
        self.assertIn("hr@techcorp.com", excluded_vals)
        self.assertIn("suresh.menon@iith.ac.in", excluded_vals)

        # Also test resume with recruiter's name when candidate name is missing
        no_cand_with_recruiter = """
        RESUME
        Recruiter: John Miller
        Hiring Manager: Sarah Connor
        Email: candidate.real@gmail.com

        Education
        B.Sc Computer Science, Delhi University, 2024

        Technical Skills
        Python, SQL
        """
        res2 = parse_and_embed_resume(no_cand_with_recruiter, "recruiter_no_cand.txt")
        self.assertIsNone(res2["candidate"]["full_name"]["value"])
        self.assertEqual(res2["data"]["fullName"], "")

    def test_06_multiple_email_addresses_exclusion_and_ambiguity(self):
        # Case A: 1 candidate email + 1 HR/company email -> chooses candidate email
        one_cand_one_hr = """
        Karthik Raj
        karthik.raj@gmail.com | +91 9876501234
        Summary: Cloud Engineer

        Work Experience
        Cloud Engineer at SkyNet Systems (2023 - 2025)
        - Contact HR: careers@skynetsystems.com for employment verification.

        Technical Skills
        AWS, Terraform, Kubernetes
        """
        r1 = parse_and_embed_resume(one_cand_one_hr, "one_cand_one_hr.txt")
        self.assertEqual(r1["candidate"]["email"]["value"], "karthik.raj@gmail.com")
        self.assertTrue(r1["candidate"]["email"]["auto_prefill"])

        # Case B: 2 plausible candidate emails -> ambiguous, returns null + candidates for user verification
        two_cand_emails = """
        Karthik Raj
        karthik.raj@gmail.com | karthik.dev@outlook.com
        +91 9876501234

        Education
        B.Tech ECE, VIT Vellore, 2024

        Technical Skills
        Python, AWS, Docker
        """
        r2 = parse_and_embed_resume(two_cand_emails, "two_cand_emails.txt")
        self.assertIsNone(r2["candidate"]["email"]["value"])
        self.assertEqual(r2["candidate"]["email"]["status"], "ambiguous")
        self.assertFalse(r2["candidate"]["email"]["auto_prefill"])
        self.assertEqual(r2["data"]["emailAddress"], "")
        cand_emails = [c["value"] for c in r2["candidate"]["email"]["candidates"]]
        self.assertIn("karthik.raj@gmail.com", cand_emails)
        self.assertIn("karthik.dev@outlook.com", cand_emails)

    def test_07_multiple_phone_numbers_exclusion_and_ambiguity(self):
        # Case A: 1 candidate mobile + 1 office/support phone -> selects candidate mobile
        one_cand_one_office = """
        Meera Krishnan
        meera.k@gmail.com | Mobile: +91 9840123456
        Summary: Backend Developer

        Work Experience
        Backend Developer at FinTech Corp (2022 - 2025)
        Office Landline: +91 44-2815-4000 | Customer Support: 1800-123-4567

        Technical Skills
        Python, Django, PostgreSQL
        """
        r1 = parse_and_embed_resume(one_cand_one_office, "one_cand_phone.txt")
        self.assertEqual(r1["candidate"]["phone"]["value"], "+91 9840123456")
        self.assertTrue(r1["candidate"]["phone"]["auto_prefill"])

        # Case B: 2 candidate phones in header -> ambiguous, returns null + candidates
        two_cand_phones = """
        Meera Krishnan
        meera.k@gmail.com
        Mobile: +91 9840123456 | Phone: +91 9840998877

        Education
        B.E. CSE, PSG Tech, 2022

        Technical Skills
        Python, SQL
        """
        r2 = parse_and_embed_resume(two_cand_phones, "two_cand_phones.txt")
        self.assertIsNone(r2["candidate"]["phone"]["value"])
        self.assertEqual(r2["candidate"]["phone"]["status"], "ambiguous")
        self.assertFalse(r2["candidate"]["phone"]["auto_prefill"])
        self.assertEqual(r2["data"]["mobileNumber"], "")
        self.assertEqual(len(r2["candidate"]["phone"]["candidates"]), 2)

    def test_08_college_and_company_distinction(self):
        doc_text = """
        Vikram Patel
        vikram.patel@gmail.com | +91 9825012345

        Education
        B.Tech in Computer Science and Engineering, National Institute of Technology Surathkal, 2024, CGPA: 8.8/10

        Work Experience
        Software Engineer at Razorpay Technologies Pvt Ltd (Jul 2024 - Present)
        - Engineered high-throughput payment webhooks using Go and PostgreSQL.
        - Reduced API p95 latency by 35%.

        Technical Skills
        Go, Python, PostgreSQL, Docker, Kubernetes
        """
        res = parse_and_embed_resume(doc_text, "edu_vs_exp.txt")
        self.assertEqual(len(res["education"]), 1)
        self.assertIn("National Institute of Technology", res["education"][0]["institution"])
        self.assertEqual(res["education"][0]["cgpa"], "8.8/10")
        self.assertEqual(res["education"][0]["graduation_year"], "2024")

        self.assertEqual(len(res["experience"]), 1)
        self.assertEqual(res["experience"][0]["organization"], "Razorpay Technologies Pvt Ltd")
        self.assertEqual(res["experience"][0]["job_title"], "Software Engineer")
        # Ensure university did NOT leak into experience
        exp_orgs = " ".join((e["organization"] or "") for e in res["experience"])
        self.assertNotIn("National Institute of Technology", exp_orgs)

    def test_09_resume_with_no_contact_information(self):
        doc_text = """
        Ananya Iyer

        Career Objective
        Aspiring Data Scientist passionate about predictive modeling.

        Education
        B.Sc in Statistics, Loyola College, 2025

        Technical Skills
        Python, Pandas, NumPy, Scikit-learn, SQL

        Projects
        - Churn Prediction Pipeline: Built gradient boosting churn classifier with Scikit-learn.
        """
        res = parse_and_embed_resume(doc_text, "no_contact_resume.txt")
        self.assertEqual(res["document_type"], "resume")
        self.assertTrue(res["allow_autofill"])
        self.assertIsNone(res["candidate"]["email"]["value"])
        self.assertIsNone(res["candidate"]["phone"]["value"])
        self.assertEqual(res["data"]["emailAddress"], "")
        self.assertEqual(res["data"]["mobileNumber"], "")
        self.assertIn("email", res["missing_fields"])
        self.assertIn("phone", res["missing_fields"])

    def test_10_resume_with_multiple_projects_and_ordinary_word_filtering(self):
        doc_text = """
        Sneha Kulkarni
        sneha.k@gmail.com | +91 9819012345

        Summary
        I react quickly to challenges, express clear architectural ideas, and make swift progress in spring deliverables.

        Education
        B.Tech CSE, Pune Institute of Computer Technology, 2025

        Work Experience
        Software Intern at Infosys Limited (May 2024 - Aug 2024)
        - Built automated test suites with Pytest.

        Technical Skills
        Python, FastAPI, PostgreSQL, Docker

        Projects
        1. MedScan AI: Automated chest X-ray triage using PyTorch and FastAPI (https://github.com/sneha/medscan)
        - Deployed containerized inference service with Docker.
        2. StreamPulse Analytics: Real-time telemetry aggregator built with Apache Kafka and PostgreSQL (https://github.com/sneha/streampulse)
        - Processed 10,000 events/sec cleanly.
        """
        res = parse_and_embed_resume(doc_text, "multi_projects.txt")
        self.assertEqual(len(res["projects"]), 2)
        proj_titles = [p["title"] for p in res["projects"]]
        self.assertIn("MedScan AI", proj_titles)
        self.assertIn("StreamPulse Analytics", proj_titles)
        self.assertEqual(res["projects"][0]["url"], "https://github.com/sneha/medscan")
        self.assertIn("PyTorch", res["projects"][0]["tech_stack"])

        # Verify ordinary English words in Summary ("react", "express", "make", "swift", "spring") were NOT extracted as skills!
        skill_names = {s["name"] for s in res["skills"]}
        for false_skill in ("React", "Express.js", "Swift", "Spring Boot", "Go"):
            self.assertNotIn(false_skill, skill_names)
        self.assertIn("Python", skill_names)
        self.assertIn("FastAPI", skill_names)

    def test_11_job_application_blocked_from_autofill(self):
        job_post = """
        Job Description: Senior Backend Engineer
        Application ID: REQ-2026-441
        Hiring Manager: David Chen
        Recruiter Contact: talent@globaltech.com | Office: +1 650-555-0199

        Minimum Qualifications:
        We are looking for a backend engineer with Python and Kubernetes experience.
        Equal Opportunity Employer. Apply now.
        """
        res = parse_and_embed_resume(job_post, "job_posting.txt")
        self.assertEqual(res["document_type"], "job_application")
        self.assertFalse(res["allow_autofill"])
        self.assertEqual(res["data"]["fullName"], "")
        self.assertEqual(res["data"]["emailAddress"], "")

    def test_12_pdf_and_docx_upload_via_fastapi_endpoints(self):
        pdf_bytes = _build_minimal_pdf_bytes([
            "Kiran Deshmukh",
            "Email: kiran.deshmukh@gmail.com | Phone: +91 9822012345",
            "Education",
            "B.E. Computer Engineering, COEP Pune, 2025",
            "Technical Skills",
            "Python, FastAPI, Docker, PostgreSQL",
            "Projects",
            "- ResumeGraph: Knowledge graph builder using Python and Docker",
        ])
        docx_bytes = _build_docx_bytes(
            [
                "Neha Kapoor",
                "Summary: Full Stack Engineer",
                "Education",
                "B.Tech CSE, IIIT Delhi, 2024",
                "Technical Skills",
                "TypeScript, React, Node.js, PostgreSQL",
            ],
            table_rows=[
                ["Email", "neha.kapoor@gmail.com"],
                ["Phone", "+91 9810012345"],
            ],
        )

        client = TestClient(backendreal_app)
        resp_pdf = client.post(
            "/api/resume/parse-autofill",
            files={"resumeFile": ("kiran_resume.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(resp_pdf.status_code, 200)
        pdf_json = resp_pdf.json()
        self.assertEqual(pdf_json["document_type"], "resume")
        self.assertEqual(pdf_json["candidate"]["full_name"]["value"], "Kiran Deshmukh")
        self.assertEqual(pdf_json["candidate"]["email"]["value"], "kiran.deshmukh@gmail.com")

        resp_docx = client.post(
            "/api/resume/parse-autofill",
            files={"resumeFile": ("neha_resume.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        self.assertEqual(resp_docx.status_code, 200)
        docx_json = resp_docx.json()
        self.assertEqual(docx_json["document_type"], "resume")
        self.assertEqual(docx_json["candidate"]["full_name"]["value"], "Neha Kapoor")
        self.assertEqual(docx_json["candidate"]["email"]["value"], "neha.kapoor@gmail.com")

        # Verify app1.py /analyzer rejects cover letters and runs cleanly on valid resumes
        client_app1 = TestClient(app1_fastapi)
        cl_resp = client_app1.post(
            "/analyzer",
            data={"resume_text": "Dear Hiring Manager,\nI am writing to apply for the role.\nSincerely,\nJohn Doe"},
        )
        self.assertEqual(cl_resp.status_code, 200)
        self.assertFalse(cl_resp.json()["is_valid_resume"])

    def test_13_llm_grounding_gate_rejects_hallucinated_values(self):
        doc_text = """
        RESUME
        Email: real.candidate@gmail.com
        Education
        B.Tech CSE, IIT Madras, 2025
        Technical Skills
        Python, SQL
        """
        with patch("context_resume_parser.llm_resolver._detect_configured_llm_provider", return_value={"provider": "openai", "api_key": "fake", "model": "fake", "base_url": "http://localhost"}), \
             patch("context_resume_parser.llm_resolver.call_configured_llm", return_value={
                 "document_type": "resume",
                 "candidate": {
                     "full_name": {
                         "value": "Hallucinated Person",
                         "source_section": "Resume Header",
                         "evidence": "Hallucinated Person appears at top",
                     }
                 },
             }):
            parsed = parse_resume_context_aware(doc_text, "hallucination_test.txt", enable_llm=True)
            # Stage 4 grounding MUST reject any LLM value whose evidence is not in the document
            self.assertIsNone(parsed.candidate.full_name.value)
            self.assertFalse(parsed.candidate.full_name.auto_prefill)

    def test_14_uploaded_workspace_pdfs_classified_as_resume(self):
        pdfs = sorted(glob.glob(os.path.join("uploads", "*Gowtham_Kumar_Resume*.pdf")))
        self.assertGreaterEqual(len(pdfs), 1)
        for pdf_path in pdfs:
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()
            res = parse_and_embed_resume("", filename=os.path.basename(pdf_path), file_bytes=pdf_bytes)
            self.assertEqual(res["document_type"], "resume")
            self.assertTrue(res["allow_autofill"])
            self.assertEqual(res["candidate"]["full_name"]["value"], "Gowtham Kumar")
            self.assertGreater(len(res["projects"]), 0)
            self.assertGreater(len(res["skills"]), 0)

    def test_15_two_column_asymmetric_pdf_complete_extraction_and_hyperlinks(self):
        # Construct an asymmetric (35%/65%) two-column PDF matching Section 1 & Section 8 layout
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)

        # Top header banner
        page.insert_text((36, 48), "GOWTHAM KUMAR M", fontsize=18)

        # Left column sidebar (x=36..200)
        left_lines = [
            (92, "CONTACT", 11),
            (112, "+91 9876543210", 9.5),
            (128, "gowtham@gmail.com", 9.5),
            (144, "Tiruppur, Tamil Nadu", 9.5),
            (160, "GitHub Profile", 9.5),
            (176, "LinkedIn Profile", 9.5),
            (192, "LeetCode Profile", 9.5),
            (230, "SOFT SKILLS", 11),
            (248, "Problem Solving, Communication", 9.5),
            (264, "Teamwork, Adaptability", 9.5),
            (300, "LANGUAGES", 11),
            (318, "English, Tamil", 9.5),
            (354, "HOBBIES / INTERESTS", 11),
            (372, "Open Source, Competitive Coding", 9.5),
        ]
        for y, txt, sz in left_lines:
            page.insert_text((36, y), txt, fontsize=sz)

        # Embed real clickable PDF URI hyperlinks behind label text
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(36, 150, 140, 164), "uri": "https://github.com/mgowthamkumar"})
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(36, 166, 140, 180), "uri": "https://www.linkedin.com/in/gowtham-kumar"})
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(36, 182, 140, 196), "uri": "https://leetcode.com/u/gowthamkumar"})

        # Right main column (x=228..560) — notice several lines sit in 228..450 and would fail a naive 50% split
        right_lines = [
            (92, "PROFILE", 11),
            (110, "Motivated AI and ML undergraduate engineering scalable RAG systems and APIs.", 9.5),
            (142, "EDUCATION", 11),
            (160, "Bachelor of Technology - Artificial Intelligence and Machine Learning", 10),
            (176, "Sri Shakthi Institute of Engineering and Technology", 9.5),
            (192, "2024 - 2028 | CGPA: 7.7", 9.5),
            (226, "PROJECTS", 11),
            (244, "Cognitive Adaptive Learning System", 10),
            (260, "Built personalized learning engine using Python and Machine Learning.", 9.5),
            (282, "AutoHire AI", 10),
            (298, "Developed context-aware career platform using FastAPI, Node.js, ChromaDB, and Large Language Models.", 9.5),
            (334, "TECHNICAL SKILLS", 11),
            (352, "Python, HTML / CSS / JavaScript, FastAPI / Node.js / REST APIs", 9.5),
            (368, "JSON / ChromaDB, Machine Learning, Large Language Models", 9.5),
            (384, "VS Code / GitHub / Google Colab, Microsoft Excel, Database Management", 9.5),
            (418, "CERTIFICATIONS", 11),
            (436, "NPTEL Machine Learning Certification", 9.5),
            (470, "ACHIEVEMENTS", 11),
            (488, "Smart India Hackathon Finalist", 9.5),
        ]
        for y, txt, sz in right_lines:
            page.insert_text((228, y), txt, fontsize=sz)

        pdf_bytes = doc.tobytes()
        doc.close()

        client = TestClient(backendreal_app)
        resp = client.post(
            "/api/resume/parse-autofill",
            files={"resumeFile": ("Gowtham_Kumar_Resume_Updated.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(resp.status_code, 200)
        res = resp.json()

        self.assertEqual(res["document_type"], "resume")
        self.assertTrue(res["allow_autofill"])
        self.assertEqual(res["document_structure"]["column_count"], 2)
        self.assertGreaterEqual(len(res["classification_evidence"]), 4)
        self.assertEqual(res["candidate"]["full_name"]["value"], "Gowtham Kumar M")
        self.assertEqual(res["candidate"]["email"]["value"], "gowtham@gmail.com")
        self.assertEqual(res["candidate"]["phone"]["value"], "+91 9876543210")
        self.assertEqual(res["candidate"]["location"]["value"], "Tiruppur, Tamil Nadu")
        self.assertEqual(res["candidate"]["github"]["value"], "https://github.com/mgowthamkumar")
        self.assertEqual(res["candidate"]["linkedin"]["value"], "https://www.linkedin.com/in/gowtham-kumar")
        self.assertEqual(res["candidate"]["leetcode"]["value"], "https://leetcode.com/u/gowthamkumar")

        self.assertEqual(len(res["education"]), 1)
        self.assertIn("Bachelor of Technology", res["education"][0]["degree"])
        self.assertIn("Artificial Intelligence and Machine Learning", res["education"][0]["department"])
        self.assertEqual(res["education"][0]["institution"], "Sri Shakthi Institute of Engineering and Technology")
        self.assertEqual(res["education"][0]["cgpa"], "7.7")

        proj_titles = [p["title"] for p in res["projects"]]
        self.assertIn("Cognitive Adaptive Learning System", proj_titles)
        self.assertIn("AutoHire AI", proj_titles)

        skill_names = {s["name"] for s in res["skills"]}
        for expected in (
            "Python", "HTML", "CSS", "JavaScript", "FastAPI", "Node.js",
            "REST APIs", "JSON", "ChromaDB", "Machine Learning", "Large Language Models",
            "VS Code", "GitHub", "Google Colab", "Microsoft Excel", "Database Management",
        ):
            self.assertIn(expected, skill_names)

        self.assertGreaterEqual(len(res["soft_skills"]), 2)
        self.assertGreaterEqual(len(res["certifications"]), 1)
        self.assertGreaterEqual(len(res["achievements"]), 1)
        self.assertIn("English", res["languages"])
        self.assertGreaterEqual(len(res["interests"]), 1)

        # Verify app1.py /analyzer classifies this exact two-column PDF cleanly without false rejection
        app1_client = TestClient(app1_fastapi)
        ana = app1_client.post(
            "/analyzer",
            files={"file": ("Gowtham_Kumar_Resume_Updated.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(ana.status_code, 200)
        ana_json = ana.json()
        self.assertTrue(ana_json["is_valid_resume"])
        self.assertEqual(ana_json["document_type"], "resume")
        self.assertTrue(ana_json["allow_autofill"])

    def test_16_resume_variants_no_experience_no_summary_heading_variants_and_multipage(self):
        # A. Student resume without experience and without profile summary + alternate heading variations
        variant_txt = """
        DIVYA BHARATHI

        PERSONAL DETAILS
        divya.b@gmail.com | +91 9840011223
        Coimbatore, Tamil Nadu

        ACADEMIC QUALIFICATIONS
        B.Tech in Artificial Intelligence, PSG College of Technology, 2026

        TECH SKILLS
        Python, FastAPI, Scikit-learn, SQL

        PERSONAL PROJECTS
        - CropYield Predictor: Built ML prediction pipeline using Python and Scikit-learn.
        """
        r_var = parse_and_embed_resume(variant_txt, "student_variant.txt")
        self.assertEqual(r_var["document_type"], "resume")
        self.assertTrue(r_var["allow_autofill"])
        self.assertEqual(r_var["candidate"]["full_name"]["value"], "Divya Bharathi")
        self.assertEqual(r_var["candidate"]["location"]["value"], "Coimbatore, Tamil Nadu")
        self.assertEqual(len(r_var["experience"]), 0)

        # Ensure app1.py /analyzer accepts student resume omitting Summary & Experience
        app1_client = TestClient(app1_fastapi)
        a_resp = app1_client.post("/analyzer", data={"resume_text": variant_txt})
        self.assertEqual(a_resp.status_code, 200)
        self.assertTrue(a_resp.json()["is_valid_resume"])

        # B. Spaced uppercase headings ("E D U C A T I O N") & Multi-page PDF
        mp_doc = pymupdf.open()
        p1 = mp_doc.new_page(width=595, height=842)
        p1.insert_text((50, 60), "RAHUL MENON", fontsize=16)
        p1.insert_text((50, 90), "rahul.menon@gmail.com | +91 9811122233", fontsize=10)
        p1.insert_text((50, 130), "A B O U T   M E", fontsize=11)
        p1.insert_text((50, 150), "Full-stack engineer focused on Python and distributed APIs.", fontsize=10)
        p1.insert_text((50, 190), "E D U C A T I O N", fontsize=11)
        p1.insert_text((50, 210), "B.E Computer Science, Anna University, 2024", fontsize=10)

        p2 = mp_doc.new_page(width=595, height=842)
        p2.insert_text((50, 60), "T E C H N I C A L   S K I L L S", fontsize=11)
        p2.insert_text((50, 80), "Python, FastAPI, React, Docker, PostgreSQL", fontsize=10)
        p2.insert_text((50, 120), "P R O J E C T S", fontsize=11)
        p2.insert_text((50, 140), "- TelemetryHub: High-throughput observability collector in Python and Docker", fontsize=10)
        mp_bytes = mp_doc.tobytes()
        mp_doc.close()

        r_mp = parse_and_embed_resume("", filename="multipage_spaced.pdf", file_bytes=mp_bytes)
        self.assertEqual(r_mp["document_type"], "resume")
        self.assertTrue(r_mp["allow_autofill"])
        self.assertEqual(r_mp["document_structure"]["page_count"], 2)
        self.assertEqual(r_mp["candidate"]["full_name"]["value"], "Rahul Menon")
        self.assertGreaterEqual(len(r_mp["projects"]), 1)

    def test_17_scanned_image_only_pdf_uses_ocr_fallback(self):
        # Create an image-only resume PDF with zero embedded text layer
        img = Image.new("RGB", (1200, 1500), "white")
        draw = ImageDraw.Draw(img)
        try:
            font_lg = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 38)
            font_md = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 28)
        except Exception:
            font_lg = ImageFont.load_default(size=36)
            font_md = ImageFont.load_default(size=26)

        lines_to_draw = [
            (80, 70, "PRIYA SHARMA", font_lg),
            (80, 140, "CONTACT", font_md),
            (80, 185, "priya.sharma@gmail.com | +91 9876501234", font_md),
            (80, 260, "EDUCATION", font_md),
            (80, 305, "B.Tech Computer Science, NIT Trichy, 2025", font_md),
            (80, 380, "TECHNICAL SKILLS", font_md),
            (80, 425, "Python, FastAPI, Docker, SQL", font_md),
            (80, 500, "PROJECTS", font_md),
            (80, 545, "AutoML Studio: Automated model training pipeline", font_md),
        ]
        for x, y, text, fnt in lines_to_draw:
            draw.text((x, y), text, fill="black", font=fnt)

        img_buf = io.BytesIO()
        img.save(img_buf, format="PNG")

        scan_doc = pymupdf.open()
        scan_page = scan_doc.new_page(width=595, height=842)
        scan_page.insert_image(pymupdf.Rect(20, 20, 575, 760), stream=img_buf.getvalue())
        scan_bytes = scan_doc.tobytes()
        scan_doc.close()

        res = parse_and_embed_resume("", filename="scanned_resume.pdf", file_bytes=scan_bytes)
        self.assertEqual(res["document_type"], "resume")
        self.assertTrue(res["allow_autofill"])
        self.assertEqual(res["telemetry"]["extraction_method"], "ocr_rapidocr")
        self.assertEqual(res["pipeline_stages"]["extraction"]["method"], "ocr_rapidocr")
        self.assertIsNotNone(res["candidate"]["full_name"]["value"])
        self.assertIn("Priya", res["candidate"]["full_name"]["value"])

    def test_18_rag_separation_never_hides_non_resume_classification(self):
        random_doc = "Dear Hiring Manager,\n\nI am Arjun Iyer. Please find attached my resume for the position.\n\nSincerely,\nArjun Iyer"
        res = parse_and_embed_resume(random_doc, "letter.txt")
        self.assertEqual(res["document_type"], "cover_letter")
        self.assertFalse(res["allow_autofill"])
        # Even though chunks/embedding telemetry were generated cleanly, classification and autofill remain strictly separate
        self.assertGreater(res["pipeline_stages"]["chunking"]["chunks_count"], 0)
        self.assertFalse(res["pipeline_stages"]["classification"]["allow_autofill"])
        self.assertFalse(res["pipeline_stages"]["autofill"]["enabled"])
        self.assertEqual(res["data"]["fullName"], "")

        # Verify invalid short/non-resume document -> OTHER
        inv_res = parse_and_embed_resume("Grocery list: Milk, Bread, Eggs", "notes.txt")
        self.assertEqual(inv_res["document_type"], "other")
        self.assertFalse(inv_res["allow_autofill"])
        self.assertEqual(inv_res["data"]["fullName"], "")


if __name__ == "__main__":
    unittest.main()
