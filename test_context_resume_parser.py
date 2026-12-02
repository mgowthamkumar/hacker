"""Comprehensive test suite for Context-Aware AI Resume Parser and FastAPI integrations."""

import io
import json
import unittest
from unittest.mock import patch

import docx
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


if __name__ == "__main__":
    unittest.main()
