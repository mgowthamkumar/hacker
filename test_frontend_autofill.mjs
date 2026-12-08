import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const JSZip = require("jszip");
const { parseResumeContextAwareFallback } = require("./context-resume-fallback.js");
const { computeSafeProfileMerge } = require("./resume-autofill-review.js");
const { extractDocumentTextInNode } = require("./node-layout-extractor.js");

function buildCompressedTwoColumnPdfBuffer() {
    const commands = [
        "BT",
        "/F1 14 Tf 40 750 Td (GOWTHAM KUMAR M) Tj",
        "ET",
        "BT",
        "/F1 11 Tf 40 725 Td (CONTACT) Tj",
        "0 -16 Td (Tiruppur, Tamil Nadu) Tj",
        "0 -16 Td (+91 9876543210) Tj",
        "0 -16 Td (gowtham.kumar@gmail.com) Tj",
        "0 -16 Td (github.com/mgowthamkumar) Tj",
        "0 -22 Td (TECHNICAL SKILLS) Tj",
        "0 -16 Td (Python, FastAPI, React, Docker, SQL) Tj",
        "0 -22 Td (LANGUAGES) Tj",
        "0 -16 Td (English, Tamil) Tj",
        "ET",
        "BT",
        "/F1 11 Tf 320 750 Td (PROFILE) Tj",
        "0 -16 Td (AI Software Engineer building RAG apps.) Tj",
        "0 -22 Td (EDUCATION) Tj",
        "0 -16 Td (B.Tech CSE, PSG Tech, 2025) Tj",
        "0 -22 Td (PROJECTS) Tj",
        "0 -16 Td (AutoHire AI built with FastAPI and React) Tj",
        "0 -22 Td (CERTIFICATIONS) Tj",
        "0 -16 Td (AWS Certified Cloud Practitioner) Tj",
        "ET"
    ].join("\n");

    const compressed = zlib.deflateSync(Buffer.from(commands, "latin1"));
    const objects = [
        Buffer.from("1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n", "latin1"),
        Buffer.from("2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n", "latin1"),
        Buffer.from("3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n", "latin1"),
        Buffer.concat([
            Buffer.from(`4 0 obj<< /Length ${compressed.length} /Filter /FlateDecode >>stream\n`, "latin1"),
            compressed,
            Buffer.from("\nendstream\nendobj\n", "latin1")
        ]),
        Buffer.from("5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n", "latin1")
    ];

    const header = Buffer.from("%PDF-1.4\n", "latin1");
    const offsets = [0];
    let cursor = header.length;
    for (const obj of objects) {
        offsets.push(cursor);
        cursor += obj.length;
    }

    const xrefLines = [`xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`];
    for (let i = 1; i < offsets.length; i += 1) {
        xrefLines.push(`${String(offsets[i]).padStart(10, "0")} 00000 n \n`);
    }
    const trailer = `trailer<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${cursor}\n%%EOF\n`;

    return Buffer.concat([header, ...objects, Buffer.from(xrefLines.join("") + trailer, "latin1")]);
}

async function buildSyntheticDocxBuffer() {
    const zip = new JSZip();
    zip.file(
        "word/header1.xml",
        `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:p><w:r><w:t>Ananya Sharma</w:t></w:r></w:p>
          <w:p><w:r><w:t>Bengaluru, Karnataka | +91 9880011223 | ananya.sharma@gmail.com</w:t></w:r></w:p>
        </w:hdr>`
    );
    zip.file(
        "word/document.xml",
        `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t>PROFESSIONAL SUMMARY</w:t></w:r></w:p>
            <w:p><w:r><w:t>Full-stack Machine Learning developer.</w:t></w:r></w:p>
            <w:p><w:r><w:t>EDUCATION</w:t></w:r></w:p>
            <w:tbl><w:tr>
              <w:tc><w:p><w:r><w:t>B.Tech Information Technology</w:t></w:r></w:p></w:tc>
              <w:tc><w:p><w:r><w:t>NITK Surathkal</w:t></w:r></w:p></w:tc>
              <w:tc><w:p><w:r><w:t>2025</w:t></w:r></w:p></w:tc>
            </w:tr></w:tbl>
            <w:p><w:r><w:t>TECHNICAL SKILLS</w:t></w:r></w:p>
            <w:p><w:r><w:t>Python, FastAPI, PostgreSQL, Docker</w:t></w:r></w:p>
            <w:p><w:r><w:t>PROJECTS</w:t></w:r></w:p>
            <w:p><w:r><w:t>Smart Resume Screener using NLP and React</w:t></w:r></w:p>
          </w:body>
        </w:document>`
    );
    zip.file(
        "word/_rels/document.xml.rels",
        `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <Relationships xmlns="http://schemas.openxmlformats.org/package/relationships">
          <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://github.com/ananyasharma" TargetMode="External"/>
        </Relationships>`
    );
    return zip.generateAsync({ type: "nodebuffer" });
}

test("JS fallback: blocks cover letter starting with Dear Hiring Manager", () => {
    const cl = `Dear Hiring Manager,

I am writing to apply for the Software Engineer role at Acme Corp.
Attached is my resume. Thank you for your time and consideration.

Sincerely,
Rohan Verma`;

    const res = parseResumeContextAwareFallback(cl, "cover_letter.txt");
    assert.equal(res.document_type, "cover_letter");
    assert.equal(res.allow_autofill, false);
    assert.equal(res.data.fullName, "");
    assert.equal(res.data.emailAddress, "");
    assert.equal(res.data.mobileNumber, "");
});

test("JS fallback: excludes recruiter name, HR email, and office/toll-free phones", () => {
    const resume = `Priya Nair
priya.nair@gmail.com | +91 9845012345

Summary
Backend Engineer

Education
B.Tech Computer Science, NIT Warangal, 2024

Technical Skills
Python, FastAPI, PostgreSQL

References
Recruiter Contact: Sarah Jenkins (hr@techcorp.com, +1 800-555-0199)`;

    const res = parseResumeContextAwareFallback(resume, "priya.txt");
    assert.equal(res.document_type, "resume");
    assert.equal(res.allow_autofill, true);
    assert.equal(res.candidate.full_name.value, "Priya Nair");
    assert.equal(res.candidate.email.value, "priya.nair@gmail.com");
    assert.equal(res.candidate.phone.value, "+91 9845012345");
    assert.ok(res.excluded_entities.some(e => e.value === "hr@techcorp.com"));
});

test("JS fallback: handles ambiguous multiple candidate emails without guessing", () => {
    const resume = `Karthik Raj
karthik.one@gmail.com | karthik.two@outlook.com
+91 9845012345

Education
B.E. CSE, RVCE, 2024

Technical Skills
Python, Docker`;

    const res = parseResumeContextAwareFallback(resume, "ambig.txt");
    assert.equal(res.candidate.email.value, null);
    assert.equal(res.candidate.email.status, "ambiguous");
    assert.equal(res.data.emailAddress, "");
    assert.equal(res.candidate.email.candidates.length, 2);
});

test("JS fallback: signature-only name is medium confidence and not auto-prefilled", () => {
    const resume = `CURRICULUM VITAE
Email: arjun.mehta@gmail.com

Education
B.Tech CSE, IIT Roorkee, 2024

Technical Skills
Python, SQL

Declaration
Best regards,
Arjun Mehta`;

    const res = parseResumeContextAwareFallback(resume, "sig_only.txt");
    assert.equal(res.document_type, "cv");
    assert.equal(res.candidate.full_name.value, "Arjun Mehta");
    assert.equal(res.candidate.full_name.confidence_level, "medium");
    assert.equal(res.candidate.full_name.auto_prefill, false);
    assert.equal(res.data.fullName, "");
});

test("computeSafeProfileMerge: never overwrites existing profile values with null/empty or uncertain fields", () => {
    const existingProfile = {
        fullName: "Existing Name",
        emailAddress: "existing@gmail.com",
        mobileNumber: "+91 9999900000",
        skills: "Python"
    };

    const parsedWithMissingAndMedium = {
        allow_autofill: true,
        document_type: "resume",
        candidate: {
            full_name: { value: "Signature Name", confidence_level: "medium", auto_prefill: false, status: "needs_verification" },
            email: { value: null, confidence_level: "missing", auto_prefill: false, status: "missing" },
            phone: { value: null, confidence_level: "missing", auto_prefill: false, status: "missing" },
            dob: { value: "2001-01-15", confidence_level: "high", auto_prefill: true, status: "verified" },
            location: { value: null, confidence_level: "missing", auto_prefill: false, status: "missing" },
            github: { value: "https://github.com/existinguser", confidence_level: "high", auto_prefill: true, status: "verified" },
            linkedin: { value: null, confidence_level: "missing", auto_prefill: false, status: "missing" }
        },
        data: {
            skills: "FastAPI, Docker"
        },
        education: [],
        experience: [],
        projects: [],
        certifications: []
    };

    const merged = computeSafeProfileMerge(existingProfile, parsedWithMissingAndMedium, {});
    assert.equal(merged.applied.fullName, undefined);
    assert.equal(merged.applied.emailAddress, undefined);
    assert.equal(merged.applied.mobileNumber, undefined);
    assert.equal(merged.applied.dob, "2001-01-15");
    assert.equal(merged.applied.githubProfile, "https://github.com/existinguser");
    assert.equal(merged.applied.skills, "Python, FastAPI, Docker");
    assert.ok(merged.preservedExisting.some(p => p.key === "fullName" && p.value === "Existing Name"));
    assert.ok(merged.preservedExisting.some(p => p.key === "emailAddress" && p.value === "existing@gmail.com"));

    // Also verify non-resume blocks all automatic merges
    const blockedMerge = computeSafeProfileMerge(existingProfile, { allow_autofill: false, document_type: "cover_letter" }, {});
    assert.equal(blockedMerge.blocked, true);
    assert.deepEqual(blockedMerge.applied, {});
});

test("Frontend HTML files properly wire review scripts, autocomplete, and native dialog rules", () => {
    const root = process.cwd();
    const regHtml = fs.readFileSync(path.join(root, "register.html"), "utf8");
    const profHtml = fs.readFileSync(path.join(root, "profile.html"), "utf8");
    const analyzerHtml = fs.readFileSync(path.join(root, "analyzer.html"), "utf8");
    const reviewJs = fs.readFileSync(path.join(root, "resume-autofill-review.js"), "utf8");

    assert.match(regHtml, /resume-autofill-review\.js/);
    assert.match(regHtml, /context-resume-fallback\.js/);
    assert.match(regHtml, /id="resumeReviewContainer"/);
    assert.match(regHtml, /ensureConfirmedBeforeSave/);
    assert.match(regHtml, /autocomplete="name"/);
    assert.match(regHtml, /autocomplete="new-password"/);
    assert.match(regHtml, /id="location"/);
    assert.match(regHtml, /id="technicalSkills"/);
    assert.match(regHtml, /id="certificationDetails"/);
    assert.match(regHtml, /id="leetcodeProfile"/);

    assert.match(profHtml, /resume-autofill-review\.js/);
    assert.match(profHtml, /context-resume-fallback\.js/);
    assert.match(profHtml, /id="profileResumeReviewContainer"/);
    assert.match(profHtml, /id="input-location"/);
    assert.match(profHtml, /id="input-certifications"/);
    assert.match(profHtml, /id="input-leetcode"/);
    assert.match(profHtml, /ensureConfirmedBeforeSave/);

    assert.match(analyzerHtml, /context-resume-fallback\.js/);
    assert.match(analyzerHtml, /Context-Aware Ownership Verification/);

    // Modern Web Guidance native <dialog> verification & classification display
    assert.match(reviewJs, /DOCUMENT TYPE:/);
    assert.match(reviewJs, /Classification evidence:/);
    assert.match(reviewJs, /ahBtnRetryExtract/);
    assert.match(reviewJs, /<dialog/);
    assert.match(reviewJs, /showModal\(\)/);
    assert.match(reviewJs, /overscroll-behavior:\s*contain/);
    assert.doesNotMatch(reviewJs, /role="dialog"|aria-modal/);
});

test("Express integration: /api/resume/parse-autofill and non-destructive /api/profile preservation", async () => {
    const app = require("./server.js");
    const usersPath = path.join(process.cwd(), "users.json");
    const hadUsersFile = fs.existsSync(usersPath);
    const originalUsersRaw = hadUsersFile ? fs.readFileSync(usersPath, "utf8") : null;
    const testEmail = "node.integration.test@example.com";

    const srv = await new Promise((resolve) => {
        const instance = app.listen(0, "127.0.0.1", () => resolve(instance));
    });

    try {
        const { port } = srv.address();
        const baseUrl = `http://127.0.0.1:${port}`;

        // 1. Valid resume upload -> allowed autofill
        const resumeFd = new FormData();
        resumeFd.append(
            "resumeFile",
            new Blob([
                "Meera Krishnan\nmeera.krishnan@gmail.com | +91 9840123456\n\nEducation\nB.Tech ECE, Anna University, 2024\n\nTechnical Skills\nPython, TypeScript, FastAPI\n"
            ], { type: "text/plain" }),
            "meera_resume.txt"
        );
        const parseRes = await fetch(`${baseUrl}/api/resume/parse-autofill`, {
            method: "POST",
            body: resumeFd
        });
        assert.equal(parseRes.status, 200);
        const parsed = await parseRes.json();
        assert.equal(parsed.document_type, "resume");
        assert.equal(parsed.allow_autofill, true);
        assert.equal(parsed.candidate.full_name.value, "Meera Krishnan");
        assert.equal(parsed.candidate.email.value, "meera.krishnan@gmail.com");

        // 1b. Binary real workspace PDF upload via Express CLI bridge (/api/resume/parse-autofill)
        const existingPdfPath = path.join(process.cwd(), "uploads", "1786127295526-Gowtham_Kumar_Resume.pdf");
        if (fs.existsSync(existingPdfPath)) {
            const pdfBuf = fs.readFileSync(existingPdfPath);
            const pdfFd = new FormData();
            pdfFd.append("resumeFile", new Blob([pdfBuf], { type: "application/pdf" }), "Gowtham_Kumar_Resume_Updated.pdf");
            const pdfParseRes = await fetch(`${baseUrl}/api/resume/parse-autofill`, {
                method: "POST",
                body: pdfFd
            });
            assert.equal(pdfParseRes.status, 200);
            const pdfParsed = await pdfParseRes.json();
            assert.equal(pdfParsed.document_type, "resume");
            assert.equal(pdfParsed.allow_autofill, true);
            assert.equal(pdfParsed.candidate.full_name.value, "Gowtham Kumar");
        }

        // 2. Cover letter upload -> blocked autofill
        const coverFd = new FormData();
        coverFd.append(
            "resumeFile",
            new Blob([
                "Dear Hiring Manager,\n\nI am writing to apply for the ML Engineer position at Acme Labs. Enclosed is my resume.\n\nSincerely,\nRohan Verma"
            ], { type: "text/plain" }),
            "cover_letter.txt"
        );
        const clRes = await fetch(`${baseUrl}/api/resume/parse-autofill`, {
            method: "POST",
            body: coverFd
        });
        assert.equal(clRes.status, 200);
        const clJson = await clRes.json();
        assert.equal(clJson.document_type, "cover_letter");
        assert.equal(clJson.allow_autofill, false);
        assert.equal(clJson.data.fullName, "");

        // 3. Register + session cookie + non-destructive PUT /api/profile
        const regRes = await fetch(`${baseUrl}/api/auth/register`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                name: "Meera Krishnan",
                email: testEmail,
                password: "StrongPassword123!"
            })
        });
        assert.equal(regRes.status, 201);
        const setCookie = regRes.headers.get("set-cookie") || "";
        const cookieHeader = setCookie.split(";")[0];
        assert.match(cookieHeader, /^session=/);

        // Save initial complete profile
        const initPut = await fetch(`${baseUrl}/api/profile`, {
            method: "PUT",
            headers: {
                "Content-Type": "application/json",
                Cookie: cookieHeader
            },
            body: JSON.stringify({
                fullName: "Meera Krishnan",
                emailAddress: testEmail,
                mobileNumber: "+91 9840123456",
                skills: "Python, FastAPI"
            })
        });
        assert.equal(initPut.status, 200);

        // Attempt partial overwrite with null and empty strings
        const partialPut = await fetch(`${baseUrl}/api/profile`, {
            method: "PUT",
            headers: {
                "Content-Type": "application/json",
                Cookie: cookieHeader
            },
            body: JSON.stringify({
                fullName: "Meera Krishnan",
                emailAddress: testEmail,
                mobileNumber: "",
                githubProfile: null,
                skills: "",
                location: "Chennai, India"
            })
        });
        assert.equal(partialPut.status, 200);
        const partialJson = await partialPut.json();
        assert.equal(partialJson.profile.mobileNumber, "+91 9840123456");
        assert.equal(partialJson.profile.skills, "Python, FastAPI");
        assert.equal(partialJson.profile.location, "Chennai, India");

        // Confirm via GET /api/profile
        const getProf = await fetch(`${baseUrl}/api/profile`, {
            headers: { Cookie: cookieHeader }
        });
        assert.equal(getProf.status, 200);
        const getProfJson = await getProf.json();
        assert.equal(getProfJson.profile.mobileNumber, "+91 9840123456");
        assert.equal(getProfJson.profile.skills, "Python, FastAPI");
    } finally {
        await new Promise((resolve) => srv.close(resolve));
        if (hadUsersFile && originalUsersRaw !== null) {
            fs.writeFileSync(usersPath, originalUsersRaw, "utf8");
        } else if (!hadUsersFile && fs.existsSync(usersPath)) {
            fs.unlinkSync(usersPath);
        }
    }
});

test("Node layout extractor: separates compressed two-column PDF & parses DOCX XML cleanly", async () => {
    const twoColPdfBuf = buildCompressedTwoColumnPdfBuffer();
    const extractedPdf = await extractDocumentTextInNode(twoColPdfBuf, "Gowtham_Kumar_Resume_Updated.pdf");
    assert.equal(extractedPdf.columnCount, 2);
    assert.equal(extractedPdf.method, "node-pdfjs-two-column");
    assert.match(extractedPdf.text, /GOWTHAM KUMAR M/);
    // Ensure left-column TECHNICAL SKILLS stays with Python rather than merging right-column PROFILE/PROJECTS
    assert.doesNotMatch(extractedPdf.text, /GOWTHAM KUMAR M\s+PROFILE/);
    assert.doesNotMatch(extractedPdf.text, /TECHNICAL SKILLS\s+PROJECTS/);

    const docxBuf = await buildSyntheticDocxBuffer();
    const extractedDocx = await extractDocumentTextInNode(docxBuf, "ananya_resume.docx");
    assert.equal(extractedDocx.method, "node-jszip-docx");
    assert.match(extractedDocx.text, /Ananya Sharma/);
    assert.match(extractedDocx.text, /NITK Surathkal/);
    assert.match(extractedDocx.text, /https:\/\/github\.com\/ananyasharma/);
});

test("Vercel serverless mode: parses compressed two-column PDF, DOCX, and persists profile in os.tmpdir()", async () => {
    const app = require("./server.js");
    const prevVercel = process.env.VERCEL;
    process.env.VERCEL = "1";
    const tmpUsersPath = path.join(os.tmpdir(), "autohire-users.json");
    const usersPath = path.join(process.cwd(), "users.json");
    const originalUsersRaw = fs.existsSync(usersPath) ? fs.readFileSync(usersPath, "utf8") : null;
    if (fs.existsSync(tmpUsersPath)) {
        fs.unlinkSync(tmpUsersPath);
    }

    const srv = await new Promise((resolve) => {
        const instance = app.listen(0, "127.0.0.1", () => resolve(instance));
    });

    try {
        const { port } = srv.address();
        const baseUrl = `http://127.0.0.1:${port}`;
        const twoColPdfBuf = buildCompressedTwoColumnPdfBuffer();

        // 1. Auto-fill parse on compressed two-column PDF in pure Node (VERCEL=1)
        const fd1 = new FormData();
        fd1.append("resumeFile", new Blob([twoColPdfBuf], { type: "application/pdf" }), "Gowtham_Kumar_Resume_Updated.pdf");
        const parseRes = await fetch(`${baseUrl}/api/resume/parse-autofill`, { method: "POST", body: fd1 });
        assert.equal(parseRes.status, 200);
        const parsed = await parseRes.json();
        assert.equal(parsed.document_type, "resume");
        assert.equal(parsed.allow_autofill, true);
        assert.equal(parsed.column_count, 2);
        assert.equal(parsed.extraction_method, "node-pdfjs-two-column");
        assert.equal(parsed.candidate.full_name.value, "Gowtham Kumar M");
        assert.equal(parsed.candidate.email.value, "gowtham.kumar@gmail.com");
        assert.equal(parsed.candidate.phone.value, "+91 9876543210");
        assert.match(parsed.candidate.location.value || "", /Tiruppur/i);

        // 2. RAG /api/analyzer on compressed two-column PDF in VERCEL=1
        const fd2 = new FormData();
        fd2.append("file", new Blob([twoColPdfBuf], { type: "application/pdf" }), "Gowtham_Kumar_Resume_Updated.pdf");
        const analyzerRes = await fetch(`${baseUrl}/api/analyzer`, { method: "POST", body: fd2 });
        assert.equal(analyzerRes.status, 200);
        const analyzed = await analyzerRes.json();
        assert.equal(analyzed.is_valid_resume, true);
        assert.equal(analyzed.document_type, "resume");

        // 3. Real workspace PDF regression check in pure Node VERCEL=1 mode (no Python!)
        const existingPdfPath = path.join(process.cwd(), "uploads", "1786127295526-Gowtham_Kumar_Resume.pdf");
        if (fs.existsSync(existingPdfPath)) {
            const realBuf = fs.readFileSync(existingPdfPath);
            const fdRealParse = new FormData();
            fdRealParse.append("resumeFile", new Blob([realBuf], { type: "application/pdf" }), "Gowtham_Kumar_Resume_Updated.pdf");
            const realParseRes = await fetch(`${baseUrl}/api/resume/parse-autofill`, { method: "POST", body: fdRealParse });
            assert.equal(realParseRes.status, 200);
            const realParsed = await realParseRes.json();
            assert.equal(realParsed.document_type, "resume");
            assert.equal(realParsed.allow_autofill, true);
            assert.equal(realParsed.candidate.full_name.value, "Gowtham Kumar");

            const fdRealAnalyze = new FormData();
            fdRealAnalyze.append("file", new Blob([realBuf], { type: "application/pdf" }), "Gowtham_Kumar_Resume_Updated.pdf");
            const realAnalyzeRes = await fetch(`${baseUrl}/api/analyzer`, { method: "POST", body: fdRealAnalyze });
            assert.equal(realAnalyzeRes.status, 200);
            const realAnalyzed = await realAnalyzeRes.json();
            assert.equal(realAnalyzed.is_valid_resume, true);
            assert.equal(realAnalyzed.document_type, "resume");
        }

        // 4. DOCX upload in VERCEL=1 mode
        const docxBuf = await buildSyntheticDocxBuffer();
        const fdDocx = new FormData();
        fdDocx.append(
            "resumeFile",
            new Blob([docxBuf], { type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" }),
            "ananya_resume.docx"
        );
        const docxRes = await fetch(`${baseUrl}/api/resume/parse-autofill`, { method: "POST", body: fdDocx });
        assert.equal(docxRes.status, 200);
        const docxParsed = await docxRes.json();
        assert.equal(docxParsed.document_type, "resume");
        assert.equal(docxParsed.allow_autofill, true);
        assert.equal(docxParsed.extraction_method, "node-jszip-docx");
        assert.equal(docxParsed.candidate.full_name.value, "Ananya Sharma");
        assert.equal(docxParsed.candidate.email.value, "ananya.sharma@gmail.com");

        // 5. Writable users store goes to os.tmpdir() on Vercel without mutating repo users.json
        const regRes = await fetch(`${baseUrl}/api/auth/register`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                name: "Vercel Smoke User",
                email: "vercel.smoke.test@example.com",
                password: "StrongPassword123!"
            })
        });
        assert.equal(regRes.status, 201);
        assert.ok(fs.existsSync(tmpUsersPath));
        const tmpUsers = JSON.parse(fs.readFileSync(tmpUsersPath, "utf8"));
        assert.ok(tmpUsers.some(u => u.email === "vercel.smoke.test@example.com"));
        if (originalUsersRaw !== null) {
            assert.equal(fs.readFileSync(usersPath, "utf8"), originalUsersRaw);
        }
    } finally {
        if (prevVercel === undefined) {
            delete process.env.VERCEL;
        } else {
            process.env.VERCEL = prevVercel;
        }
        await new Promise((resolve) => srv.close(resolve));
        if (fs.existsSync(tmpUsersPath)) {
            fs.unlinkSync(tmpUsersPath);
        }
    }
});

test("Render backend URL wiring in api-config.js, sw.js, Express /health & /api/chat proxy", async () => {
    const http = require("node:http");
    const root = process.cwd();
    const apiConfig = fs.readFileSync(path.join(root, "api-config.js"), "utf8");
    const swJs = fs.readFileSync(path.join(root, "sw.js"), "utf8");
    const backendPy = fs.readFileSync(path.join(root, "backendreal.py"), "utf8");
    const mockRenderUrl = "https://mock-autohire-render.example";

    assert.ok(!apiConfig.includes("up.railway.app"));
    assert.match(apiConfig, /AUTOHIRE_RENDER_ORIGIN/);
    assert.match(apiConfig, /AUTOHIRE_BACKEND_ORIGIN/);
    assert.match(apiConfig, /AUTOHIRE_RAG_CHAT_ORIGIN/);
    assert.match(apiConfig, /autohire-pwa-v7/);
    assert.match(swJs, /autohire-pwa-v7/);
    assert.ok(!backendPy.includes("up.railway.app"));
    assert.match(backendPy, /RENDER_BACKEND_URL/);
    assert.match(backendPy, /resolve_external_backend_url/);

    for (const htmlFile of ["sign-in.html", "chatbot.html", "analyzer.html", "dashboard.html", "register.html", "profile.html"]) {
        const html = fs.readFileSync(path.join(root, htmlFile), "utf8");
        assert.ok(!html.includes("up.railway.app"), `${htmlFile} should not hardcode Railway backend URL`);
        assert.match(html, /AUTOHIRE_RENDER_ORIGIN/, `${htmlFile} should wire AUTOHIRE_RENDER_ORIGIN`);
    }

    const app = require("./server.js");
    const prevRagPort = process.env.RAG_CHAT_PORT;
    const prevVercel = process.env.VERCEL;
    const prevRenderUrl = process.env.RENDER_BACKEND_URL;
    delete process.env.VERCEL;
    process.env.RENDER_BACKEND_URL = mockRenderUrl;

    const stubRag = http.createServer((req, res) => {
        if (req.url === "/api/chat" && req.method === "POST") {
            let body = "";
            req.on("data", chunk => { body += chunk; });
            req.on("end", () => {
                const parsed = JSON.parse(body || "{}");
                res.writeHead(200, { "Content-Type": "application/json" });
                res.end(JSON.stringify({
                    user: parsed.user_email,
                    query: parsed.query,
                    retrieved_context: ["Mock RAG context"],
                    answer: "Based on knowledge base:\nMock RAG context"
                }));
            });
            return;
        }
        res.writeHead(404);
        res.end();
    });

    await new Promise(resolve => stubRag.listen(0, "127.0.0.1", resolve));
    const stubPort = stubRag.address().port;
    process.env.RAG_CHAT_PORT = String(stubPort);

    const srv = await new Promise(resolve => {
        const instance = app.listen(0, "127.0.0.1", () => resolve(instance));
    });

    try {
        const { port } = srv.address();
        const baseUrl = `http://127.0.0.1:${port}`;
        const healthRes = await fetch(`${baseUrl}/health`);
        assert.equal(healthRes.status, 200);
        const healthJson = await healthRes.json();
        assert.equal(healthJson.status, "ok");
        assert.equal(healthJson.platform, "Render");
        assert.equal(healthJson.renderBackendUrl, mockRenderUrl);

        const chatRes = await fetch(`${baseUrl}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: "Alice email", user_email: "alice@example.com" })
        });
        assert.equal(chatRes.status, 200);
        const chatJson = await chatRes.json();
        assert.equal(chatJson.query, "Alice email");
        assert.deepEqual(chatJson.retrieved_context, ["Mock RAG context"]);
    } finally {
        await new Promise(resolve => srv.close(resolve));
        await new Promise(resolve => stubRag.close(resolve));
        if (prevRagPort === undefined) delete process.env.RAG_CHAT_PORT;
        else process.env.RAG_CHAT_PORT = prevRagPort;
        if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
        if (prevRenderUrl === undefined) delete process.env.RENDER_BACKEND_URL;
        else process.env.RENDER_BACKEND_URL = prevRenderUrl;
    }
});
