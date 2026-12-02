import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { parseResumeContextAwareFallback } = require("./context-resume-fallback.js");
const { computeSafeProfileMerge } = require("./resume-autofill-review.js");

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
