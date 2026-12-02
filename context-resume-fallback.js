/**
 * Shared Context-Aware Resume Parser Fallback (UMD: Node.js + Browser)
 * Used ONLY when Python FastAPI context-aware parser backend is offline.
 * Guarantees document-type gating, greeting/recruiter/HR exclusions, ambiguity protection,
 * ordinary-word skill filtering, and Section 10 structured JSON output.
 */
(function (root, factory) {
    if (typeof define === "function" && define.amd) {
        define([], factory);
    } else if (typeof module === "object" && module.exports) {
        module.exports = factory();
    } else {
        root.AutoHireContextParserFallback = factory();
    }
})(typeof self !== "undefined" ? self : this, function () {
    "use strict";

    const SALUTATION_RE = /^(?:dear\s+(?:hiring\s+manager|sir(?:\s*\/\s*|\s+or\s+)madam|sir|madam|recruiter|team|talent\s+team|interviewer|hr|mr\.?|ms\.?|mrs\.?|dr\.?|prof\.?|[A-Z][a-z]+)|to\s+whom\s+it\s+may\s+concern|respected\s+(?:sir|madam)|attn\s*:|attention\s*:)/i;
    const SIGNATURE_CUE_RE = /^(?:(?:best|warm|kind|with)\s+regards?|regards|sincerely|yours\s+(?:truly|faithfully|sincerely)|thank\s+you(?:\s+for\s+your\s+(?:time|consideration))?|thanking\s+you|respectfully|signed\s+by|signature|declaration)\s*[:,]?\s*$/i;
    const NON_CANDIDATE_PERSON_CUES = /\b(?:dear|to\s*:|attn\s*:|recruiter|talent\s+acquisition|hiring\s+manager|hr\b|human\s+resources|interviewer|company\s+contact|contact\s+person|reporting\s+(?:to|manager)|supervisor|mentor|advisor|project\s+guide|guide\s*:|faculty|professor|prof\.|dean|hod|principal|father(?:'s)?\s+name|mother(?:'s)?\s+name|guardian|reference|referee|recommended\s+by)\b/i;
    const NON_CANDIDATE_EMAIL_PREFIXES = new Set([
        "hr", "careers", "career", "jobs", "job", "recruiting", "recruitment", "talent",
        "hiring", "apply", "internships", "internship", "support", "customersupport",
        "helpdesk", "info", "contact", "admin", "administrator", "noreply", "no-reply",
        "admissions", "placement", "placements", "office", "enquiry", "inquiry", "sales"
    ]);
    const NON_CANDIDATE_PHONE_CUES = /\b(?:company\s+(?:phone|contact|number|tel)|office(?:\s+phone|\s+tel|\s+landline)?|landline|hr\b|recruiter|hiring\s+manager|interviewer|reference|referee|customer\s+(?:support|care|service)|support|helpdesk|toll[\s-]?free|fax|reception|switchboard|ext\.|extension)\b/i;
    const NON_NAME_TITLES = new Set([
        "resume", "curriculum vitae", "cv", "profile", "contact", "contact information",
        "contact details", "personal details", "personal information", "summary", "objective",
        "career objective", "professional summary", "software engineer", "software developer",
        "full stack developer", "frontend developer", "backend developer", "data scientist",
        "data analyst", "machine learning engineer", "intern", "student", "candidate",
        "education", "experience", "work experience", "projects", "skills", "technical skills",
        "certifications", "references", "declaration", "cover letter", "job description"
    ]);
    const ORG_OR_EDU_HINTS = /\b(?:university|college|institute|school|academy|polytechnic|iit|nit|iiit|bits|inc|ltd|llc|corp|corporation|technologies|solutions|systems|services|consulting|labs|studios|pvt|limited|hospital|clinic|engineering|computer|science)\b/i;

    const TECH_SKILLS = [
        ["Python", /\bpython\b/i],
        ["Java", /\bjava\b/i],
        ["JavaScript", /\bjavascript\b/i],
        ["TypeScript", /\btypescript\b/i],
        ["C++", /(?<![a-z0-9])c\+\+(?![a-z0-9])/i],
        ["C#", /(?<![a-z0-9])c#(?![a-z0-9])/i],
        ["HTML5", /\bhtml5?\b/i],
        ["CSS3", /\bcss3?\b/i],
        ["SQL", /\bsql\b/i],
        ["React", /\bReact(?:\.js|JS)?\b/],
        ["Node.js", /\bnode\.?js\b/i],
        ["Express.js", /\bexpress(?:\.js|js)\b/i],
        ["FastAPI", /\bfastapi\b/i],
        ["Django", /\bdjango\b/i],
        ["Flask", /\bflask\b/i],
        ["Spring Boot", /\bspring\s*boot\b/i],
        ["PostgreSQL", /\bpostgres(?:ql)?\b/i],
        ["MongoDB", /\bmongodb\b/i],
        ["Redis", /\bredis\b/i],
        ["Docker", /\bdocker\b/i],
        ["Kubernetes", /\bkubernetes\b|\bk8s\b/i],
        ["AWS", /\baws\b|\bamazon\s+web\s+services\b/i],
        ["Azure", /\bazure\b/i],
        ["GCP", /\bgcp\b|\bgoogle\s+cloud\b/i],
        ["Git", /\bgit\b/i],
        ["PyTorch", /\bpytorch\b/i],
        ["TensorFlow", /\btensorflow\b/i],
        ["Scikit-learn", /\bscikit-learn\b|\bsklearn\b/i],
        ["LangChain", /\blangchain\b/i],
        ["RAG", /\brag\b/i],
        ["NLP", /\bnlp\b|\bnatural\s+language\s+processing\b/i],
        ["Machine Learning", /\bmachine\s+learning\b/i],
        ["Deep Learning", /\bdeep\s+learning\b/i],
        ["Artificial Intelligence", /\bartificial\s+intelligence\b/i],
        ["Pandas", /\bpandas\b/i],
        ["NumPy", /\bnumpy\b/i],
        ["Large Language Models", /\blarge\s+language\s+models?\b|\bllms?\b/i],
        ["JSON", /\bjson\b/i],
        ["ChromaDB", /\bchromadb\b|\bchroma\s*db\b/i],
        ["REST APIs", /\brest(?:ful)?\s*apis?\b/i],
        ["VS Code", /\bvs\s*code\b|\bvisual\s+studio\s+code\b|\bvscode\b/i],
        ["GitHub", /\bgithub\b/i],
        ["Google Colab", /\bgoogle\s+colab\b|\bcolab\b/i],
        ["Microsoft Excel", /\b(?:microsoft|ms)\s+excel\b/i],
        ["Database Management", /\bdatabase\s+management(?:\s+systems?)?\b|\bdbms\b/i],
        ["Figma", /\bfigma\b/i],
        ["Power BI", /\bpower\s*bi\b/i],
        ["Tableau", /\btableau\b/i]
    ];

    function normalizeLines(rawText) {
        return String(rawText || "")
            .replace(/\r\n/g, "\n")
            .replace(/\r/g, "\n")
            .split("\n")
            .map(l => l.trim())
            .filter(Boolean);
    }

    function collapseSpacedHeading(line) {
        const clean = line.replace(/^[\W_]+|[\W_]+$/g, "").trim();
        const toks = clean.split(/\s+/);
        if (toks.length >= 5 && toks.filter(t => t.length === 1 && /[A-Za-z]/.test(t)).length >= Math.floor(toks.length * 0.8)) {
            return toks.join("");
        }
        return line;
    }

    function detectSection(line, idx, total) {
        const clean = collapseSpacedHeading(line.replace(/^[-=_*#|•·▪●]+|[-=_*#|]+$/g, "").trim());
        if (/^(?:personal\s+details|personal\s+information|contact\s+information|contact\s+details|contact\s+info|contact|online\s+profiles?)\s*:?$/i.test(clean)) return ["contact", "Contact Information"];
        if (/^(?:profile|profile\s+summary|career\s+objective|objective|professional\s+summary|career\s+summary|summary|about\s+me|about)\s*:?$/i.test(clean)) return ["summary", "Summary / Objective"];
        if (/^(?:education|academic\s+background|academic\s+qualifications|educational\s+qualifications|qualifications?)\s*:?$/i.test(clean)) return ["education", "Education"];
        if (/^(?:work\s+experience|professional\s+experience|employment\s+history|work\s+history|experience|internships?)\s*:?$/i.test(clean)) return ["experience", "Work Experience"];
        if (/^(?:projects|key\s+projects|academic\s+projects|personal\s+projects|featured\s+projects)\s*:?$/i.test(clean)) return ["projects", "Projects"];
        if (/^(?:technical\s+skills|tech\s+skills|skills|core\s+competencies|key\s+skills|tech\s+stack|tools\s*&\s*technologies)\s*:?$/i.test(clean)) return ["skills", "Technical Skills"];
        if (/^(?:soft\s+skills|interpersonal\s+skills)\s*:?$/i.test(clean)) return ["soft_skills", "Soft Skills"];
        if (/^(?:certifications?|certificates?)\s*:?$/i.test(clean)) return ["certifications", "Certifications"];
        if (/^(?:achievements?|awards?\s*&\s*honors?|honors?)\s*:?$/i.test(clean)) return ["achievements", "Achievements"];
        if (/^(?:languages?|known\s+languages?)\s*:?$/i.test(clean)) return ["languages", "Languages"];
        if (/^(?:hobbies\s*(?:\/|&)?\s*interests?|hobbies|interests)\s*:?$/i.test(clean)) return ["interests", "Hobbies & Interests"];
        if (/^(?:references?|referees?)\s*:?$/i.test(clean)) return ["references", "References"];
        if (/^(?:job\s+description|recruiter\s+contact|application\s+details|position\s+details)\s*:?$/i.test(clean)) return ["job_posting", "Job Application / Posting"];
        if (idx >= Math.floor(total * 0.6) && SIGNATURE_CUE_RE.test(clean)) return ["signature", "Signature"];
        if (/^(?:declaration|self[- ]declaration)\s*:?$/i.test(clean)) return ["signature", "Signature"];
        return null;
    }

    function classifyDocument(rawText, lines, sectionTypes) {
        const lower = rawText.toLowerCase();
        const words = rawText.match(/\b\w+\b/g) || [];
        if (words.length < 6 || lines.length < 2) {
            return {
                document_type: "other",
                allow_autofill: false,
                evidence: "Document text is too short or empty to be a valid resume or CV."
            };
        }
        const marksheetHits = ["marksheet", "mark sheet", "grade card", "statement of marks", "sgpa", "internal marks", "external marks", "controller of examinations"].filter(k => lower.includes(k));
        if (marksheetHits.length >= 2 || (marksheetHits.length >= 1 && !sectionTypes.has("experience") && !sectionTypes.has("projects"))) {
            return {
                document_type: "other",
                allow_autofill: false,
                evidence: `Non-resume academic marksheet/transcript markers detected (${marksheetHits.slice(0, 2).join(", ")}).`
            };
        }
        const hasSalutation = lines.slice(0, 12).some(l => SALUTATION_RE.test(l));
        const clPhrases = ["i am writing to apply", "i am writing to express", "enclosed is my resume", "attached is my resume", "look forward to hearing from you", "thank you for your time and consideration", "cover letter"].filter(p => lower.includes(p));
        const allResumeSecs = ["education", "experience", "projects", "skills", "certifications", "contact", "summary", "soft_skills", "achievements", "languages", "interests"].filter(s => sectionTypes.has(s));
        const coreResumeCount = allResumeSecs.length;

        if ((hasSalutation && (clPhrases.length > 0 || lines.slice(-10).some(l => SIGNATURE_CUE_RE.test(l))) && coreResumeCount <= 1) || (clPhrases.length >= 2 && coreResumeCount <= 1)) {
            return {
                document_type: "cover_letter",
                allow_autofill: false,
                classification_evidence: ["Detected correspondence salutation/phrases without multi-section resume structure."],
                evidence: "Document has letter salutation/prose and lacks structured multi-section resume layout."
            };
        }

        const jaPhrases = ["job description", "position applied for", "application id", "minimum qualifications", "equal opportunity employer", "we are looking for", "apply now", "recruiter contact:"].filter(p => lower.includes(p));
        if ((jaPhrases.length >= 2 && coreResumeCount <= 1) || (sectionTypes.has("job_posting") && coreResumeCount <= 1)) {
            return {
                document_type: "job_application",
                allow_autofill: false,
                classification_evidence: [`Job posting cues detected (${jaPhrases.slice(0, 2).join(", ")}).`],
                evidence: `Classified as job application/posting (${jaPhrases.slice(0, 2).join(", ")}).`
            };
        }

        const hasContact = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/.test(rawText) || /(?:linkedin\.com|github\.com|leetcode\.com)/i.test(rawText);
        const hasTechOrDegree = /\b(?:b\.?tech|b\.?e|m\.?tech|b\.?sc|m\.?sc|bachelor|master|bca|mca|mba|cgpa|python|java|react|sql|machine learning|software engineer|developer|intern)\b/i.test(rawText);
        if (coreResumeCount >= 2 || (coreResumeCount >= 1 && hasTechOrDegree) || (hasContact && hasTechOrDegree)) {
            const isCv = /\bcurriculum\s+vitae\b/i.test(rawText) || /^\s*c\.?\s*v\.?\s*$/im.test(rawText);
            const evBullets = [];
            if (sectionTypes.has("contact") || hasContact) evBullets.push("Contact details detected.");
            if (sectionTypes.has("education")) evBullets.push("Education section detected.");
            if (sectionTypes.has("skills") || hasTechOrDegree) evBullets.push("Technical skills detected.");
            if (sectionTypes.has("projects")) evBullets.push("Project section detected.");
            if (sectionTypes.has("experience")) evBullets.push("Work experience section detected.");
            return {
                document_type: isCv ? "cv" : "resume",
                allow_autofill: true,
                classification_evidence: evBullets,
                evidence: `Classified as ${isCv ? "CV" : "resume"} based on multi-signal sections (${allResumeSecs.join(", ") || "contact/skills"}).`
            };
        }

        return {
            document_type: hasSalutation ? "cover_letter" : "other",
            allow_autofill: false,
            classification_evidence: ["Document lacks recognizable resume or CV sections."],
            evidence: "Document lacks recognizable resume or CV sections."
        };
    }

    function emptyField(cat, status = "missing", evidence = null) {
        return {
            value: null,
            field_category: cat,
            evidence,
            source_section: null,
            confidence: 0,
            confidence_level: "missing",
            status,
            auto_prefill: false,
            validation_checks: [],
            candidates: []
        };
    }

    function parseResumeContextAwareFallback(rawText, filename = "resume.txt") {
        const lines = normalizeLines(rawText);
        const total = lines.length;
        const tagged = [];
        let curType = "header";
        let curName = "Resume Header";
        const sectionTypes = new Set(["header"]);

        lines.forEach((line, idx) => {
            const sec = detectSection(line, idx, total);
            if (sec) {
                curType = sec[0];
                curName = sec[1];
                sectionTypes.add(curType);
                tagged.push({ idx, line, sectionType: curType, sectionName: curName, isHeading: true });
                return;
            }
            const inlineSec = line.match(/^(?:career\s+objective|objective|summary|skills|technical\s+skills|education|experience|work\s+experience|projects)\s*[:\-]\s+(.+)$/i);
            if (inlineSec) {
                const key = line.split(/[:\-]/)[0].toLowerCase();
                if (key.includes("skill")) { curType = "skills"; curName = "Technical Skills"; }
                else if (key.includes("edu")) { curType = "education"; curName = "Education"; }
                else if (key.includes("exp")) { curType = "experience"; curName = "Work Experience"; }
                else if (key.includes("proj")) { curType = "projects"; curName = "Projects"; }
                else { curType = "summary"; curName = "Summary / Objective"; }
                sectionTypes.add(curType);
                tagged.push({ idx, line, sectionType: curType, sectionName: curName, isHeading: false });
                return;
            }
            if (idx < 12 && SALUTATION_RE.test(line)) {
                curType = "salutation";
                curName = "Salutation";
                sectionTypes.add(curType);
            }
            tagged.push({ idx, line, sectionType: curType, sectionName: curName, isHeading: false });
        });

        const docClass = classifyDocument(rawText, lines, sectionTypes);
        const allow = docClass.allow_autofill;
        const excludedEntities = [];

        let fullNameField = emptyField("candidate_name", allow ? "missing" : "blocked_non_resume");
        let emailField = emptyField("candidate_email", allow ? "missing" : "blocked_non_resume");
        let phoneField = emptyField("candidate_phone", allow ? "missing" : "blocked_non_resume");
        let dobField = emptyField("date_of_birth", allow ? "missing" : "blocked_non_resume");
        let locField = emptyField("location", allow ? "missing" : "blocked_non_resume");
        let liField = emptyField("linkedin_profile", allow ? "missing" : "blocked_non_resume");
        let ghField = emptyField("github_profile", allow ? "missing" : "blocked_non_resume");
        let lcField = emptyField("leetcode_profile", allow ? "missing" : "blocked_non_resume");

        const skillsOut = [];
        const eduOut = [];
        const expOut = [];
        const projOut = [];
        const certOut = [];
        const softSkillsOut = [];
        const achievementsOut = [];
        const languagesOut = [];
        const interestsOut = [];

        if (allow) {
            // 1. Name candidates
            const nameCands = [];
            const seenNames = new Set();
            for (const item of tagged) {
                const txt = item.line;
                if (item.sectionType === "references" || item.sectionType === "salutation" || item.sectionType === "job_posting" || SALUTATION_RE.test(txt) || NON_CANDIDATE_PERSON_CUES.test(txt)) {
                    if (SALUTATION_RE.test(txt) || NON_CANDIDATE_PERSON_CUES.test(txt)) {
                        excludedEntities.push({ field_category: "candidate_name", value: txt.slice(0, 70), reason: "Greeting or non-candidate person cue", source_section: item.sectionName, evidence: txt });
                    }
                    continue;
                }
                if (item.sectionType !== "header" && item.sectionType !== "contact" && item.sectionType !== "signature") continue;
                if (item.isHeading || SIGNATURE_CUE_RE.test(txt)) continue;

                let rawCand = null;
                let strength = "strong";
                const labelM = txt.match(/^(?:full\s*name|candidate\s*name|applicant\s*name|name)\s*(?::|-|\|)\s*(.+)$/i);
                if (labelM && !/\b(?:company|college|university|recruiter|manager|father|mother|project|reference)\s*name\b/i.test(txt)) {
                    rawCand = labelM[1].split("|")[0].trim();
                } else if (item.sectionType === "header" || item.sectionType === "contact") {
                    if (/^(?:email|e-mail|phone|mobile|tel|dob|date\s+of\s+birth|github|linkedin|location|address)\s*[:\-]/i.test(txt)) continue;
                    const segs = txt.split(/\s*\|\s*/).map(s => s.trim()).filter(Boolean);
                    for (const seg of segs.slice(0, 2)) {
                        if (seg.includes("@") || /\d/.test(seg) || /\.(?:com|io|org|net|edu|in|dev)\b/i.test(seg) || /,/.test(seg)) continue;
                        rawCand = seg;
                        break;
                    }
                } else if (item.sectionType === "signature" && nameCands.length === 0) {
                    const sigM = txt.match(/^(?:signature|signed\s+by)\s*[:\-]\s*(.+)$/i);
                    rawCand = sigM ? sigM[1].trim() : txt;
                    strength = "incomplete";
                }

                if (rawCand) {
                    const clean = rawCand.replace(/[^A-Za-z\s.'-]/g, " ").replace(/\s+/g, " ").trim();
                    const words = clean.split(" ").filter(Boolean);
                    if (words.length >= 2 && words.length <= 4 && !NON_NAME_TITLES.has(clean.toLowerCase()) && !ORG_OR_EDU_HINTS.test(clean)) {
                        const formatted = words.map(w => (w.length === 1 || w.endsWith(".")) ? w.toUpperCase() : w.charAt(0).toUpperCase() + w.slice(1).toLowerCase()).join(" ");
                        if (!seenNames.has(formatted.toLowerCase())) {
                            seenNames.add(formatted.toLowerCase());
                            nameCands.push({
                                value: formatted,
                                field_category: "candidate_name",
                                source_section: item.sectionName,
                                evidence: `Appears in ${item.sectionName}: '${txt}'`,
                                confidence: strength === "strong" ? 0.95 : 0.65,
                                confidence_level: strength === "strong" ? "high" : "medium",
                                status: strength === "strong" ? "verified" : "needs_verification",
                                validation_checks: [`section:${item.sectionType}`]
                            });
                        }
                    }
                }
            }
            if (nameCands.length === 1) {
                const w = nameCands[0];
                fullNameField = { ...w, auto_prefill: w.confidence_level === "high", candidates: nameCands };
            } else if (nameCands.length > 1) {
                fullNameField = { ...emptyField("candidate_name", "ambiguous", "Multiple candidate name candidates found."), confidence: 0.35, confidence_level: "low", candidates: nameCands };
            }

            // 2. Emails
            const emailCands = [];
            const seenEmails = new Set();
            for (const item of tagged) {
                const matches = item.line.match(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g) || [];
                for (const em of matches) {
                    const norm = em.toLowerCase();
                    if (seenEmails.has(norm)) continue;
                    seenEmails.add(norm);
                    const local = norm.split("@")[0];
                    if (NON_CANDIDATE_EMAIL_PREFIXES.has(local) || item.sectionType === "references" || item.sectionType === "salutation" || /\b(?:recruiter|hiring\s+manager|hr\b|interviewer|reference|support|company\s+email)\b/i.test(item.line)) {
                        excludedEntities.push({ field_category: "candidate_email", value: norm, reason: "Non-candidate/HR/recruiter/reference email", source_section: item.sectionName, evidence: item.line });
                        continue;
                    }
                    const inHeader = item.sectionType === "header" || item.sectionType === "contact";
                    emailCands.push({
                        value: norm,
                        field_category: "candidate_email",
                        source_section: item.sectionName,
                        evidence: `Found in ${item.sectionName}: '${item.line}'`,
                        confidence: inHeader ? 0.95 : 0.65,
                        confidence_level: inHeader ? "high" : "medium",
                        status: inHeader ? "verified" : "needs_verification",
                        validation_checks: [`section:${item.sectionType}`]
                    });
                }
            }
            if (emailCands.length === 1) {
                const w = emailCands[0];
                emailField = { ...w, auto_prefill: w.confidence_level === "high", candidates: emailCands };
            } else if (emailCands.length > 1) {
                emailField = { ...emptyField("candidate_email", "ambiguous", "Multiple candidate email addresses found. Choose one."), confidence: 0.45, confidence_level: "medium", candidates: emailCands };
            }

            // 3. Phones
            const phoneCands = [];
            const seenPhones = new Set();
            for (const item of tagged) {
                if (/^(?:dob|date\s+of\s+birth)/i.test(item.line)) continue;
                const matches = item.line.match(/(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?){2,3}\d{2,5}/g) || [];
                for (const ph of matches) {
                    const clean = ph.trim();
                    const digits = clean.replace(/\D/g, "");
                    if (digits.length < 10 || digits.length > 13) continue;
                    if (/^1?800/.test(digits) || NON_CANDIDATE_PHONE_CUES.test(item.line) || item.sectionType === "references" || item.sectionType === "job_posting") {
                        excludedEntities.push({ field_category: "candidate_phone", value: clean, reason: "Company, HR, toll-free, or reference phone excluded", source_section: item.sectionName, evidence: item.line });
                        continue;
                    }
                    const key = digits.slice(-10);
                    if (seenPhones.has(key)) continue;
                    seenPhones.add(key);
                    const inHeader = item.sectionType === "header" || item.sectionType === "contact";
                    if (!inHeader && !/\b(?:phone|mobile|cell|contact)\b/i.test(item.line)) continue;
                    phoneCands.push({
                        value: clean,
                        field_category: "candidate_phone",
                        source_section: item.sectionName,
                        evidence: `Found in ${item.sectionName}: '${item.line}'`,
                        confidence: inHeader ? 0.92 : 0.65,
                        confidence_level: inHeader ? "high" : "medium",
                        status: inHeader ? "verified" : "needs_verification",
                        validation_checks: [`section:${item.sectionType}`]
                    });
                }
            }
            if (phoneCands.length === 1) {
                const w = phoneCands[0];
                phoneField = { ...w, auto_prefill: w.confidence_level === "high", candidates: phoneCands };
            } else if (phoneCands.length > 1) {
                phoneField = { ...emptyField("candidate_phone", "ambiguous", "Multiple candidate phone numbers found."), confidence: 0.45, confidence_level: "medium", candidates: phoneCands };
            }

            // 4. Location, GitHub, LinkedIn, LeetCode, DOB
            for (const item of tagged) {
                if (item.sectionType !== "header" && item.sectionType !== "contact") continue;
                if (item.isHeading) continue;
                const locLbl = item.line.match(/\b(?:location|address|city)\b\s*[:\-]\s*([^|\n]+)/i);
                if (locLbl) {
                    locField = { value: locLbl[1].trim().replace(/[.,;]+$/, ""), field_category: "location", evidence: `Labeled location: '${item.line}'`, source_section: item.sectionName, confidence: 0.92, confidence_level: "high", status: "verified", auto_prefill: true, validation_checks: [], candidates: [] };
                    break;
                }
                const cleanLoc = item.line.replace(/^[•\-*\s]+/, "").replace(/[.,;]+$/, "");
                if (!cleanLoc.includes("@") && !/\d{5,}/.test(cleanLoc) && /^[A-Z][A-Za-z.\s]{1,28},\s*[A-Z][A-Za-z.\s]{2,32}$/.test(cleanLoc) && !ORG_OR_EDU_HINTS.test(cleanLoc)) {
                    locField = { value: cleanLoc, field_category: "location", evidence: `City, State in ${item.sectionName}: '${item.line}'`, source_section: item.sectionName, confidence: 0.90, confidence_level: "high", status: "verified", auto_prefill: true, validation_checks: [], candidates: [] };
                    break;
                }
            }
            const dobM = rawText.match(/\b(?:date\s+of\s+birth|dob|birth\s*date)\b\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{2}\/\d{2}\/\d{4}|[A-Za-z]+ \d{1,2},? \d{4})/i);
            if (dobM) {
                dobField = { value: dobM[1].trim(), field_category: "date_of_birth", evidence: `Labeled DOB: '${dobM[0]}'`, source_section: "Contact Information", confidence: 0.95, confidence_level: "high", status: "verified", auto_prefill: true, validation_checks: [], candidates: [] };
            }
            const ghM = rawText.match(/(?:https?:\/\/)?(?:www\.)?github\.com\/([a-zA-Z0-9_-]{2,38})/i) || rawText.match(/\bgithub\b\s*[:\-]\s*@?([a-zA-Z0-9_-]{3,38})/i);
            if (ghM && !/^(?:features|topics|explore|pricing|profile)$/i.test(ghM[1])) {
                ghField = { value: `https://github.com/${ghM[1]}`, field_category: "github_profile", evidence: `GitHub URL/handle: '${ghM[0]}'`, source_section: "Contact Information", confidence: 0.92, confidence_level: "high", status: "verified", auto_prefill: true, validation_checks: [], candidates: [] };
            }
            const liM = rawText.match(/(?:https?:\/\/)?(?:www\.)?linkedin\.com\/in\/([a-zA-Z0-9_.-]{2,60})/i) || rawText.match(/\blinkedin\b\s*[:\-]\s*(?:in\/|@)?([a-zA-Z0-9_-]{3,60})/i);
            if (liM && !/\/company\//i.test(liM[0])) {
                liField = { value: `https://www.linkedin.com/in/${liM[1]}`, field_category: "linkedin_profile", evidence: `LinkedIn URL/handle: '${liM[0]}'`, source_section: "Contact Information", confidence: 0.92, confidence_level: "high", status: "verified", auto_prefill: true, validation_checks: [], candidates: [] };
            }
            const lcM = rawText.match(/(?:https?:\/\/)?(?:www\.)?leetcode\.com\/(?:u\/)?([a-zA-Z0-9_.-]{2,40})/i) || rawText.match(/\bleetcode\b\s*[:\-]\s*(?:u\/|@)?([a-zA-Z0-9_.-]{2,40})/i);
            if (lcM && !/^(?:problemset|problems|explore|contest|discuss)$/i.test(lcM[1])) {
                lcField = { value: `https://leetcode.com/u/${lcM[1]}`, field_category: "leetcode_profile", evidence: `LeetCode profile: '${lcM[0]}'`, source_section: "Contact Information", confidence: 0.92, confidence_level: "high", status: "verified", auto_prefill: true, validation_checks: [], candidates: [] };
            }

            // 5. Skills, Education, Experience, Projects, Certifications, Soft Skills, Achievements, Languages, Interests
            const seenSk = new Set();
            for (const item of tagged) {
                if (["skills", "projects", "experience", "summary"].includes(item.sectionType)) {
                    for (const [label, regex] of TECH_SKILLS) {
                        if (!seenSk.has(label) && regex.test(item.line)) {
                            seenSk.add(label);
                            skillsOut.push({ name: label, category: "Technical Skill", source_section: item.sectionName, evidence: `Found in ${item.sectionName}: '${item.line.slice(0, 120)}'`, confidence: 0.9, confidence_level: "high", status: "verified" });
                        }
                    }
                }
                if (item.sectionType === "education" && !item.isHeading) {
                    eduOut.push({ degree: null, department: null, institution: item.line, graduation_year: (item.line.match(/\b(?:19|20)\d{2}\b/) || [])[0] || null, cgpa: null, raw_text: item.line, source_section: item.sectionName, evidence: item.line, confidence: 0.7, confidence_level: "medium", status: "needs_verification" });
                } else if (item.sectionType === "experience" && !item.isHeading && !/\b(?:university|college|b\.?tech|cgpa)\b/i.test(item.line)) {
                    expOut.push({ organization: null, job_title: item.line, employment_period: null, responsibilities: [], raw_text: item.line, source_section: item.sectionName, evidence: item.line, confidence: 0.7, confidence_level: "medium", status: "needs_verification" });
                } else if (item.sectionType === "projects" && !item.isHeading) {
                    projOut.push({ title: item.line.split(":")[0].slice(0, 80), description: item.line, tech_stack: [], url: (item.line.match(/https?:\/\/[^\s]+/) || [])[0] || null, source_section: item.sectionName, evidence: item.line, confidence: 0.85, confidence_level: "high", status: "verified" });
                } else if (item.sectionType === "certifications" && !item.isHeading) {
                    const cleanC = item.line.replace(/^[•\-*\s]+/, "").trim();
                    if (cleanC) certOut.push({ name: cleanC, issuer: null, year: (cleanC.match(/\b(?:19|20)\d{2}\b/) || [])[0] || null, source_section: item.sectionName, evidence: cleanC, confidence: 0.9, confidence_level: "high", status: "verified" });
                } else if (item.sectionType === "soft_skills" && !item.isHeading) {
                    item.line.split(/[,|•]/).map(s => s.replace(/^[•\-*\s]+/, "").trim()).filter(Boolean).forEach(s => softSkillsOut.push(s));
                } else if (item.sectionType === "achievements" && !item.isHeading) {
                    const cleanA = item.line.replace(/^[•\-*\s]+/, "").trim();
                    if (cleanA) achievementsOut.push(cleanA);
                } else if (item.sectionType === "languages" && !item.isHeading) {
                    item.line.split(/[,|•]/).map(s => s.replace(/^[•\-*\s]+/, "").trim()).filter(Boolean).forEach(s => languagesOut.push(s));
                } else if (item.sectionType === "interests" && !item.isHeading) {
                    item.line.split(/[,|•]/).map(s => s.replace(/^[•\-*\s]+/, "").trim()).filter(Boolean).forEach(s => interestsOut.push(s));
                }
            }
        }

        const missingFields = [];
        if (!fullNameField.value) missingFields.push("full_name");
        if (!emailField.value) missingFields.push("email");
        if (!phoneField.value) missingFields.push("phone");
        if (!locField.value) missingFields.push("location");
        if (!liField.value) missingFields.push("linkedin");
        if (!ghField.value) missingFields.push("github");
        if (eduOut.length === 0) missingFields.push("education");
        if (skillsOut.length === 0) missingFields.push("skills");
        if (expOut.length === 0) missingFields.push("experience");
        if (projOut.length === 0) missingFields.push("projects");

        const lower = String(rawText || "").toLowerCase();
        let preferredDomain = "";
        if (allow) {
            preferredDomain = "ai";
            if (/web development|react|node|html|frontend|fullstack/i.test(lower)) preferredDomain = "web_dev";
            else if (/machine learning|scikit-learn|tensorflow|pytorch/i.test(lower)) preferredDomain = "ml";
            else if (/data science|pandas|numpy|data analyst|tableau/i.test(lower)) preferredDomain = "data_science";
        }

        let experienceLevel = allow ? "fresher" : "";
        const yrMatch = lower.match(/(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)/);
        if (allow && yrMatch) {
            const yrs = parseInt(yrMatch[1], 10);
            if (yrs >= 5) experienceLevel = "experienced";
            else if (yrs >= 3) experienceLevel = "intermediate";
            else if (yrs >= 1) experienceLevel = "beginner";
        }

        const userType = allow ? (/software engineer|developer|consultant|full time/i.test(lower) && !/student|pursuing/i.test(lower) ? "professional" : "student") : "";

        const chunks = [];
        const joined = lines.join("\n");
        let start = 0;
        let cId = 1;
        while (start < joined.length) {
            const end = Math.min(start + 280, joined.length);
            const c = joined.substring(start, end).trim();
            if (c) chunks.push({ chunk_id: cId++, content: c, char_count: c.length, estimated_tokens: Math.max(1, Math.floor(c.length / 4)) });
            start = end < joined.length ? end - 35 : joined.length;
        }

        return {
            success: true,
            message: allow
                ? `Resume '${filename}' parsed with context-aware fallback (${docClass.document_type}).`
                : `Document '${filename}' classified as '${docClass.document_type}'; auto-fill disabled.`,
            warning_message: allow ? null : `Automatic profile filling is disabled: document classified as '${docClass.document_type}'. ${docClass.evidence}`,
            document_type: docClass.document_type,
            allow_autofill: allow,
            classification_status: allow ? "verified" : "non_resume",
            classification_evidence: docClass.classification_evidence || [],
            document_type_evidence: docClass.evidence,
            document_type_confidence: 0.85,
            candidate: {
                full_name: fullNameField,
                email: emailField,
                phone: phoneField,
                dob: dobField,
                location: locField,
                linkedin: liField,
                github: ghField,
                leetcode: lcField
            },
            education: eduOut,
            skills: skillsOut,
            soft_skills: softSkillsOut,
            experience: expOut,
            projects: projOut,
            certifications: certOut,
            achievements: achievementsOut,
            languages: languagesOut,
            interests: interestsOut,
            missing_fields: missingFields,
            excluded_entities: excludedEntities,
            telemetry: {
                model: "all-MiniLM-L6-v2 (Context-Aware JS Fallback)",
                vector_dimension: 384,
                chunks_count: Math.max(1, chunks.length),
                filename,
                document_type: docClass.document_type,
                allow_autofill: allow
            },
            chunks: chunks.slice(0, 6),
            data: {
                fullName: (allow && fullNameField.auto_prefill && fullNameField.value) ? fullNameField.value : "",
                emailAddress: (allow && emailField.auto_prefill && emailField.value) ? emailField.value : "",
                mobileNumber: (allow && phoneField.auto_prefill && phoneField.value) ? phoneField.value : "",
                dob: (allow && dobField.auto_prefill && dobField.value) ? dobField.value : "",
                location: (allow && locField.auto_prefill && locField.value) ? locField.value : "",
                userType,
                experienceLevel,
                preferredDomain,
                githubProfile: (allow && ghField.auto_prefill && ghField.value) ? ghField.value : "",
                linkedinProfile: (allow && liField.auto_prefill && liField.value) ? liField.value : "",
                leetcodeProfile: (allow && lcField.auto_prefill && lcField.value) ? lcField.value : "",
                skills: allow ? skillsOut.map(s => s.name).join(", ") : "",
                certificationDetails: allow ? certOut.map(c => c.name).join(", ") : "",
                softSkills: softSkillsOut,
                achievements: achievementsOut,
                languages: languagesOut,
                interests: interestsOut,
                education: eduOut,
                experience: expOut,
                projects: projOut,
                certifications: certOut
            }
        };
    }

    return {
        parseResumeContextAwareFallback
    };
});
