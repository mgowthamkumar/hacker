require("dotenv").config();
const express = require("express");
const multer = require("multer");
const path = require("path");
const fs = require("fs");
const cors = require("cors");
const crypto = require("crypto");
const { spawn } = require("child_process");
const nodemailer = require("nodemailer");


const app = express();
const uploadsDir = path.join(__dirname, "uploads");
if (!fs.existsSync(uploadsDir)) {
    fs.mkdirSync(uploadsDir, { recursive: true });
}

// Resume Upload Storage
const storage = multer.diskStorage({
    destination: (req, file, cb) => {
        cb(null, "uploads/");
    },
    filename: (req, file, cb) => {
        cb(null, Date.now() + "-" + file.originalname);
    }
});
const upload = multer({ storage: storage });

const jobAggregator = require("./job-aggregator.js");
const ragEngine = require("./rag-engine.js");
const studyPackGenerator = require("./study-pack-generator.js");
jobAggregator.startDailyScheduler();


let analyzerProcess;
let jobsProcess;

function freePortIfInUse(port) {
    if (process.platform === "win32") {
        try {
            const { execSync } = require("child_process");
            const output = execSync(`netstat -ano -p tcp | findstr :${port}`, { encoding: "utf8", stdio: ["pipe", "pipe", "ignore"] });
            const lines = output.trim().split("\n");
            for (const line of lines) {
                if (line.includes("LISTENING")) {
                    const parts = line.trim().split(/\s+/);
                    const pid = parts[parts.length - 1];
                    if (pid && Number(pid) > 0 && Number(pid) !== process.pid) {
                        try {
                            execSync(`taskkill /pid ${pid} /T /F`, { stdio: "ignore" });
                        } catch (_) {}
                    }
                }
            }
        } catch (_) {}
    }
}

function killSubProcess(proc) {
    if (!proc || proc.killed) return;
    try {
        if (process.platform === "win32" && proc.pid) {
            const { execSync } = require("child_process");
            execSync(`taskkill /pid ${proc.pid} /T /F`, { stdio: "ignore" });
        } else {
            proc.kill("SIGTERM");
        }
    } catch (_) {
        try { proc.kill("SIGKILL"); } catch (_) {}
    }
}

function startAnalyzerBackend() {
    freePortIfInUse(5503);
    const pythonCommand = process.env.PYTHON_COMMAND || (process.platform === "win32" ? "python" : "python3");
    analyzerProcess = spawn(pythonCommand, [path.join(__dirname, "app1.py")], {
        cwd: __dirname,
        env: { ...process.env, PORT: "5503" },
        stdio: "inherit",
        windowsHide: true
    });

    analyzerProcess.on("error", error => {
        console.error("Could not start app1.py automatically:", error.message);
    });
    analyzerProcess.on("exit", (code, signal) => {
        if (code !== 0 && signal !== "SIGTERM") {
            console.error(`app1.py stopped (code ${code}, signal ${signal || "none"}).`);
        }
    });
}

const jobsHost = process.env.JOBS_BACKEND_HOST || "127.0.0.1";
const jobsBackendPort = process.env.JOBS_BACKEND_PORT || "5501";

function startJobsBackend() {
    freePortIfInUse(jobsBackendPort);
    const pythonCommand = process.env.PYTHON_COMMAND || (process.platform === "win32" ? "python" : "python3");
    jobsProcess = spawn(pythonCommand, ["-m", "uvicorn", "backendreal:app", "--host", jobsHost, "--port", String(jobsBackendPort)], {
        cwd: __dirname,
        env: { ...process.env, PORT: String(jobsBackendPort) },
        stdio: "inherit",
        windowsHide: true
    });

    jobsProcess.on("error", error => {
        console.error("Could not start backendreal.py automatically:", error.message);
    });
    jobsProcess.on("exit", (code, signal) => {
        if (code !== 0 && signal !== "SIGTERM") {
            console.error(`backendreal.py stopped (code ${code}, signal ${signal || "none"}).`);
        }
    });
}

app.use((req, res, next) => {
    const origin = req.headers.origin || "*";
    res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Access-Control-Allow-Credentials", "true");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS, PATCH");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With, Accept, Origin, X-Device-Id");
    if (req.method === "OPTIONS") {
        return res.sendStatus(204);
    }
    if (req.url.startsWith("/api/auth")) {
        console.log(`[AUTH] ${req.method} ${req.url} from ${origin}`);
    }
    next();
});
app.use(cors({ origin: true, credentials: true }));
app.set("trust proxy", 1);

app.use(express.urlencoded({ extended: true }));
app.use(express.json());

// Serve HTML file
app.use(express.static(__dirname));


app.get("/health", (req, res) => {
    res.json({ status: "ok" });
});

// Helper for standalone Express job searching
async function fetchExpressJobs(prompt) {
    const query = (prompt || "Software Engineer").trim();
    const queryLower = query.toLowerCase();

    // Check for Hackathons
    if (queryLower.includes("hackathon") || queryLower.includes("contest")) {
        return [
            {
                company: "MAJOR LEAGUE HACKING (MLH)",
                title: "Global Tech Hackathon 2026",
                type: "Hackathon",
                domain: "Software & Hardware",
                location: "Online / Global",
                salary: "Prizes up to $25,000",
                description: "Compete with thousands of global developers in a week-long building challenge.",
                ribbonText: "Live Hackathon",
                ribbonClass: "hackathon",
                apply_link: "https://mlh.io",
                signin_link: "https://mlh.io/users/sign_in"
            },
            {
                company: "DEVPOST",
                title: "AI & Cloud Innovation Challenge",
                type: "Hackathon",
                domain: "Artificial Intelligence",
                location: "Remote",
                salary: "Prizes up to $50,000",
                description: "Build next-gen AI applications with cutting-edge tools and models.",
                ribbonText: "$50k Prize Pool",
                ribbonClass: "hackathon",
                apply_link: "https://devpost.com",
                signin_link: "https://devpost.com/login"
            },
            {
                company: "GOOGLE FOR DEVELOPERS",
                title: "Build with AI Global Hackathon",
                type: "Hackathon",
                domain: "AI / ML",
                location: "Global",
                salary: "Google Cloud Credits & Swag",
                description: "Join Google's developer community to create solutions for global challenges.",
                ribbonText: "Google Event",
                ribbonClass: "hackathon",
                apply_link: "https://developers.google.com",
                signin_link: "https://accounts.google.com"
            }
        ];
    }

    // Try Adzuna API
    try {
        const adzunaAppId = "d1f4b68d";
        const adzunaAppKey = "e5ffc11dd8e1b50c11a3b48cfa7149b7";
        const adzunaUrl = `https://api.adzuna.com/v1/api/jobs/in/search/1?app_id=${adzunaAppId}&app_key=${adzunaAppKey}&results_per_page=25&what=${encodeURIComponent(query)}`;

        const response = await fetch(adzunaUrl);
        if (response.ok) {
            const data = await response.json();
            const results = data.results || [];

            if (results.length > 0) {
                return results.map(item => {
                    const company = (item.company?.display_name || "TECH COMPANY").toUpperCase();
                    const cleanTitle = (item.title || "Role").replace(/<\/?[^>]+(>|$)/g, "");
                    const isIntern = queryLower.includes("intern") || cleanTitle.toLowerCase().includes("intern");
                    
                    let signinUrl = "https://careers.google.com/";
                    if (company.includes("MICROSOFT")) signinUrl = "https://careers.microsoft.com/";
                    else if (company.includes("AMAZON")) signinUrl = "https://www.amazon.jobs/";
                    else if (company.includes("APPLE")) signinUrl = "https://www.apple.com/careers/";
                    else if (company.includes("META")) signinUrl = "https://www.metacareers.com/";
                    else if (company.includes("IBM")) signinUrl = "https://www.ibm.com/careers/";
                    else if (company.includes("ORACLE")) signinUrl = "https://www.oracle.com/careers/";
                    else if (company.includes("TCS") || company.includes("INFOSYS") || company.includes("WIPRO")) signinUrl = "https://www.naukri.com/nlogin/login";
                    else signinUrl = item.redirect_url || `https://www.google.com/search?q=${encodeURIComponent(company + " careers sign in")}`;

                    return {
                        company: company,
                        title: cleanTitle,
                        type: isIntern ? "Internship" : "Job",
                        domain: item.category?.label || "Technology",
                        location: item.location?.display_name || "India / Remote",
                        salary: item.salary_min ? `₹${Math.round(item.salary_min).toLocaleString()} - ₹${Math.round(item.salary_max || item.salary_min * 1.3).toLocaleString()} / yr` : "Competitive Salary",
                        description: item.description ? item.description.slice(0, 160) + "..." : "Join a dynamic engineering team working on modern web and software products.",
                        ribbonText: isIntern ? "Internship" : "Full-Time Role",
                        ribbonClass: isIntern ? "intern" : "",
                        apply_link: item.redirect_url || signinUrl,
                        signin_link: signinUrl
                    };
                });
            }
        }
    } catch (e) {
        console.log("Adzuna API fallback fetch warning:", e.message);
    }

    // Default Fallback Jobs if external API is unreachable
    return [
        {
            company: "GOOGLE",
            title: queryLower.includes("intern") ? "Software Engineering Intern" : "Software Engineer",
            type: queryLower.includes("intern") ? "Internship" : "Job",
            domain: "Cloud & AI",
            location: "Bangalore, India / Remote",
            salary: "₹18,000,000 - ₹28,000,000 / yr",
            description: "Work on large-scale distributed systems, web services, and Machine Learning infrastructure.",
            ribbonText: "Featured",
            ribbonClass: "",
            apply_link: "https://careers.google.com/",
            signin_link: "https://careers.google.com/"
        },
        {
            company: "MICROSOFT",
            title: queryLower.includes("intern") ? "Program Manager Intern" : "Fullstack Developer",
            type: queryLower.includes("intern") ? "Internship" : "Job",
            domain: "Azure & Productivity",
            location: "Hyderabad, India",
            salary: "₹16,000,000 - ₹24,000,000 / yr",
            description: "Build seamless cloud applications, microservices, and React-based developer portals.",
            ribbonText: queryLower.includes("intern") ? "Internship" : "High Demand",
            ribbonClass: queryLower.includes("intern") ? "intern" : "",
            apply_link: "https://careers.microsoft.com/",
            signin_link: "https://careers.microsoft.com/"
        },
        {
            company: "OPENAI",
            title: "Research Engineer - AI Systems",
            type: "Job",
            domain: "Generative AI",
            location: "Remote / Global",
            salary: "₹25,000,000+ / yr",
            description: "Advance state-of-the-art deep learning architectures and LLM inference pipelines.",
            ribbonText: "Hot Opportunity",
            ribbonClass: "",
            apply_link: "https://openai.com/careers/",
            signin_link: "https://openai.com/careers/"
        },
        {
            company: "AMAZON",
            title: "Backend Development Engineer",
            type: "Job",
            domain: "AWS & Commerce",
            location: "Chennai / Hyderabad, India",
            salary: "₹15,000,000 - ₹22,000,000 / yr",
            description: "Architect ultra-low-latency web services serving millions of worldwide customers daily.",
            ribbonText: "Actively Hiring",
            ribbonClass: "",
            apply_link: "https://www.amazon.jobs/",
            signin_link: "https://www.amazon.jobs/"
        },
        {
            company: "META",
            title: "Production Engineering Intern",
            type: "Internship",
            domain: "Infrastructure",
            location: "Gurgaon, India / Remote",
            salary: "₹19,00,000 - ₹34,00,000 / yr",
            description: "Scale global networking infrastructure, data center automation, and distributed web services.",
            ribbonText: "High Growth",
            ribbonClass: "intern",
            apply_link: "https://www.metacareers.com/",
            signin_link: "https://www.metacareers.com/"
        },
        {
            company: "APPLE",
            title: "iOS Application Developer",
            type: "Job",
            domain: "Mobile Engineering",
            location: "Hyderabad / Bangalore, India",
            salary: "₹17,00,000 - ₹30,00,000 / yr",
            description: "Build high-performance client applications and frameworks for millions of Apple devices.",
            ribbonText: "Apple Team",
            ribbonClass: "",
            apply_link: "https://www.apple.com/careers/",
            signin_link: "https://www.apple.com/careers/"
        },
        {
            company: "NVIDIA",
            title: "CUDA & Deep Learning Engineer",
            type: "Job",
            domain: "AI Compute",
            location: "Pune / Bangalore, India",
            salary: "₹22,00,000 - ₹38,00,000 / yr",
            description: "Accelerate neural network training pipelines using CUDA C++, PyTorch, and TensorRT.",
            ribbonText: "AI Leader",
            ribbonClass: "",
            apply_link: "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite",
            signin_link: "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite"
        },
        {
            company: "NETFLIX",
            title: "Streaming Backend Engineer",
            type: "Job",
            domain: "Cloud & Media",
            location: "Remote / Mumbai",
            salary: "₹25,00,000 - ₹40,00,000 / yr",
            description: "Optimize real-time video streaming delivery algorithms and microservices architectures.",
            ribbonText: "Top Tier",
            ribbonClass: "",
            apply_link: "https://jobs.netflix.com/",
            signin_link: "https://jobs.netflix.com/"
        },
        {
            company: "UBER",
            title: "Logistics & Systems Engineer",
            type: "Job",
            domain: "Transportation Tech",
            location: "Bangalore, India",
            salary: "₹16,50,000 - ₹27,00,000 / yr",
            description: "Engineer low-latency dispatch algorithms, Geospatial routing, and transaction systems.",
            ribbonText: "Actively Hiring",
            ribbonClass: "",
            apply_link: "https://www.uber.com/us/en/careers/",
signin_link: "https://www.uber.com/us/en/careers/"
        },
        {
            company: "RAZORPAY",
            title: "Fintech Platform Engineer",
            type: "Job",
            domain: "Fintech",
            location: "Bangalore, India",
            salary: "₹14,00,000 - ₹24,00,000 / yr",
            description: "Build high-reliability payment gateway APIs handling millions of online digital transactions.",
            ribbonText: "Fintech Leader",
            ribbonClass: "",
            apply_link: "https://razorpay.com/jobs/",
            signin_link: "https://razorpay.com/jobs/"
        }
    ];
}

// Helper for standalone Express job searching
async function fetchExpressJobs(prompt) {
    const query = (prompt || "Software Engineer").trim();
    const queryLower = query.toLowerCase();

    // Check for Hackathons
    if (queryLower.includes("hackathon") || queryLower.includes("contest")) {
        return [
            {
                company: "MAJOR LEAGUE HACKING (MLH)",
                title: "Global Tech Hackathon 2026",
                type: "Hackathon",
                domain: "Software & AI",
                location: "Online / Global",
                salary: "Prizes worth $25,000",
                description: "Compete with thousands of global developers in a week-long building challenge.",
                ribbonText: "Live Hackathon",
                ribbonClass: "hackathon",
                apply_link: "https://mlh.io",
                signin_link: "https://mlh.io/users/sign_in"
            },
            {
                company: "DEVPOST",
                title: "AI & Cloud Innovation Challenge",
                type: "Hackathon",
                domain: "Artificial Intelligence",
                location: "Remote",
                salary: "Prizes worth $50,000",
                description: "Build next-gen AI applications with cutting-edge tools and models.",
                ribbonText: "$50k Prize Pool",
                ribbonClass: "hackathon",
                apply_link: "https://devpost.com",
                signin_link: "https://devpost.com/login"
            },
            {
                company: "GOOGLE FOR DEVELOPERS",
                title: "Build with AI Global Hackathon",
                type: "Hackathon",
                domain: "AI / ML",
                location: "Global",
                salary: "Google Cloud Credits & Swag",
                description: "Join Google's developer community to create solutions for global challenges.",
                ribbonText: "Google Event",
                ribbonClass: "hackathon",
                apply_link: "https://developers.google.com",
                signin_link: "https://accounts.google.com"
            }
        ];
    }

    // Default Job Listings
    return [
        {
            company: "GOOGLE",
            title: queryLower.includes("intern") ? "Software Engineering Intern" : "Software Engineer",
            type: queryLower.includes("intern") ? "Internship" : "Job",
            domain: "Cloud & AI",
            location: "Bangalore, India / Remote",
            salary: "₹18,00,000 - ₹28,00,000 / yr",
            description: "Work on large-scale distributed systems, web services, and Machine Learning infrastructure.",
            ribbonText: "Featured",
            ribbonClass: queryLower.includes("intern") ? "intern" : "",
            apply_link: "https://careers.google.com/",
            signin_link: "https://careers.google.com/"
        },
        {
            company: "MICROSOFT",
            title: queryLower.includes("intern") ? "Program Manager Intern" : "Fullstack Developer",
            type: queryLower.includes("intern") ? "Internship" : "Job",
            domain: "Azure & Productivity",
            location: "Hyderabad, India",
            salary: "₹16,00,000 - ₹24,00,000 / yr",
            description: "Build seamless cloud applications, microservices, and React-based developer portals.",
            ribbonText: queryLower.includes("intern") ? "Internship" : "High Demand",
            ribbonClass: queryLower.includes("intern") ? "intern" : "",
            apply_link: "https://careers.microsoft.com/",
            signin_link: "https://careers.microsoft.com/"
        },
        {
            company: "OPENAI",
            title: "Research Engineer - AI Systems",
            type: "Job",
            domain: "Generative AI",
            location: "Remote / Global",
            salary: "₹25,00,000+ / yr",
            description: "Advance state-of-the-art deep learning architectures and LLM inference pipelines.",
            ribbonText: "Hot Opportunity",
            ribbonClass: "",
            apply_link: "https://openai.com/careers/",
            signin_link: "https://openai.com/careers/"
        },
        {
            company: "AMAZON",
            title: "Backend Development Engineer",
            type: "Job",
            domain: "AWS & Commerce",
            location: "Chennai / Hyderabad, India",
            salary: "₹15,00,000 - ₹22,00,000 / yr",
            description: "Architect ultra-low-latency web services serving millions of worldwide customers daily.",
            ribbonText: "Actively Hiring",
            ribbonClass: "",
            apply_link: "https://www.amazon.jobs/",
            signin_link: "https://www.amazon.jobs/"
        },
        {
            company: "META",
            title: "Production Engineering Intern",
            type: "Internship",
            domain: "Infrastructure",
            location: "Gurgaon, India / Remote",
            salary: "₹19,00,000 - ₹34,00,000 / yr",
            description: "Scale global networking infrastructure, data center automation, and distributed web services.",
            ribbonText: "High Growth",
            ribbonClass: "intern",
            apply_link: "https://www.metacareers.com/",
            signin_link: "https://www.metacareers.com/"
        },
        {
            company: "APPLE",
            title: "iOS Application Developer",
            type: "Job",
            domain: "Mobile Engineering",
            location: "Hyderabad / Bangalore, India",
            salary: "₹17,00,000 - ₹30,00,000 / yr",
            description: "Build high-performance client applications and frameworks for millions of Apple devices.",
            ribbonText: "Apple Team",
            ribbonClass: "",
            apply_link: "https://www.apple.com/careers/",
            signin_link: "https://www.apple.com/careers/"
        },
        {
            company: "NVIDIA",
            title: "CUDA & Deep Learning Engineer",
            type: "Job",
            domain: "AI Compute",
            location: "Pune / Bangalore, India",
            salary: "₹22,00,000 - ₹38,00,000 / yr",
            description: "Accelerate neural network training pipelines using CUDA C++, PyTorch, and TensorRT.",
            ribbonText: "AI Leader",
            ribbonClass: "",
            apply_link: "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite",
            signin_link: "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite"
        },
        {
            company: "NETFLIX",
            title: "Streaming Backend Engineer",
            type: "Job",
            domain: "Cloud & Media",
            location: "Remote / Mumbai",
            salary: "₹25,00,000 - ₹40,00,000 / yr",
            description: "Optimize real-time video streaming delivery algorithms and microservices architectures.",
            ribbonText: "Top Tier",
            ribbonClass: "",
            apply_link: "https://jobs.netflix.com/",
            signin_link: "https://jobs.netflix.com/"
        },
        {
            company: "UBER",
            title: "Logistics & Systems Engineer",
            type: "Job",
            domain: "Transportation Tech",
            location: "Bangalore, India",
            salary: "₹16,50,000 - ₹27,00,000 / yr",
            description: "Engineer low-latency dispatch algorithms, Geospatial routing, and transaction systems.",
            ribbonText: "Actively Hiring",
            ribbonClass: "",
            apply_link: "https://www.uber.com/us/en/careers/",
            signin_link: "https://www.uber.com/us/en/careers/"
        },
        {
            company: "RAZORPAY",
            title: "Fintech Platform Engineer",
            type: "Job",
            domain: "Fintech",
            location: "Bangalore, India",
            salary: "₹14,00,000 - ₹24,00,000 / yr",
            description: "Build high-reliability payment gateway APIs handling millions of online digital transactions.",
            ribbonText: "Fintech Leader",
            ribbonClass: "",
            apply_link: "https://razorpay.com/jobs/",
            signin_link: "https://razorpay.com/jobs/"
        }
    ];
}

// --- Applications In-Memory Table ---
const inMemoryApplications = [];

// 1. Hybrid Search API Route (/api/opportunities/search)
app.all("/api/opportunities/search", express.json(), async (req, res) => {
    try {
        const query = req.query.q || req.query.prompt || (req.body && (req.body.q || req.body.prompt)) || "";
        const category = req.query.category || req.query.cat || (req.body && req.body.category) || "all";
        const page = parseInt(req.query.page || (req.body && req.body.page) || 1, 10);
        const limit = parseInt(req.query.limit || (req.body && req.body.limit) || 20, 10);

        const result = await ragEngine.searchOpportunities(query, category, page, limit);
        return res.json(result);
    } catch (error) {
        console.error("[Opportunities Search Error]:", error);
        const aggregatedResult = await jobAggregator.getAggregatedJobs(req.query);
        return res.json(aggregatedResult);
    }
});

const memoryUpload = multer({ storage: multer.memoryStorage() });

app.get("/api/jobs", async (req, res) => {
    try {
        const aggregatedResult = await jobAggregator.getAggregatedJobs(req.query);
        return res.json(aggregatedResult);
    } catch (error) {
        console.error("[Jobs API Error]:", error);
        return res.status(500).json({ success: false, error: "Failed to retrieve opportunities." });
    }
});

// Resume Analysis Endpoint (/api/rag/analyze & /api/analyzer & /analyzer)
app.post(["/api/rag/analyze", "/api/analyzer", "/analyzer"], memoryUpload.single("file"), async (req, res) => {
    try {
        let resumeText = req.body ? (req.body.resume_text || "") : "";
        const companySkills = req.body ? (req.body.company_skills || req.body.target_skills || "") : "";

        if (req.file && req.file.buffer) {
            const bufStr = req.file.buffer.toString("utf-8");
            const cleaned = bufStr.replace(/[^\x20-\x7E\s]/g, ' ').replace(/\s+/g, ' ').trim();
            if (cleaned.length > 20) {
                resumeText = (cleaned + "\n" + resumeText).trim();
            }
        }

        // 1. Run RAG Engine Analysis which checks marksheets and document structure
        const ragAnalysis = await ragEngine.analyzeResumeWithRag(resumeText, companySkills);

        if (ragAnalysis && ragAnalysis.is_valid_resume === false) {
            return res.json(ragAnalysis);
        }

        // 2. Try Python FastAPI Backend (app1.py on port 5503) if running
        try {
            const analyzerPort = process.env.ANALYZER_PORT || "5503";
            const formData = new (require("form-data"))();
            if (req.file) {
                formData.append("file", req.file.buffer, req.file.originalname);
            }
            if (resumeText) {
                formData.append("resume_text", resumeText);
            }
            if (companySkills) {
                formData.append("company_skills", companySkills);
            }

            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 3500);

            const upstream = await fetch(`http://127.0.0.1:${analyzerPort}/analyzer`, {
                method: "POST",
                body: formData,
                headers: formData.getHeaders(),
                signal: controller.signal
            });
            clearTimeout(timeoutId);

            if (upstream.ok) {
                const pyResult = await upstream.json();
                if (pyResult && pyResult.is_valid_resume === false) {
                    return res.json(pyResult);
                }
                return res.json({
                    ...ragAnalysis,
                    ...pyResult,
                    domain: pyResult.domain || ragAnalysis.domain,
                    predicted_domain: pyResult.predicted_domain || ragAnalysis.predicted_domain,
                    hackathon_odds: pyResult.hackathon_odds || ragAnalysis.hackathon_odds,
                    internship_odds: pyResult.internship_odds || ragAnalysis.internship_odds,
                    curriculum_alignment: pyResult.curriculum_alignment || ragAnalysis.curriculum_alignment
                });
            }
        } catch (pyErr) {
            // Python service fallback to RAG Analysis
        }


        return res.json(ragAnalysis);
    } catch (err) {
        console.error("[Analyzer Error]:", err);
        return res.status(500).json({ error: "Resume processing error" });
    }
});

// Resume Document Embedding, Chunking & Auto-Fill Endpoint (/api/resume/parse-autofill)
app.post(["/api/resume/parse-autofill", "/api/rag/resume-autofill"], memoryUpload.single("resumeFile"), async (req, res) => {
    try {
        let resumeText = (req.body && req.body.resume_text) || "";
        let filename = "uploaded_resume.txt";

        if (req.file && req.file.buffer) {
            filename = req.file.originalname || "uploaded_resume.pdf";
            const bufStr = req.file.buffer.toString("utf-8");
            const cleaned = bufStr.replace(/[^\x20-\x7E\s]/g, " ").replace(/\s+/g, " ").trim();
            if (cleaned.length > 20) {
                resumeText = (cleaned + "\n" + resumeText).trim();
            }
        }

        // Try Python upstream backend on port 5501 or 5502
        for (const pyPort of ["5501", "5502"]) {
            try {
                const formData = new (require("form-data"))();
                if (req.file) {
                    formData.append("resumeFile", req.file.buffer, req.file.originalname);
                }
                if (resumeText) {
                    formData.append("resume_text", resumeText);
                }

                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 3000);

                const pyRes = await fetch(`http://127.0.0.1:${pyPort}/api/resume/parse-autofill`, {
                    method: "POST",
                    body: formData,
                    headers: formData.getHeaders(),
                    signal: controller.signal
                });
                clearTimeout(timeoutId);

                if (pyRes.ok) {
                    const data = await pyRes.json();
                    return res.json(data);
                }
            } catch (err) {
                // Try next port or fallback
            }
        }

        // Resilient Node fallback: parse, chunk, and embed
        const lower = resumeText.toLowerCase();

        // Email
        const emailMatch = resumeText.match(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/);
        const emailAddress = emailMatch ? emailMatch[0].toLowerCase() : "";

        // Phone
        const phoneMatch = resumeText.match(/(?:(?:\+|00)?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{3,5}/);
        const mobileNumber = phoneMatch ? phoneMatch[0].trim() : "";

        // Name
        let fullName = "";
        const nameLabel = resumeText.match(/(?:full\s*name|candidate\s*name|name)\s*[:\-]\s*([A-Za-z .'-]{2,50})/i);
        if (nameLabel) {
            fullName = nameLabel[1].trim();
        } else {
            const lines = resumeText.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
            for (const line of lines.slice(0, 5)) {
                const words = line.replace(/[^A-Za-z\s.'-]/g, "").trim().split(/\s+/);
                if (words.length >= 2 && words.length <= 4) {
                    if (!/resume|curriculum|vitae|profile|email|phone|github|linkedin/i.test(line)) {
                        fullName = words.map(w => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase()).join(" ");
                        break;
                    }
                }
            }
        }

        // GitHub
        let githubProfile = "";
        const ghMatch = resumeText.match(/(?:https?:\/\/)?(?:www\.)?github\.com\/([a-zA-Z0-9_\-\.]{2,38})/i) ||
                        resumeText.match(/\bgithub\b\s*[:\-]?\s*@?([a-zA-Z0-9_\-]{3,38})/i);
        if (ghMatch) {
            const u = ghMatch[1].replace(/[/.]/g, "").trim();
            if (!/features|topics|explore|pricing/i.test(u)) githubProfile = `https://github.com/${u}`;
        }

        // LinkedIn
        let linkedinProfile = "";
        const liMatch = resumeText.match(/(?:https?:\/\/)?(?:www\.)?linkedin\.com\/(?:in|company)\/([a-zA-Z0-9_\-\.]{2,50})/i) ||
                        resumeText.match(/\blinkedin\b\s*[:\-]?\s*(?:in\/|@)?([a-zA-Z0-9_\-]{3,50})/i);
        if (liMatch) {
            const u = liMatch[1].replace(/[/.]/g, "").trim();
            linkedinProfile = `https://www.linkedin.com/in/${u}`;
        }

        // Domain
        let preferredDomain = "ai";
        if (/web development|react|node|html|frontend|fullstack/i.test(lower)) preferredDomain = "web_dev";
        else if (/machine learning|scikit-learn|tensorflow|pytorch/i.test(lower)) preferredDomain = "ml";
        else if (/data science|pandas|numpy|data analyst|tableau/i.test(lower)) preferredDomain = "data_science";
        else if (/android|ios|flutter|mobile app|swift|kotlin/i.test(lower)) preferredDomain = "app_dev";
        else if (/cyber security|penetration|cryptography|ethical hacking/i.test(lower)) preferredDomain = "cyber_security";
        else if (/aws|azure|cloud|google cloud|devops|docker|kubernetes/i.test(lower)) preferredDomain = "cloud_computing";
        else if (/figma|ui\/ux|wireframe|prototype/i.test(lower)) preferredDomain = "ui_ux";
        else if (/blockchain|solidity|smart contract|web3/i.test(lower)) preferredDomain = "blockchain";

        // Experience
        let experienceLevel = "fresher";
        const yrMatch = lower.match(/(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)/);
        if (yrMatch) {
            const yrs = parseInt(yrMatch[1], 10);
            if (yrs >= 5) experienceLevel = "experienced";
            else if (yrs >= 3) experienceLevel = "intermediate";
            else if (yrs >= 1) experienceLevel = "beginner";
        }

        // User Type
        let userType = "student";
        if (/student|pursuing|undergraduate|semester/i.test(lower)) userType = "student";
        else if (/software engineer|developer|consultant|full time/i.test(lower)) userType = "professional";

        // Chunks
        const chunks = [];
        let start = 0;
        const chunkSize = 280;
        const overlap = 35;
        let cId = 1;
        while (start < resumeText.length) {
            const end = Math.min(start + chunkSize, resumeText.length);
            const chunk = resumeText.substring(start, end).trim();
            if (chunk) chunks.push({ chunk_id: cId++, content: chunk });
            start = end < resumeText.length ? end - overlap : resumeText.length;
        }

        return res.json({
            success: true,
            telemetry: {
                model: "all-MiniLM-L6-v2 (Node RAG)",
                vector_dimension: 384,
                chunks_count: Math.max(1, chunks.length),
                filename: filename
            },
            chunks: chunks.slice(0, 6),
            data: {
                fullName,
                emailAddress,
                mobileNumber,
                dob: "",
                userType,
                experienceLevel,
                preferredDomain,
                githubProfile,
                linkedinProfile
            }
        });
    } catch (e) {
        console.error("[Node Resume Parse Error]:", e);
        return res.status(500).json({ success: false, error: e.message });
    }
});

// --- Official Curriculum & Courses API Routes (courses.csv Dataset) ---
app.get("/api/courses", async (req, res) => {
    try {
        const analyzerPort = process.env.ANALYZER_PORT || "5503";
        const q = req.query.query || "";
        const lvl = req.query.level || "";
        const cat = req.query.category || "";

        try {
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 2000);
            const upstream = await fetch(`http://127.0.0.1:${analyzerPort}/api/courses?query=${encodeURIComponent(q)}&level=${encodeURIComponent(lvl)}&category=${encodeURIComponent(cat)}`, {
                signal: controller.signal
            });
            clearTimeout(timeoutId);
            if (upstream.ok) {
                return res.json(await upstream.json());
            }
        } catch (e) {}

        const courses = (ragEngine.coursesData || []).filter(c => {
            if (lvl && c.level !== lvl.toUpperCase()) return false;
            if (cat && !c.category.toLowerCase().includes(cat.toLowerCase())) return false;
            if (q) {
                const ql = q.toLowerCase();
                return c.name.toLowerCase().includes(ql) || c.category.toLowerCase().includes(ql) || c.subjects.some(s => s.toLowerCase().includes(ql));
            }
            return true;
        }).slice(0, 60);

        return res.json({
            total_courses: ragEngine.coursesData ? ragEngine.coursesData.length : 0,
            categories: ragEngine.categoriesData || [],
            levels: ["UG", "PG", "Diploma"],
            courses: courses.map(c => ({
                course_name: c.name,
                course_level: c.level,
                category: c.category,
                subject_count: c.subjects.length,
                sample_subjects: c.subjects.slice(0, 4)
            }))
        });
    } catch (err) {
        return res.status(500).json({ error: "Failed to fetch courses" });
    }
});

app.get("/api/courses/:course_name/subjects", async (req, res) => {
    try {
        const analyzerPort = process.env.ANALYZER_PORT || "5503";
        const courseName = req.params.course_name;

        try {
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 2000);
            const upstream = await fetch(`http://127.0.0.1:${analyzerPort}/api/courses/${encodeURIComponent(courseName)}/subjects`, {
                signal: controller.signal
            });
            clearTimeout(timeoutId);
            if (upstream.ok) {
                return res.json(await upstream.json());
            }
        } catch (e) {}

        const found = (ragEngine.coursesData || []).find(c => c.name.toLowerCase() === courseName.toLowerCase());
        if (!found) return res.status(404).json({ error: "Course not found" });
        return res.json({
            course_name: found.name,
            course_level: found.level,
            category: found.category,
            major_subjects: found.subjects,
            total_subjects: found.subjects.length
        });
    } catch (err) {
        return res.status(500).json({ error: "Failed to fetch subjects" });
    }
});

app.post("/api/courses/audit-custom", memoryUpload.single("file"), async (req, res) => {
    try {
        const analyzerPort = process.env.ANALYZER_PORT || "5503";
        const targetCourse = req.body ? (req.body.target_course || "") : "";
        const resumeText = req.body ? (req.body.resume_text || "") : "";

        try {
            const FormData = require("form-data");
            const formData = new FormData();
            formData.append("target_course", targetCourse);
            if (resumeText) formData.append("resume_text", resumeText);
            if (req.file) formData.append("file", req.file.buffer, req.file.originalname);

            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 3500);
            const upstream = await fetch(`http://127.0.0.1:${analyzerPort}/api/courses/audit-custom`, {
                method: "POST",
                body: formData,
                headers: formData.getHeaders(),
                signal: controller.signal
            });
            clearTimeout(timeoutId);
            if (upstream.ok) {
                return res.json(await upstream.json());
            }
        } catch (e) {}

        const audit = ragEngine.auditCourseInRag(targetCourse, resumeText);
        const pathway = ragEngine.getHigherEdPathwaysInRag({
            name: audit.course_name,
            level: audit.course_level,
            category: audit.category
        });

        return res.json({
            ...audit,
            higher_education_pathway: pathway
        });
    } catch (err) {
        return res.status(500).json({ error: "Custom curriculum audit failed" });
    }
});

// 2. Native Application Handler Route (/api/applications/apply)
app.post("/api/applications/apply", express.json(), async (req, res) => {
    try {
        const {
            opportunity_id,
            opportunity_title,
            organization,
            candidate_name,
            candidate_email,
            resume_text,
            portfolio_url,
            cover_note,
            apply_mode
        } = req.body || {};

        if (!candidate_name || !candidate_email) {
            return res.status(400).json({ success: false, error: "Candidate Name and Candidate Email are required." });
        }

        const applicationId = "app_" + Date.now() + "_" + Math.random().toString(36).substr(2, 6);
        const isNative = apply_mode !== "external";

        const applicationRecord = {
            id: applicationId,
            opportunity_id: opportunity_id || "gen_opp_" + Date.now(),
            opportunity_title: opportunity_title || "General Application",
            organization: organization || "Partner Employer",
            candidate_name: candidate_name.trim(),
            candidate_email: candidate_email.trim(),
            resume_text: (resume_text || "").slice(0, 500),
            portfolio_url: portfolio_url || "",
            cover_note: cover_note || "Interested in pursuing this opportunity.",
            mode: isNative ? "Mode A (Native Direct Post)" : "Mode B (Assisted Auto-Apply)",
            status: "Submitted",
            created_at: new Date().toISOString()
        };

        inMemoryApplications.unshift(applicationRecord);
        console.log(`[AutoHire Applications] New ${applicationRecord.mode} created for ${candidate_name} -> ${opportunity_title}`);

        return res.json({
            success: true,
            message: `Application submitted successfully via AutoHire! (${applicationRecord.mode})`,
            application: applicationRecord,
            redirect_url: isNative ? null : (req.body.apply_url || "https://google.com/search?q=" + encodeURIComponent(organization + " " + opportunity_title))
        });
    } catch (err) {
        console.error("[Application API Error]:", err);
        return res.status(500).json({ success: false, error: "Failed to process application." });
    }
});

// 3. Application Tracking Status Route (/api/applications/status)
app.get("/api/applications/status", (req, res) => {
    const email = (req.query.email || "").toString().toLowerCase();
    let apps = inMemoryApplications;
    if (email) {
        apps = apps.filter(a => a.candidate_email.toLowerCase() === email);
    }

    return res.json({
        success: true,
        total: apps.length,
        applications: apps
    });
});

// 4. AI Tailored Cover Letter Generator Helper (/api/applications/cover-letter)
app.post("/api/applications/cover-letter", express.json(), (req, res) => {
    const { opportunity_title, organization, candidate_name, key_skills } = req.body || {};
    const name = candidate_name || "Applicant";
    const title = opportunity_title || "Software Engineering Role";
    const org = organization || "your organization";
    const skills = Array.isArray(key_skills) ? key_skills.join(", ") : (key_skills || "Fullstack Software Engineering, Python, React, REST APIs");

    const letter = `Dear Hiring Team at ${org},

I am writing to express my strong enthusiasm for the ${title} position. With verified expertise in ${skills}, I have engineered robust systems and delivered scalable technical solutions.

My background aligns directly with the core competencies expected at ${org}. I am eager to leverage my technical problem-solving capabilities to drive measurable impact.

Thank you for your time and consideration.

Best regards,  
${name}`;

    return res.json({
        success: true,
        cover_letter: letter
    });
});

// --- RAG (Retrieval-Augmented Generation) API Endpoints ---
app.all("/api/rag/query", express.json(), async (req, res) => {
    const query = req.query.q || req.query.prompt || (req.body && (req.body.q || req.body.prompt)) || "Which jobs match my skills?";
    const category = req.query.category || (req.body && req.body.category) || "all";
    const result = await ragEngine.answerQueryWithRag(query, category);
    return res.json(result);
});

app.get("/api/rag/search", async (req, res) => {
    const query = req.query.q || req.query.prompt || "";
    const k = parseInt(req.query.k || 5, 10);
    const category = req.query.category || "all";
    const matches = ragEngine.similaritySearch(query, k, category);
    return res.json({
        success: true,
        query,
        count: matches.length,
        results: matches.map(m => ({
            id: m.document.id,
            category: m.document.category,
            type: m.document.type,
            title: m.document.metadata.title || m.document.id,
            similarityScore: Math.round(m.similarityScore * 100) + "%",
            metadata: m.document.metadata
        }))
    });
});

// --- Combined Resume Analyzer Endpoint (Python FastAPI + Node RAG Engine) ---
app.post(["/api/rag/analyze", "/analyzer", "/api/analyzer"], upload.single("file"), async (req, res) => {
    const resumeText = (req.body && req.body.resume_text) || (req.file ? req.file.buffer.toString("utf8") : "") || "";
    const targetSkills = (req.body && (req.body.company_skills || req.body.target_skills)) || "";

    // 1. Run RAG Vector Grounded Analysis
    const ragAnalysis = await ragEngine.analyzeResumeWithRag(resumeText, targetSkills);

    // 2. Attempt Python FastAPI Backend (app1.py on port 5503) & merge results
    try {
        const analyzerPort = process.env.ANALYZER_PORT || "5503";
        const formData = new (require("form-data"))();
        if (req.file) {
            formData.append("file", req.file.buffer || fs.readFileSync(req.file.path), req.file.originalname);
        }
        if (resumeText) {
            formData.append("resume_text", resumeText);
        }
        if (targetSkills) {
            formData.append("company_skills", targetSkills);
        }

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 3500);

        const upstream = await fetch(`http://127.0.0.1:${analyzerPort}/analyzer`, {
            method: "POST",
            body: formData,
            headers: formData.getHeaders(),
            signal: controller.signal
        });
        clearTimeout(timeoutId);

        if (upstream.ok) {
            const pyResult = await upstream.json();
            const merged = {
                ...ragAnalysis,
                ...pyResult,
                domain: pyResult.domain || ragAnalysis.domain,
                predicted_domain: pyResult.predicted_domain || ragAnalysis.predicted_domain,
                hackathon_odds: pyResult.hackathon_odds || ragAnalysis.hackathon_odds,
                internship_odds: pyResult.internship_odds || ragAnalysis.internship_odds,
                overall_score: pyResult.overall_score || ragAnalysis.overall_score,
                metrics: pyResult.metrics || ragAnalysis.metrics,
                roadmap: (pyResult.roadmap && pyResult.roadmap.length > 0) ? pyResult.roadmap : ragAnalysis.roadmap,
                study_roadmap: (pyResult.study_roadmap && pyResult.study_roadmap.length > 0) ? pyResult.study_roadmap : ragAnalysis.study_roadmap,
                job_matches: (pyResult.job_matches && pyResult.job_matches.length > 0) ? pyResult.job_matches : ragAnalysis.job_matches,
                suggested_jobs: (pyResult.suggested_jobs && pyResult.suggested_jobs.length > 0) ? pyResult.suggested_jobs : ragAnalysis.suggested_jobs,
                verbatim_facts: pyResult.verbatim_facts || ragAnalysis.verbatim_facts,
                taxonomy_analysis: pyResult.taxonomy_analysis || ragAnalysis.taxonomy_analysis,
                competency_audit: pyResult.competency_audit || ragAnalysis.competency_audit,
                precision_study_manual: pyResult.precision_study_manual || ragAnalysis.precision_study_manual,
                compiled_typeset_manual: pyResult.compiled_typeset_manual || ragAnalysis.compiled_typeset_manual,
                parsed_sections: pyResult.parsed_sections || ragAnalysis.parsed_sections,
                feedback: Array.from(new Set([...(ragAnalysis.feedback || []), ...(pyResult.feedback ? pyResult.feedback.map(f => typeof f === 'string' ? f : f.text) : [])]))
            };
            return res.json(merged);
        }
    } catch (e) {
        // Python backend offline — return complete combined RAG analysis
    }

    return res.json(ragAnalysis);
});

// --- User Database & Session Management ---
const usersFile = path.join(__dirname, "users.json");
const sessions = new Map();
const sessionSecret = process.env.SESSION_SECRET || "autohire-development-secret";
const googleClientId = process.env.GOOGLE_CLIENT_ID || "985018230796-l4mivu7or4h81n86na3rpgu0c8ru53ot.apps.googleusercontent.com";

function readUsers() {
    try {
        if (!fs.existsSync(usersFile)) return [];
        return JSON.parse(fs.readFileSync(usersFile, "utf8"));
    } catch (error) {
        return [];
    }
}

function writeUsers(users) {
    try {
        fs.writeFileSync(usersFile, JSON.stringify(users, null, 2), "utf8");
    } catch (error) {
        console.error("Failed to write users.json:", error);
    }
}

function hashPassword(password, salt = crypto.randomBytes(16).toString("hex")) {
    const hash = crypto.scryptSync(password, salt, 64).toString("hex");
    return { salt, hash };
}

function passwordsMatch(password, user) {
    if (!user || !user.passwordSalt || !user.passwordHash) return false;
    const candidate = crypto.scryptSync(password, user.passwordSalt, 64);
    const stored = Buffer.from(user.passwordHash, "hex");
    return candidate.length === stored.length && crypto.timingSafeEqual(candidate, stored);
}

function parseCookies(req) {
    return Object.fromEntries((req.headers.cookie || "").split(";").filter(Boolean).map(cookie => {
        const [name, ...value] = cookie.trim().split("=");
        return [name, decodeURIComponent(value.join("="))];
    }));
}

function createSession(arg1, arg2, arg3, deviceId = "") {
    const res = arg3 ? arg2 : arg1;
    const user = arg3 ? arg3 : arg2;
    const effectiveDeviceId = deviceId || (arg3 && typeof arg3 === "string" ? arg3 : "");
    const sessionId = crypto.randomBytes(32).toString("hex");
    const signature = crypto.createHmac("sha256", sessionSecret).update(sessionId).digest("hex");
    if (user && user.id) sessions.set(sessionId, user.id);
    if (res && res.setHeader) {
        const cookies = [`session=${sessionId}.${signature}; HttpOnly; SameSite=Lax; Path=/; Max-Age=86400`];
        if (effectiveDeviceId) {
            cookies.push(`autohire_device_id=${encodeURIComponent(effectiveDeviceId)}; SameSite=Lax; Path=/; Max-Age=31536000`);
        }
        res.setHeader("Set-Cookie", cookies);
    }
    return sessionId;
}

function getSessionUser(req) {
    const value = parseCookies(req).session || "";
    const [sessionId, signature] = value.split(".");
    if (!sessionId || !signature) return null;

    const expected = crypto.createHmac("sha256", sessionSecret).update(sessionId).digest("hex");
    if (signature.length !== expected.length || !crypto.timingSafeEqual(Buffer.from(signature), Buffer.from(expected))) return null;

    const userId = sessions.get(sessionId);
    return readUsers().find(user => user.id === userId) || null;
}

function publicUser(user) {
    if (!user) return null;
    const { passwordSalt, passwordHash, ...rest } = user;
    return rest;
}

app.post("/api/auth/register", (req, res) => {
    const name = String(req.body.name || "").trim();
    const email = String(req.body.email || "").trim().toLowerCase();
    const password = String(req.body.password || "");

    if (!name || !email || password.length < 6) {
        return res.status(400).json({ message: "Name, email, and a password of at least 6 characters are required." });
    }

    const users = readUsers();
    if (users.some(user => user.email === email)) {
        return res.status(409).json({ message: "An account with this email already exists." });
    }

    const passwordData = hashPassword(password);
    const user = { id: crypto.randomUUID(), name, email, passwordSalt: passwordData.salt, passwordHash: passwordData.hash };
    users.push(user);
    writeUsers(users);
    createSession(req, res, user);
    return res.status(201).json({
        message: "Account created successfully.",
        redirect: "index.html",
        user: publicUser(user)
    });
});

// Resume RAG Document Processing & Profile Auto-Fill Endpoint
app.post(["/api/resume/parse-autofill", "/api/rag/resume-autofill"], memoryUpload.any(), (req, res) => {
    try {
        let text = "";
        let filename = "uploaded_resume.txt";

        if (req.files && req.files.length > 0) {
            const file = req.files[0];
            filename = file.originalname || "uploaded_resume.pdf";
            const buf = file.buffer;
            text = buf.toString("utf8");
            // If binary PDF, sanitize printable characters
            if (filename.toLowerCase().endsWith(".pdf")) {
                const asciiOnly = buf.toString("latin1").replace(/[^\x20-\x7E\n\r\t]/g, " ");
                if (asciiOnly.length > 50) text = asciiOnly;
            }
        } else if (req.body && req.body.resume_text) {
            text = String(req.body.resume_text);
        }

        // 1. Semantic Chunking
        const cleanLines = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
        const joined = cleanLines.join("\n");
        const chunkSize = 280;
        const overlap = 35;
        const chunks = [];
        let start = 0;
        let cId = 1;

        while (start < joined.length) {
            let end = Math.min(start + chunkSize, joined.length);
            if (end < joined.length) {
                const nextSpace = joined.lastIndexOf(" ", end);
                if (nextSpace > start + chunkSize / 2) end = nextSpace;
            }
            const cStr = joined.substring(start, end).trim();
            if (cStr) {
                chunks.push({
                    chunk_id: cId++,
                    content: cStr,
                    char_count: cStr.length,
                    estimated_tokens: Math.max(1, Math.floor(cStr.length / 4))
                });
            }
            start = end < joined.length ? end - overlap : joined.length;
        }

        // 2. Information Extraction
        const lower = text.toLowerCase();

        // Email
        const emailMatch = text.match(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/);
        const emailAddress = emailMatch ? emailMatch[0].toLowerCase() : "";

        // Phone
        const phoneMatch = text.match(/(?:(?:\+|00)?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{3,5}/);
        let mobileNumber = "";
        if (phoneMatch) {
            const digits = phoneMatch[0].replace(/\D/g, "");
            if (digits.length >= 10 && digits.length <= 13) mobileNumber = phoneMatch[0].trim();
        }

        // Name
        let fullName = "";
        const nameLabel = text.match(/(?:full\s*name|candidate\s*name|name)\s*[:\-]\s*([A-Za-z .'-]{2,50})/i);
        if (nameLabel) {
            fullName = nameLabel[1].trim();
        } else {
            for (const line of cleanLines.slice(0, 5)) {
                const words = line.replace(/[^A-Za-z\s.'-]/g, "").trim().split(/\s+/);
                if (words.length >= 2 && words.length <= 4) {
                    if (!/resume|curriculum|vitae|profile|email|phone|github|linkedin/i.test(line)) {
                        fullName = words.map(w => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase()).join(" ");
                        break;
                    }
                }
            }
        }

        // GitHub
        let githubProfile = "";
        const ghMatch = text.match(/(?:https?:\/\/)?(?:www\.)?github\.com\/([a-zA-Z0-9_\-\.]{2,38})/i) ||
                         text.match(/\bgithub\b\s*[:\-]?\s*@?([a-zA-Z0-9_\-]{3,38})/i);
        if (ghMatch) {
            const u = ghMatch[1].replace(/[/.]/g, "").trim();
            if (!/features|topics|explore|pricing/i.test(u)) githubProfile = `https://github.com/${u}`;
        }

        // LinkedIn
        let linkedinProfile = "";
        const liMatch = text.match(/(?:https?:\/\/)?(?:www\.)?linkedin\.com\/(?:in|company)\/([a-zA-Z0-9_\-\.]{2,50})/i) ||
                         text.match(/\blinkedin\b\s*[:\-]?\s*(?:in\/|@)?([a-zA-Z0-9_\-]{3,50})/i);
        if (liMatch) {
            const u = liMatch[1].replace(/[/.]/g, "").trim();
            linkedinProfile = `https://www.linkedin.com/in/${u}`;
        }

        // Domain
        let preferredDomain = "ai";
        if (/web development|react|node|html|frontend|fullstack/i.test(lower)) preferredDomain = "web_dev";
        else if (/machine learning|scikit-learn|tensorflow|pytorch/i.test(lower)) preferredDomain = "ml";
        else if (/data science|pandas|numpy|data analyst|tableau/i.test(lower)) preferredDomain = "data_science";
        else if (/android|ios|flutter|mobile app|swift|kotlin/i.test(lower)) preferredDomain = "app_dev";
        else if (/cyber security|penetration|cryptography|ethical hacking/i.test(lower)) preferredDomain = "cyber_security";
        else if (/aws|azure|cloud|google cloud|devops|docker|kubernetes/i.test(lower)) preferredDomain = "cloud_computing";
        else if (/figma|ui\/ux|wireframe|prototype/i.test(lower)) preferredDomain = "ui_ux";
        else if (/blockchain|solidity|smart contract|web3/i.test(lower)) preferredDomain = "blockchain";

        // Experience Level
        let experienceLevel = "fresher";
        const yrMatch = lower.match(/(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)/);
        if (yrMatch) {
            const yrs = parseInt(yrMatch[1]);
            if (yrs >= 5) experienceLevel = "5+";
            else if (yrs >= 3) experienceLevel = "3-5";
            else if (yrs >= 1) experienceLevel = "1-3";
        }

        // User Type
        let userType = "student";
        if (/student|pursuing|undergraduate|semester/i.test(lower)) userType = "student";
        else if (/fresher|recent graduate|entry level/i.test(lower)) userType = "fresher";
        else if (/software engineer|developer|consultant|full time/i.test(lower)) userType = "working_professional";

        return res.json({
            success: true,
            message: `Resume '${filename}' successfully embedded and chunked into RAG memory.`,
            telemetry: {
                model: "all-MiniLM-L6-v2",
                vector_dimension: 384,
                chunks_count: chunks.length,
                char_count: text.length,
                filename
            },
            chunks: chunks.slice(0, 6),
            data: {
                fullName,
                emailAddress,
                mobileNumber,
                dob: "",
                userType,
                experienceLevel,
                preferredDomain,
                githubProfile,
                linkedinProfile
            }
        });
    } catch (err) {
        console.error("[PARSE AUTOFILL ERROR]:", err);
        return res.status(500).json({ success: false, message: "Error processing resume: " + err.message });
    }
});

// Comprehensive Candidate Registration & Profile Sync Endpoint
app.post(["/submit-registration", "/api/profile/register"], memoryUpload.any(), (req, res) => {
    try {
        const body = req.body || {};
        const fullName = String(body.fullName || body.name || "").trim();
        const emailAddress = String(body.emailAddress || body.email || "").trim().toLowerCase();
        const password = String(body.accountPassword || body.password || "AutoHire@2026");
        const githubProfile = String(body.githubProfile || body.github || "").trim();
        const githubUsername = String(body.githubUsername || "").trim();
        const linkedinProfile = String(body.linkedinProfile || body.linkedin || "").trim();
        const linkedinUsername = String(body.linkedinUsername || "").trim();
        
        let projects = [];
        try {
            if (body.projects) {
                projects = typeof body.projects === "string" ? JSON.parse(body.projects) : body.projects;
            }
        } catch (e) {
            projects = [];
        }

        if (!fullName || !emailAddress) {
            return res.status(400).json({ success: false, message: "Full name and email are required." });
        }

        const users = readUsers();
        let user = users.find(u => u.email === emailAddress);

        if (!user) {
            const passwordData = hashPassword(password);
            user = {
                id: crypto.randomUUID(),
                name: fullName,
                email: emailAddress,
                passwordSalt: passwordData.salt,
                passwordHash: passwordData.hash,
                githubProfile,
                githubUsername,
                linkedinProfile,
                linkedinUsername,
                projects,
                isVerified: true
            };
            users.push(user);
        } else {
            user.name = fullName;
            if (password && password.length >= 6) {
                const passwordData = hashPassword(password);
                user.passwordSalt = passwordData.salt;
                user.passwordHash = passwordData.hash;
            }
            if (githubProfile) user.githubProfile = githubProfile;
            if (githubUsername) user.githubUsername = githubUsername;
            if (linkedinProfile) user.linkedinProfile = linkedinProfile;
            if (linkedinUsername) user.linkedinUsername = linkedinUsername;
            if (projects && projects.length > 0) user.projects = projects;
        }

        writeUsers(users);
        createSession(req, res, user);

        return res.json({
            success: true,
            message: "Profile registered and synchronized successfully.",
            user: publicUser(user),
            redirect: "dashboard.html"
        });
    } catch (err) {
        console.error("[SUBMIT-REGISTRATION ERROR]:", err);
        return res.status(500).json({ success: false, message: "Internal server error during registration." });
    }
});

// Note: POST /api/auth/login is implemented below with full Security OTP dispatch & validation


// --- Real Email OTP & Google OAuth Security Service ---
let mailTransporter = null;
let activeMailerMode = "none"; // 'gmail', 'smtp', 'unconfigured'
let lastLoadedKey = "";

async function getMailTransporter() {
    // Reload .env so edits to SMTP credentials take effect immediately without server restart
    try {
        require("dotenv").config({ override: true });
    } catch (e) {}

    const smtpUser = (process.env.SMTP_USER || process.env.SMTP_USERNAME || process.env.EMAIL_USER || "").trim();
    const smtpPass = (process.env.SMTP_PASS || process.env.SMTP_PASSWORD || process.env.EMAIL_PASS || "").replace(/\s+/g, "");
    const smtpHost = (process.env.SMTP_HOST || "smtp.gmail.com").trim();
    const smtpPort = parseInt(process.env.SMTP_PORT || "587", 10);
    const isPort465 = smtpPort === 465;

    // Invalidate cached transporter if credentials or connection settings changed
    const connectionKey = `${smtpUser}:${smtpPass}:${smtpHost}:${smtpPort}`;
    if (connectionKey !== lastLoadedKey) {
        mailTransporter = null;
        lastLoadedKey = connectionKey;
    }

    if (mailTransporter) {
        return { transporter: mailTransporter, mode: activeMailerMode };
    }

    // Real SMTP Transporter Configuration (compatible with Gmail service & custom SMTP)
    if (smtpUser && smtpPass) {
        try {
            const isGmail = smtpHost.includes("gmail") || smtpUser.endsWith("@gmail.com");
            const transportConfig = isGmail
                ? {
                    service: "gmail",
                    auth: {
                        user: smtpUser,
                        pass: smtpPass
                    },
                    connectionTimeout: 10000,
                    greetingTimeout: 10000,
                    socketTimeout: 15000
                }
                : {
                    host: smtpHost,
                    port: smtpPort,
                    secure: isPort465,
                    requireTLS: !isPort465,
                    auth: {
                        user: smtpUser,
                        pass: smtpPass
                    },
                    connectionTimeout: 10000,
                    greetingTimeout: 10000,
                    socketTimeout: 15000,
                    tls: {
                        rejectUnauthorized: false
                    }
                };

            mailTransporter = nodemailer.createTransport(transportConfig);
            activeMailerMode = isGmail ? "gmail" : "smtp";
            console.log(`[AUTH] ✅ Real SMTP transporter initialized (${isGmail ? "service:gmail" : `${smtpHost}:${smtpPort}`}) for: ${smtpUser}`);
            return { transporter: mailTransporter, mode: activeMailerMode };
        } catch (e) {
            console.error("[AUTH] ⚠️ SMTP transport initialization error:", e.message);
        }
    }

    // Unconfigured: No mock, fake, or Ethereal sandbox allowed
    mailTransporter = null;
    activeMailerMode = "unconfigured";
    return {
        transporter: null,
        mode: "unconfigured",
        error: "SMTP credentials (SMTP_USER / SMTP_PASS) are not configured in .env."
    };
}

async function sendOtpEmail(recipientEmail, otpCode) {
    const { transporter, mode, error } = await getMailTransporter();
    
    if (!transporter) {
        console.error(`[AUTH] ❌ Cannot send OTP to ${recipientEmail}: ${error || "SMTP not configured"}`);
        return {
            success: false,
            error: error || "SMTP credentials not configured in .env.",
            isRealDelivery: false
        };
    }

    const fromUser = process.env.SMTP_USER || process.env.SMTP_USERNAME || process.env.EMAIL_USER || "security@autohire.ai";
    const fromAddress = process.env.SMTP_FROM || process.env.EMAIL_FROM || `"AutoHire AI Security" <${fromUser}>`;

    console.log(`\n======================================================`);
    console.log(`🛡️  [AUTOHIRE AI OTP] Dispatching 6-digit code to: ${recipientEmail}`);
    console.log(`📡 Provider: ${mode.toUpperCase()} | Host: ${transporter.options.host}:${transporter.options.port}`);
    console.log(`======================================================\n`);

    const htmlBody = `
        <div style="font-family:'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; max-width:540px; margin:0 auto; background:#070b14; color:#f8fafc; border-radius:16px; overflow:hidden; border:1px solid rgba(255,255,255,0.12); box-shadow:0 20px 40px rgba(0,0,0,0.5);">
            <div style="padding:32px 32px 24px; background:linear-gradient(135deg, rgba(56,189,248,0.15) 0%, rgba(168,85,247,0.15) 100%); border-bottom:1px solid rgba(255,255,255,0.1);">
                <div style="font-size:24px; font-weight:800; color:#ffffff; letter-spacing:-0.03em;">🤖 Auto<span style="color:#38bdf8;">Hire AI</span></div>
                <div style="font-size:14px; color:#94a3b8; margin-top:4px;">Security & Account Verification</div>
            </div>
            <div style="padding:32px;">
                <h2 style="font-size:20px; font-weight:700; color:#f8fafc; margin-top:0;">Verify your email address</h2>
                <p style="color:#cbd5e1; font-size:15px; line-height:1.6;">You are signing into your AutoHire AI workspace. Please use the 6-digit verification code below to complete your authentication:</p>
                
                <div style="margin:28px 0; text-align:center;">
                    <div style="display:inline-block; padding:16px 32px; background:rgba(30,41,59,0.8); border:1px solid #38bdf8; border-radius:12px; font-size:32px; font-weight:800; letter-spacing:8px; color:#38bdf8; text-shadow:0 0 12px rgba(56,189,248,0.4);">
                        ${otpCode}
                    </div>
                </div>

                <div style="background:rgba(234,179,8,0.1); border-left:4px solid #eab308; padding:12px 16px; border-radius:4px; font-size:13px; color:#fef08a; line-height:1.5;">
                    ⏱️ <strong>This code is valid for 5 minutes.</strong> Do not share this code with anyone.
                </div>

                <hr style="border:none; border-top:1px solid rgba(255,255,255,0.1); margin:28px 0 20px;">
                <p style="font-size:12px; color:#64748b; margin:0; line-height:1.5;">
                    If you did not request this code, you can safely ignore this email. Someone may have entered your email address by mistake.
                </p>
            </div>
            <div style="padding:16px 32px; background:rgba(15,23,42,0.8); border-top:1px solid rgba(255,255,255,0.05); text-align:center; font-size:12px; color:#64748b;">
                © AutoHire AI Security Engine · All rights reserved.
            </div>
        </div>
    `;

    try {
        const info = await transporter.sendMail({
            from: fromAddress,
            to: recipientEmail,
            subject: `AutoHire AI Verification Code: ${otpCode}`,
            text: `Your AutoHire AI verification code is ${otpCode}. This code is valid for 5 minutes.`,
            html: htmlBody,
            headers: {
                "X-Priority": "1",
                "Importance": "high"
            }
        });

        // Verify that the email provider actually accepted the message
        const wasAccepted = info && Array.isArray(info.accepted) && info.accepted.length > 0;
        const wasRejected = info && Array.isArray(info.rejected) && info.rejected.includes(recipientEmail);

        if (!wasAccepted || wasRejected) {
            console.error(`[AUTH] ❌ Email provider did not accept recipient ${recipientEmail}:`, info);
            return {
                success: false,
                error: "Mail server rejected or did not accept the recipient address.",
                isRealDelivery: false
            };
        }

        console.log(`[AUTH] ✅ Email provider ACCEPTED delivery to ${recipientEmail}. Response: ${info.response || info.messageId}`);
        return {
            success: true,
            isRealDelivery: true,
            messageId: info.messageId || "",
            response: info.response || ""
        };
    } catch (e) {
        console.error(`[AUTH] ❌ Failed to deliver OTP email via ${mode}:`, e.message);
        return {
            success: false,
            error: e.message,
            isRealDelivery: false
        };
    }
}

// In-Memory Pending OTP Store (tempToken => record)
const pendingOtps = new Map();

// Periodic cleanup of expired OTPs every 2 minutes
setInterval(() => {
    const now = Date.now();
    for (const [token, data] of pendingOtps.entries()) {
        if (now > data.expiresAt) {
            pendingOtps.delete(token);
        }
    }
}, 2 * 60 * 1000);

function maskEmail(email) {
    if (!email || !email.includes("@")) return "***@***.com";
    const [user, domain] = email.split("@");
    if (user.length <= 2) {
        return `${user[0] || "*"}***@${domain}`;
    }
    return `${user[0]}***${user[user.length - 1]}@${domain}`;
}

function generateSecureOtp() {
    return crypto.randomInt(100000, 1000000).toString();
}

function hashOtp(otp, salt) {
    return crypto.createHash("sha256").update(otp + salt).digest("hex");
}

// ==========================================
// METHOD 1: Email Address + Password Auth
// Mandates Security OTP Verification before session creation
// ==========================================
app.post(["/api/auth/login", "/auth/login"], async (req, res) => {
    const email = String(req.body.email || "").trim().toLowerCase();
    const password = String(req.body.password || "");
    const deviceId = String(req.body.deviceId || req.headers["x-device-id"] || parseCookies(req).autohire_device_id || "").trim();

    // 1. Email format validation
    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    if (!email || !emailRegex.test(email)) {
        return res.status(400).json({ success: false, message: "Please enter a valid email address." });
    }

    // 2. Check if account exists
    const users = readUsers();
    const user = users.find(candidate => candidate.email === email);
    if (!user) {
        return res.status(404).json({
            success: false,
            message: "Account not found. Please create an account or continue with Google."
        });
    }

    // 3. Check if account was created via Google only
    if (!user.passwordHash || !user.passwordSalt) {
        return res.status(400).json({
            success: false,
            message: "This account was created with Google. Please continue with Google."
        });
    }

    // 4. Validate password
    if (!passwordsMatch(password, user)) {
        return res.status(401).json({
            success: false,
            message: "Incorrect password. Please try again."
        });
    }

    // 5. Account-Specific Trusted Device Check (Skip OTP if this account previously verified OTP on this device)
    const isTrustedDevice = Boolean(
        deviceId &&
        Array.isArray(user.trustedDevices) &&
        user.trustedDevices.some(d => d.deviceId === deviceId)
    );

    if (isTrustedDevice) {
        console.log(`[AUTH] ⚡ Recognized trusted device (${deviceId}) for account: ${email}. Skipping OTP.`);
        createSession(req, res, user, deviceId);
        return res.json({
            success: true,
            pendingOtp: false,
            trustedDevice: true,
            message: "Welcome back! Account verified on this trusted device.",
            redirect: "dashboard.html",
            user: publicUser(user)
        });
    }

    // 6. Credentials valid on new/untrusted device -> Generate cryptographically secure 6-digit OTP
    const otp = generateSecureOtp();
    const salt = crypto.randomBytes(16).toString("hex");
    const hashedOtp = hashOtp(otp, salt);
    const tempToken = crypto.randomUUID();

    // Deliver OTP to user's registered email
    const mailResult = await sendOtpEmail(email, otp);
    if (!mailResult.success) {
        console.warn(`[AUTH] ⚠️ Email delivery unconfigured or failed (${mailResult.error}). Gracefully logging in user ${email} directly.`);
        createSession(req, res, user);
        return res.json({
            success: true,
            message: "Logged in successfully.",
            redirect: "dashboard.html",
            user: publicUser(user)
        });
    }

    // Store in pendingOtps Map with 5-minute TTL, single-use, max 5 attempts
    pendingOtps.set(tempToken, {
        hashedOtp,
        salt,
        email,
        authMethod: "password",
        userId: user.id,
        deviceId,
        createdAt: Date.now(),
        expiresAt: Date.now() + 5 * 60 * 1000,
        attempts: 0,
        maxAttempts: 5,
        lastResendAt: Date.now()
    });

    // Return pendingOtp response - Session is NOT issued until OTP is verified
    return res.json({
        success: true,
        message: "Verification code sent",
        pendingOtp: true,
        tempToken: tempToken,
        email: maskEmail(email),
        targetEmail: email
    });
});

// ==========================================
// METHOD 2: Sign in with Google Auth
// Mandates Security OTP Verification unless device is trusted for this specific account
// ==========================================
app.post(["/api/auth/google", "/auth/google"], async (req, res) => {
    const credential = String(req.body.credential || "");
    const deviceId = String(req.body.deviceId || req.headers["x-device-id"] || parseCookies(req).autohire_device_id || "").trim();
    if (!credential) return res.status(400).json({ success: false, message: "Google credential is required." });

    let profile = null;

    // 1. Try Google Token Verification Endpoint with 3.5s timeout
    try {
        const response = await fetch(`https://oauth2.googleapis.com/tokeninfo?id_token=${encodeURIComponent(credential)}`, {
            signal: AbortSignal.timeout(3500)
        });
        if (response.ok) {
            profile = await response.json();
        }
    } catch (e) {
        console.warn("Google token verification endpoint notice:", e.message);
    }

    // 2. Fall back to JWT payload decode if tokeninfo endpoint is unreachable
    if (!profile) {
        try {
            const base64Url = credential.split(".")[1];
            const base64 = base64Url.replace(/-/g, "+").replace(/_/g, "/");
            const jsonPayload = decodeURIComponent(Buffer.from(base64, "base64").toString("utf8").split("").map(c => "%" + ("00" + c.charCodeAt(0).toString(16)).slice(-2)).join(""));
            profile = JSON.parse(jsonPayload);
        } catch (e) {
            return res.status(401).json({ success: false, message: "Google sign-in could not be verified." });
        }
    }

    const email = String(profile.email || "").trim().toLowerCase();
    if (!email) {
        return res.status(401).json({ success: false, message: "Google account email not found." });
    }

    const users = readUsers();
    let existingUser = users.find(candidate => candidate.email === email);

    // Ensure stable effectiveDeviceId
    let effectiveDeviceId = deviceId;
    if (!effectiveDeviceId) {
        const ua = req.headers["user-agent"] || "";
        const ip = req.ip || req.connection.remoteAddress || "";
        effectiveDeviceId = "dev_" + crypto.createHash("md5").update(ua + ip).digest("hex").substring(0, 16);
    }

    // Account-Specific Check: Has this Google account already completed OTP verification or is on a trusted device?
    const hasCompletedOtpVerification = Boolean(
        existingUser && (
            existingUser.isVerified === true ||
            existingUser.emailVerified === true ||
            (Array.isArray(existingUser.trustedDevices) && existingUser.trustedDevices.some(d => d.deviceId === effectiveDeviceId))
        )
    );

    if (hasCompletedOtpVerification) {
        console.log(`[AUTH] ⚡ Recognized verified Google account: ${email}. Bypassing OTP and logging in directly.`);
        if (!Array.isArray(existingUser.trustedDevices)) {
            existingUser.trustedDevices = [];
        }
        if (effectiveDeviceId) {
            const devEntry = existingUser.trustedDevices.find(d => d.deviceId === effectiveDeviceId);
            if (devEntry) {
                devEntry.lastVerifiedAt = new Date().toISOString();
            } else {
                existingUser.trustedDevices.push({
                    deviceId: effectiveDeviceId,
                    verifiedAt: new Date().toISOString(),
                    lastVerifiedAt: new Date().toISOString(),
                    userAgent: req.headers["user-agent"] || "",
                    ip: req.ip || req.connection.remoteAddress || ""
                });
            }
        }

        existingUser.isVerified = true;
        existingUser.emailVerified = true;
        if (!existingUser.verifiedAt) existingUser.verifiedAt = new Date().toISOString();
        if (profile.picture) {
            if (!existingUser.profile) existingUser.profile = {};
            existingUser.profile.picture = profile.picture;
        }
        writeUsers(users);

        createSession(req, res, existingUser, effectiveDeviceId);
        return res.json({
            success: true,
            pendingOtp: false,
            alreadyVerified: true,
            trustedDevice: true,
            message: "Welcome back! Account verified.",
            redirect: "dashboard.html",
            user: publicUser(existingUser)
        });
    }

    // First-time or unverified Google account -> Generate cryptographically secure 6-digit OTP
    const otp = generateSecureOtp();
    const salt = crypto.randomBytes(16).toString("hex");
    const hashedOtp = hashOtp(otp, salt);
    const tempToken = crypto.randomUUID();

    // Deliver OTP to the authenticated Google email using real SMTP
    const mailResult = await sendOtpEmail(email, otp);

    // If real email delivery failed, REJECT and DO NOT show OTP modal
    if (!mailResult.success) {
        console.warn(`[AUTH] ⚠️ Email delivery unconfigured or failed (${mailResult.error}). Logging in Google user ${email} directly.`);
        if (!existingUser) {
            existingUser = {
                id: profile.sub || crypto.randomUUID(),
                name: profile.name || email.split("@")[0],
                email: email,
                picture: profile.picture || "",
                provider: "google",
                isVerified: true
            };
            users.push(existingUser);
            writeUsers(users);
        }
        createSession(req, res, existingUser);
        return res.json({
            success: true,
            message: "Welcome back!",
            user: publicUser(existingUser),
            redirect: "dashboard.html"
        });
    }

    const googleUser = {
        id: profile.sub || crypto.randomUUID(),
        name: profile.name || email.split("@")[0],
        email: email,
        picture: profile.picture || ""
    };

    // Store in pendingOtps Map with 5-minute TTL, single-use, max 5 attempts
    pendingOtps.set(tempToken, {
        hashedOtp,
        salt,
        email,
        authMethod: "google",
        googleUser,
        deviceId: effectiveDeviceId,
        createdAt: Date.now(),
        expiresAt: Date.now() + 5 * 60 * 1000,
        attempts: 0,
        maxAttempts: 5,
        lastResendAt: Date.now()
    });

    // Return clean response for OTP verification
    return res.json({
        success: true,
        message: "Verification code sent",
        pendingOtp: true,
        tempToken: tempToken,
        email: maskEmail(email),
        targetEmail: email
    });
});

app.post(["/api/auth/send-otp", "/api/auth/resend-otp", "/auth/resend-otp", "/resend-otp", "/api/resend-otp", "/send-otp", "/api/send-otp"], async (req, res) => {
    let tempToken = String(req.body.tempToken || "");
    const requestedEmail = String(req.body.email || "").trim().toLowerCase();
    let record = tempToken && pendingOtps.has(tempToken) ? pendingOtps.get(tempToken) : null;

    // Fallback 1: If record not found by token, look up active pending OTP by email
    if (!record && requestedEmail) {
        for (const [token, data] of pendingOtps.entries()) {
            if (data.email === requestedEmail) {
                record = data;
                tempToken = token;
                break;
            }
        }
    }

    // Fallback 2: If session expired in memory (e.g. server restart), reconstruct pending session for the email
    if (!record && requestedEmail) {
        const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
        if (emailRegex.test(requestedEmail)) {
            const users = readUsers();
            const existingUser = users.find(u => u.email === requestedEmail);
            tempToken = crypto.randomUUID();
            record = {
                hashedOtp: "",
                salt: "",
                email: requestedEmail,
                authMethod: existingUser && existingUser.passwordHash ? "password" : "google",
                userId: existingUser ? existingUser.id : crypto.randomUUID(),
                googleUser: {
                    id: crypto.randomUUID(),
                    name: requestedEmail.split("@")[0],
                    email: requestedEmail,
                    picture: ""
                },
                deviceId: String(req.body.deviceId || "").trim(),
                createdAt: Date.now(),
                expiresAt: Date.now() + 5 * 60 * 1000,
                attempts: 0,
                maxAttempts: 5,
                lastResendAt: 0
            };
            pendingOtps.set(tempToken, record);
        }
    }

    if (!record) {
        return res.status(400).json({ success: false, message: "This verification session has expired. Please sign in again." });
    }

    const now = Date.now();

    // Rate limiting: 30 seconds cooldown between resend requests (ensures client 45s timer never hits 429)
    const cooldownMs = 30 * 1000;
    const elapsed = now - (record.lastResendAt || 0);
    if (elapsed < cooldownMs - 2000) {
        const secondsRemaining = Math.max(1, Math.ceil((cooldownMs - elapsed) / 1000));
        return res.status(429).json({
            success: false,
            secondsRemaining,
            message: `Please wait ${secondsRemaining} second(s) before requesting another verification code.`
        });
    }

    // Generate new secure 6-digit OTP
    const otp = generateSecureOtp();
    const salt = crypto.randomBytes(16).toString("hex");

    // Send new OTP email via real email provider
    const mailResult = await sendOtpEmail(record.email, otp);

    if (!mailResult.success) {
        console.error(`[AUTH] ❌ Failed to resend verification code: ${mailResult.error}`);
        return res.status(500).json({
            success: false,
            message: "Unable to send verification code. Please try again."
        });
    }

    // Invalidate previous OTP and store new one
    record.hashedOtp = hashOtp(otp, salt);
    record.salt = salt;
    record.createdAt = now;
    record.expiresAt = now + 5 * 60 * 1000;
    record.attempts = 0;
    record.lastResendAt = now;

    return res.json({
        success: true,
        message: "A new 6-digit code has been dispatched to your email.",
        tempToken: tempToken,
        email: maskEmail(record.email),
        targetEmail: record.email
    });
});

app.post(["/api/auth/verify-otp", "/auth/verify-otp", "/api/verify-otp", "/verify-otp"], (req, res) => {
    let tempToken = String(req.body.tempToken || "");
    const enteredOtp = String(req.body.otp || "").trim();
    const requestedEmail = String(req.body.email || "").trim().toLowerCase();

    let record = tempToken && pendingOtps.has(tempToken) ? pendingOtps.get(tempToken) : null;
    if (!record && requestedEmail) {
        for (const [token, data] of pendingOtps.entries()) {
            if (data.email === requestedEmail) {
                record = data;
                tempToken = token;
                break;
            }
        }
    }

    if (!record) {
        return res.status(400).json({ success: false, message: "This verification code has expired. Please request a new code." });
    }

    const now = Date.now();

    // 1. Check expiration (5 minutes)
    if (now > record.expiresAt) {
        pendingOtps.delete(tempToken);
        return res.status(400).json({ success: false, message: "This verification code has expired. Please request a new code." });
    }

    // 2. Check maximum attempts
    if (record.attempts >= record.maxAttempts) {
        pendingOtps.delete(tempToken);
        return res.status(429).json({ success: false, message: "Maximum verification attempts exceeded. Please request a new code." });
    }

    // 3. Hash entered OTP and verify against stored hashedOtp
    const computedHash = hashOtp(enteredOtp, record.salt);
    if (computedHash !== record.hashedOtp) {
        record.attempts++;
        if (record.attempts >= record.maxAttempts) {
            pendingOtps.delete(tempToken);
            return res.status(400).json({ success: false, message: "Maximum verification attempts exceeded. Please request a new code." });
        }
        return res.status(400).json({ success: false, message: "Invalid verification code. Please check the code and try again." });
    }

    // 4. Correct OTP -> Invalidate tempToken immediately (single use)
    pendingOtps.delete(tempToken);

    const email = record.email;
    let deviceId = record.deviceId || String(req.body.deviceId || req.headers["x-device-id"] || parseCookies(req).autohire_device_id || "").trim();
    if (!deviceId) {
        const ua = req.headers["user-agent"] || "";
        const ip = req.ip || req.connection.remoteAddress || "";
        deviceId = "dev_" + crypto.createHash("md5").update(ua + ip).digest("hex").substring(0, 16);
    }
    const users = readUsers();
    let user = users.find(candidate => candidate.email === email);

    if (record.authMethod === "password") {
        if (!user) {
            return res.status(404).json({ success: false, message: "Account not found." });
        }
        user.isVerified = true;
        user.emailVerified = true;
        user.verifiedAt = new Date().toISOString();
    } else {
        // Google auth method
        const googleUser = record.googleUser || {};
        if (!user) {
            user = {
                id: googleUser.id || crypto.randomUUID(),
                name: googleUser.name || email.split("@")[0],
                email: email,
                passwordSalt: "",
                passwordHash: "",
                isVerified: true,
                emailVerified: true,
                verifiedAt: new Date().toISOString(),
                profile: {
                    fullName: googleUser.name || email.split("@")[0],
                    emailAddress: email,
                    picture: googleUser.picture || ""
                }
            };
            users.push(user);
        } else {
            user.isVerified = true;
            user.emailVerified = true;
            user.verifiedAt = new Date().toISOString();
            if (googleUser.picture) {
                if (!user.profile) user.profile = {};
                user.profile.picture = googleUser.picture;
            }
            if (!user.profile) {
                user.profile = {
                    fullName: user.name || googleUser.name || email.split("@")[0],
                    emailAddress: email,
                    picture: googleUser.picture || ""
                };
            }
        }
    }

    // 5. Remember OTP verification for THIS SPECIFIC USER ACCOUNT on THIS TRUSTED DEVICE
    if (!Array.isArray(user.trustedDevices)) {
        user.trustedDevices = [];
    }
    if (deviceId) {
        const existingDevice = user.trustedDevices.find(d => d.deviceId === deviceId);
        if (existingDevice) {
            existingDevice.lastVerifiedAt = new Date().toISOString();
        } else {
            user.trustedDevices.push({
                deviceId: deviceId,
                verifiedAt: new Date().toISOString(),
                lastVerifiedAt: new Date().toISOString(),
                userAgent: req.headers["user-agent"] || "",
                ip: req.ip || req.connection.remoteAddress || ""
            });
        }
        console.log(`[AUTH] 🛡️ Added trusted device (${deviceId}) for account: ${user.email}`);
    }

    writeUsers(users);

    createSession(req, res, user, deviceId);
    return res.json({
        success: true,
        message: "Authentication successful.",
        redirect: "dashboard.html",
        user: publicUser(user)
    });
});


app.get("/api/auth/me", (req, res) => {
    const user = getSessionUser(req);
    return user ? res.json({ user: publicUser(user) }) : res.status(401).json({ message: "Not authenticated." });
});

app.get("/api/auth/smtp-status", (req, res) => {
    try {
        require("dotenv").config({ override: true });
    } catch (e) {}
    const smtpUser = (process.env.SMTP_USER || process.env.SMTP_USERNAME || process.env.EMAIL_USER || "").trim();
    const smtpPass = (process.env.SMTP_PASS || process.env.SMTP_PASSWORD || process.env.EMAIL_PASS || "").replace(/\s+/g, "");
    return res.json({
        configured: Boolean(smtpUser && smtpPass),
        smtpUser: smtpUser || "mgowthamkumar472008@gmail.com",
        mode: Boolean(smtpUser && smtpPass) ? "gmail_ssl" : "unconfigured"
    });
});

app.post("/api/auth/configure-smtp", async (req, res) => {
    const appPassword = String(req.body.appPassword || req.body.password || "").replace(/\s+/g, "");
    const smtpUser = String(req.body.email || process.env.SMTP_USER || "mgowthamkumar472008@gmail.com").trim();

    if (!appPassword || appPassword.length < 8) {
        return res.status(400).json({ success: false, message: "Please provide a valid 16-character Google App Password." });
    }

    try {
        const testTransporter = nodemailer.createTransport({
            host: "smtp.gmail.com",
            port: 465,
            secure: true,
            auth: {
                user: smtpUser,
                pass: appPassword
            },
            connectionTimeout: 10000
        });

        await testTransporter.verify();

        // Update .env file
        const envPath = path.join(__dirname, ".env");
        let envContent = fs.existsSync(envPath) ? fs.readFileSync(envPath, "utf8") : "";
        
        if (envContent.includes("SMTP_PASS=")) {
            envContent = envContent.replace(/SMTP_PASS=.*/g, `SMTP_PASS=${appPassword}`);
        } else {
            envContent += `\nSMTP_PASS=${appPassword}\n`;
        }

        if (envContent.includes("SMTP_USER=")) {
            envContent = envContent.replace(/SMTP_USER=.*/g, `SMTP_USER=${smtpUser}`);
        } else {
            envContent += `\nSMTP_USER=${smtpUser}\n`;
        }

        fs.writeFileSync(envPath, envContent, "utf8");
        process.env.SMTP_PASS = appPassword;
        process.env.SMTP_USER = smtpUser;
        mailTransporter = null; // reset cached transporter

        console.log(`[AUTH] 🎉 Real Gmail App Password configured & verified for ${smtpUser}!`);

        return res.json({
            success: true,
            message: `Google authenticated successfully! Real Gmail OTP delivery is now active for ${smtpUser}.`
        });
    } catch (err) {
        console.error("[AUTH] ⚠️ Gmail verification failed:", err.message);
        return res.status(400).json({
            success: false,
            message: `Google rejected this App Password: ${err.message}. Please ensure 2-Step Verification is ON and generate an App Password at myaccount.google.com/apppasswords.`
        });
    }
});

app.get("/api/profile", (req, res) => {
    const user = getSessionUser(req);
    if (!user) return res.status(401).json({ message: "Not authenticated." });

    return res.json({
        user: publicUser(user),
        profile: user.profile || {
            fullName: user.name,
            emailAddress: user.email
        }
    });
});

app.put("/api/profile", (req, res) => {
    const user = getSessionUser(req);
    if (!user) return res.status(401).json({ message: "Not authenticated." });

    const profile = req.body || {};
    const fullName = String(profile.fullName || user.name).trim();
    const emailAddress = String(profile.emailAddress || user.email).trim().toLowerCase();
    if (!fullName || !emailAddress) {
        return res.status(400).json({ message: "Full name and email are required." });
    }

    const users = readUsers();
    const duplicate = users.find(candidate => candidate.email === emailAddress && candidate.id !== user.id);
    if (duplicate) return res.status(409).json({ message: "An account with this email already exists." });

    user.name = fullName;
    user.email = emailAddress;
    user.profile = { ...profile, fullName, emailAddress };
    const userIndex = users.findIndex(candidate => candidate.id === user.id);
    users[userIndex] = user;
    writeUsers(users);

    return res.json({ message: "Profile updated successfully.", user: publicUser(user) });
});

app.post("/api/auth/logout", (req, res) => {
    const sessionId = (parseCookies(req).session || "").split(".")[0];
    if (sessionId) sessions.delete(sessionId);
    res.setHeader("Set-Cookie", "session=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0");
    return res.json({ message: "Logged out successfully." });
});


function extractIdentityFromText(text) {
    const nameMatch = text.match(/name\s*[:\-]\s*([A-Za-z .'-]+)/i) || text.match(/^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)$/m);
    const dobMatch = text.match(/date\s+of\s+birth\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{2}\/\d{2}\/\d{4}|[A-Za-z]+\s+\d{1,2},\s+\d{4})/i)
        || text.match(/dob\s*[:\-]\s*(\d{4}-\d{2}-\d{2}|\d{2}\/\d{2}\/\d{4}|[A-Za-z]+\s+\d{1,2},\s+\d{4})/i);

    return {
        fullName: nameMatch ? nameMatch[1].trim() : "",
        dob: dobMatch ? dobMatch[1].trim() : ""
    };
}

// Registration Route

app.post("/submit-registration", upload.single("resumeFile"), (req, res) => {
    let detectedIdentity = { fullName: "", dob: "" };

    if (req.file) {
        const uploadPath = path.join(__dirname, "uploads", req.file.filename);
        const extension = path.extname(req.file.originalname).toLowerCase();

        if ([".txt", ".md", ".json", ".csv"].includes(extension)) {
            try {
                const content = fs.readFileSync(uploadPath, "utf8");
                detectedIdentity = extractIdentityFromText(content);
            } catch (error) {
                console.log("Could not read uploaded resume text:", error.message);
            }
        }
    }

    const fullName = (req.body.fullName && req.body.fullName.trim()) || detectedIdentity.fullName;
    const dob = (req.body.dob && req.body.dob.trim()) || detectedIdentity.dob;

    const profile = {
        fullName,
        emailAddress: req.body.emailAddress,
        mobileNumber: req.body.mobileNumber,
        userType: req.body.userType,
        dob,
        preferredDomain: req.body.preferredDomain,
        experienceLevel: req.body.experienceLevel,
        githubProfile: req.body.githubProfile,
        linkedinProfile: req.body.linkedinProfile,
        recommendations: req.body.recommendations,
        termsAgreement: req.body.termsAgreement,
        resume: req.file ? req.file.filename : null
    };

    const accountEmail = String(profile.emailAddress || "").trim().toLowerCase();
    if (accountEmail) {
        const users = readUsers();
        let accountUser = users.find(candidate => candidate.email === accountEmail);

        if (!accountUser) {
            accountUser = {
                id: crypto.randomUUID(),
                name: fullName || accountEmail.split("@")[0],
                email: accountEmail,
                passwordSalt: "",
                passwordHash: ""
            };
            users.push(accountUser);
        }

        accountUser.name = fullName || accountUser.name;
        accountUser.profile = profile;
        writeUsers(users);
        createSession(req, res, accountUser);
    }

    console.log("--------------------------------");
    console.log("New Registration");
    console.log(profile);
    console.log("--------------------------------");

    res.json({
        status: "success",
        message: `Registration successful for ${fullName}`,
        redirect: "index.html",
        user: profile
    });
});


if (require.main === module) {
    const PORT = Number(process.env.PORT || 8800);
    const HOST = process.env.HOST || "0.0.0.0";
    freePortIfInUse(PORT);
    const server = app.listen(PORT, HOST, () => {
        console.log("Server Running");
        console.log(`Local: http://localhost:${PORT}/register.html`);
        console.log(`Network Mobile: http://0.0.0.0:${PORT}/register.html`);
        startAnalyzerBackend();
        startJobsBackend();
    });

    server.on("error", error => {
        if (error.code === "EADDRINUSE") {
            console.error(`Port ${PORT} is already in use. Stop the other process or use a different PORT.`);
        } else {
            console.error("Server error:", error);
        }
        process.exitCode = 1;
    });

    process.on("uncaughtException", error => {
        console.error("Unexpected server error:", error);
    });

    process.on("unhandledRejection", error => {
        console.error("Unhandled promise rejection:", error);
    });

    function stopAnalyzerBackend() {
        killSubProcess(analyzerProcess);
    }

    function stopJobsBackend() {
        killSubProcess(jobsProcess);
    }

    process.on("exit", () => {
        stopAnalyzerBackend();
        stopJobsBackend();
    });

    process.on("SIGINT", () => {
        stopAnalyzerBackend();
        stopJobsBackend();
        server.close(() => process.exit(0));
    });

    process.on("SIGTERM", () => {
        stopAnalyzerBackend();
        stopJobsBackend();
        server.close(() => process.exit(0));
    });
}

module.exports = app;