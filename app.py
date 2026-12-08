from contextlib import asynccontextmanager
import logging
import os
import anyio
import uvicorn
from typing import Optional
from fastapi import FastAPI, Form, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import re

from resume_profile_utils import resolve_profile_identity, parse_and_embed_resume
from context_resume_parser.document_extractor import extract_text_and_tables_from_bytes
from autohire_chroma import (
    COLLECTION_RESUMES_BGE,
    get_active_vector_backend,
    get_chroma_health,
    index_resume_chunks_to_chroma,
    retrieve_rag_context,
)
from autohire_embeddings import (
    BGE_DIMENSION,
    BGE_MODEL_NAME,
    MINILM_DIMENSION,
    MINILM_MODEL_NAME,
    SharedMiniLMEmbeddings,
    get_bge_model,
    get_embedding_readiness,
    get_minilm_model,
)

logger = logging.getLogger("autohire.app")


@asynccontextmanager
async def lifespan(application: FastAPI):
    preload = os.getenv("AUTOHIRE_PRELOAD_MODEL", "false").lower() in {"1", "true", "yes"}
    if preload:
        backend = get_active_vector_backend()
        try:
            if backend == "bge":
                await anyio.to_thread.run_sync(get_bge_model)
            else:
                await anyio.to_thread.run_sync(get_minilm_model)
        except Exception as exc:
            logger.error("App startup model warmup error: %s", exc)
    yield


app = FastAPI(title="RAG Candidate Management System", lifespan=lifespan)

# Enable CORS for frontend interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def home():
    return {
        "status": "success",
        "message": "Backend is running successfully!",
        "platform": os.getenv("AUTOHIRE_PLATFORM", "Render")
    }


@app.get("/health")
async def health():
    backend = get_active_vector_backend()
    readiness = get_embedding_readiness()
    chroma = get_chroma_health()
    return {
        "status": "healthy",
        "active_vector_backend": backend,
        "embedding_model": BGE_MODEL_NAME if backend == "bge" else MINILM_MODEL_NAME,
        "embedding_dimension": BGE_DIMENSION if backend == "bge" else MINILM_DIMENSION,
        "readiness": readiness,
        "chroma": chroma,
    }


# ---------------------------------------------------------
# STEP 1: Lazy Rollback FAISS Storage & Shared Chunker
# ---------------------------------------------------------
initial_profiles = [
    "Candidate System Initialized. System supports profile retrieval for jobs, internships, and hackathons."
]

_legacy_vector_db = None


def _get_legacy_faiss():
    """Lazy MiniLM FAISS fallback store kept strictly for rollback compatibility."""
    global _legacy_vector_db
    if _legacy_vector_db is None:
        from langchain_community.vectorstores import FAISS
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
        initial_docs = text_splitter.create_documents(initial_profiles)
        _legacy_vector_db = FAISS.from_documents(initial_docs, SharedMiniLMEmbeddings())
    return _legacy_vector_db


# ---------------------------------------------------------
# STEP 2: Data Models
# ---------------------------------------------------------
class RAGQueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3
    min_similarity: Optional[float] = None


# ---------------------------------------------------------
# STEP 2.5: Resume Auto-fill & Document Chunking / Embedding
# ---------------------------------------------------------
@app.post("/api/resume/parse-autofill")
@app.post("/api/rag/resume-autofill")
async def app_parse_autofill_resume(
    resumeFile: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form("")
):
    target = resumeFile or file
    text = (resume_text or "").strip()
    filename = "resume.pdf"
    content_bytes: Optional[bytes] = None
    if target:
        filename = target.filename or "resume.pdf"
        try:
            content_bytes = await target.read()
        except Exception as e:
            print("[APP PARSE ERROR]:", e)

    return await anyio.to_thread.run_sync(
        lambda: parse_and_embed_resume(text, filename=filename, file_bytes=content_bytes)
    )


# ---------------------------------------------------------
# STEP 3: API Endpoint - Submit & Index Registration Data
# ---------------------------------------------------------
@app.post("/submit-registration")
@app.post("/api/auth/register")
async def submit_registration(
    fullName: str = Form(...),
    emailAddress: str = Form(...),
    mobileNumber: str = Form(...),
    userType: str = Form(...),
    dob: str = Form(...),
    location: Optional[str] = Form(""),
    password: Optional[str] = Form(""),
    preferredDomain: str = Form("Not Specified"),
    experienceLevel: str = Form("Not Specified"),
    skills: Optional[str] = Form(""),
    githubProfile: str = Form("Not Provided"),
    linkedinProfile: str = Form("Not Provided"),
    certificationDetails: Optional[str] = Form(""),
    leetcodeProfile: Optional[str] = Form(""),
    resumeFile: Optional[UploadFile] = File(None)
):
    try:
        # 1. Read file info if provided
        resume_info = "No resume uploaded."
        detected_name = ""
        detected_dob = ""
        resume_text = ""

        if resumeFile:
            resume_info = f"Uploaded resume file named '{resumeFile.filename}'"
            contents = await resumeFile.read()
            resume_text, _ = await anyio.to_thread.run_sync(
                lambda: extract_text_and_tables_from_bytes(contents, filename=resumeFile.filename or "resume.pdf")
            )

        resolved_full_name, resolved_dob = resolve_profile_identity(resume_text, fullName, dob)
        detected_name = resolved_full_name
        detected_dob = resolved_dob

        # 2. Format user profile into structured text for vector embedding
        profile_text = (
            f"REGISTERED USER PROFILE:\n"
            f"Full Name: {resolved_full_name}\n"
            f"Email Address: {emailAddress}\n"
            f"Mobile Number: {mobileNumber}\n"
            f"User Type/Role: {userType}\n"
            f"Date of Birth: {resolved_dob}\n"
            f"Preferred Domain: {preferredDomain}\n"
            f"Experience Level: {experienceLevel}\n"
            f"GitHub Profile: {githubProfile}\n"
            f"LinkedIn Profile: {linkedinProfile}\n"
            f"Resume Status: {resume_info}\n"
        )

        # 3. Split profile text into non-secret searchable vector chunks
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        doc = Document(
            page_content=profile_text,
            metadata={
                "email": emailAddress,
                "name": fullName,
                "role": userType,
                "domain": preferredDomain
            }
        )
        
        chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30).split_documents([doc])

        # 4. Ingest searchable non-secret chunks into persistent ChromaDB (off event loop)
        chunk_dicts = [
            {"chunk_id": f"profile_chunk_{idx}", "content": ch.page_content}
            for idx, ch in enumerate(chunks)
            if ch.page_content.strip()
        ]
        index_stats = await anyio.to_thread.run_sync(
            lambda: index_resume_chunks_to_chroma(
                chunk_dicts,
                candidate_name=resolved_full_name,
                email=emailAddress,
                domain=preferredDomain,
                skills=[s.strip() for s in (skills or "").split(",") if s.strip()],
                filename="registration_profile",
            )
        )
        print(f"[RAG INDEXED] Added profile to {index_stats.get('collection')} for: {fullName} ({emailAddress})")

        # 5. Persist to users.json with permanent password
        try:
            import json
            from pathlib import Path
            import secrets
            import hashlib
            users_file = Path(__file__).resolve().parent / "users.json"
            users = []
            if users_file.exists():
                with open(users_file, "r", encoding="utf-8") as f:
                    users = json.load(f)
            
            clean_email = emailAddress.strip().lower()
            idx = next((i for i, u in enumerate(users) if (u.get("email") or "").lower() == clean_email), -1)
            
            salt = secrets.token_hex(16)
            p_hash = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=16384, r=8, p=1, dklen=64).hex() if password else ""
            
            user_entry = {
                "id": users[idx].get("id") if idx >= 0 else secrets.token_hex(16),
                "name": resolved_full_name,
                "email": clean_email,
                "passwordSalt": salt,
                "passwordHash": p_hash,
                "password": password,
                "profile": {
                    "fullName": resolved_full_name,
                    "emailAddress": clean_email,
                    "mobileNumber": mobileNumber,
                    "dob": resolved_dob,
                    "location": location or "",
                    "userType": userType,
                    "preferredDomain": preferredDomain,
                    "experienceLevel": experienceLevel,
                    "skills": skills or "",
                    "githubProfile": githubProfile,
                    "linkedinProfile": linkedinProfile,
                    "certificationDetails": certificationDetails or "",
                    "leetcodeProfile": leetcodeProfile or ""
                }
            }
            if idx >= 0:
                users[idx].update(user_entry)
            else:
                users.insert(0, user_entry)
            with open(users_file, "w", encoding="utf-8") as f:
                json.dump(users, f, indent=2)
        except Exception as file_err:
            print("[USER SAVE WARNING]:", file_err)

        return {
            "status": "success",
            "message": f"Account for {resolved_full_name} created and indexed into RAG memory successfully!",
            "user": {
                "fullName": resolved_full_name,
                "emailAddress": emailAddress,
                "userType": userType,
                "preferredDomain": preferredDomain,
                "experienceLevel": experienceLevel,
                "dob": resolved_dob
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process registration: {str(e)}")


# ---------------------------------------------------------
# STEP 4: API Endpoint - RAG Retrieval & Prompt Augmentation
# ---------------------------------------------------------
@app.post("/api/rag/query")
async def query_rag_system(request: RAGQueryRequest):
    """
    Retrieves matching registered candidate profiles and RAG knowledge from persistent ChromaDB.
    """
    try:
        query = (request.query or "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty.")

        top_k = max(1, min(20, int(request.top_k or 3)))
        resume_res = await anyio.to_thread.run_sync(
            lambda: retrieve_rag_context(
                query=query,
                collection_key="resumes",
                top_k=top_k,
                min_similarity=request.min_similarity,
            )
        )
        rag_res = await anyio.to_thread.run_sync(
            lambda: retrieve_rag_context(
                query=query,
                collection_key="rag",
                top_k=top_k,
                min_similarity=request.min_similarity,
            )
        )
        combined = sorted(
            resume_res["matches"] + rag_res["matches"],
            key=lambda m: m["similarity"],
            reverse=True,
        )[:top_k]

        retrieved_contexts = [m["text"] for m in combined]
        context_block = "\n---\n".join(retrieved_contexts)

        augmented_prompt = (
            f"System Prompt: You are an AI Career Assistant. Use the following candidate database "
            f"context to answer the user request accurately.\n\n"
            f"--- RETRIEVED CANDIDATE CONTEXT ---\n"
            f"{context_block}\n\n"
            f"--- USER QUESTION ---\n"
            f"{query}\n\n"
            f"--- RESPONSE ---"
        )

        return {
            "query": query,
            "match_count": len(retrieved_contexts),
            "retrieved_context": retrieved_contexts,
            "augmented_prompt": augmented_prompt,
            "backend": resume_res["backend"],
            "embedding_model": resume_res["embedding_model"],
            "embedding_dimension": resume_res["embedding_dimension"],
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {str(e)}")


# ---------------------------------------------------------
# STEP 6: Execution Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    bind_host = os.getenv("HOST") or ("0.0.0.0" if (os.getenv("RENDER") or os.getenv("PORT")) else "127.0.0.1")
    is_render = bool(os.getenv("RENDER"))
    uvicorn.run(
        "app:app",
        host=bind_host,
        port=int(os.getenv("PORT", "5502")),
        root_path="/",
        reload=not is_render,
    )