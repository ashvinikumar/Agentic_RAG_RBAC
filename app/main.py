import asyncio
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agentic_rag import AgenticRAGEngine
from app.audit import AuditLogger
from app.config import settings
from app.ingestion import ChromaIngestionPipeline
from app.rbac import ROLE_TO_TIER, UserContext

app = FastAPI(
    title="Agentic RAG Knowledge System with Hierarchical RBAC",
    version="1.0.0",
    description="LangChain + LlamaIndex + ChromaDB + LLaMA 3 Agentic RAG microservice with RBAC metadata enforcement.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

audit_logger = AuditLogger(settings.audit_log_path)
ingestion_pipeline = ChromaIngestionPipeline()
rag_engine = AgenticRAGEngine(audit_logger=audit_logger)

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    department_scope: Optional[str] = Field(default=None)


class QueryResponse(BaseModel):
    answer: str
    mode: str
    role: str
    clearance_level: int
    expanded_queries: List[str]
    best_similarity: float
    fallback_triggered: bool
    sources: list
    latency_ms: float


def get_user_context(
    x_user_id: str = Header(default="anonymous", alias="X-User-Id"),
    x_user_role: str = Header(default="junior", alias="X-User-Role"),
    x_user_dept: str = Header(default="general", alias="X-User-Department"),
) -> UserContext:
    role = x_user_role.strip().lower()
    if role not in ROLE_TO_TIER:
        raise HTTPException(
            status_code=403,
            detail=f"Invalid X-User-Role '{x_user_role}'. Allowed roles: {list(ROLE_TO_TIER)}",
        )
    return UserContext(user_id=x_user_id, role=role, department=x_user_dept)


@app.get("/health")
async def health_check() -> dict:
    return {
        "status": "healthy",
        "service": settings.app_name,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
    }


@app.post("/api/v1/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    required_role: str = Form(default="junior"),
    department: str = Form(default="general"),
    user: UserContext = Depends(get_user_context),
) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported for ingestion.")
    if required_role.lower() not in ROLE_TO_TIER:
        raise HTTPException(status_code=400, detail=f"Invalid required_role '{required_role}'.")
    if int(ROLE_TO_TIER[required_role.lower()]) > int(user.clearance):
        raise HTTPException(
            status_code=403,
            detail="Cannot ingest a document at a higher clearance tier than your own role.",
        )

    dest = UPLOAD_DIR / Path(file.filename).name
    with open(dest, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    summary = await asyncio.to_thread(
        ingestion_pipeline.ingest_pdf,
        dest,
        required_role.lower(),
        department.lower(),
    )
    audit_logger.log_event(
        event_type="pdf_ingest",
        user_id=user.user_id,
        role=user.role,
        clearance_level=int(user.clearance),
        retrieved_sources=[summary["source"]],
        extra=summary,
    )
    return summary


@app.post("/api/v1/query", response_model=QueryResponse)
async def query_knowledge_base(
    payload: QueryRequest,
    user: UserContext = Depends(get_user_context),
) -> dict:
    result = await asyncio.to_thread(
        rag_engine.answer,
        payload.query,
        user,
        payload.department_scope,
    )
    return result


@app.get("/api/v1/audit")
async def get_audit_trail(
    limit: int = 50,
    user: UserContext = Depends(get_user_context),
) -> dict:
    if user.role != "director":
        raise HTTPException(status_code=403, detail="Audit logs require Director clearance.")
    return {"events": audit_logger.read_recent(limit=min(limit, 200))}
