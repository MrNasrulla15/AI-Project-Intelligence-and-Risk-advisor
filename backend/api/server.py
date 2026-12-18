"""
FastAPI Service Layer for the AI Project Intelligence & Risk Advisor.
Exposes typed REST API endpoints for document ingestion, parallel multi-agent
analysis, deterministic health scoring, documentation export, and grounded Q&A,
while serving the Jinja2 Web Dashboard at `/`.
"""

import os
import json
import logging
import concurrent.futures
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend.config import (
    CHROMA_DIR,
    DOCUMENTS_DIR,
    HISTORY_DIR,
    PROJECT_ROOT as BASE_DIR,
    STATIC_DIR,
    SYNC_STATE_PATH,
    TEMPLATES_DIR,
    get_reports_dir as _get_reports_dir,
)
from backend.ingestion.extractor import extract_text
from backend.ingestion.chunker import chunk_text
from backend.ingestion.validator import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES
from backend.rag.embedder import DocumentEmbedder
from backend.rag.vector_store import ProjectVectorStore
from backend.rag.retriever import DocumentRetriever
from backend.agents.llm_client import BaseLLMClient, get_llm_client
from backend.agents.scope_agent import ScopeExtractionAgent
from backend.agents.risk_agent import RiskDetectionAgent
from backend.agents.blocker_agent import BlockerIdentificationAgent
from backend.agents.doc_agent import DocumentationGenerationAgent
from backend.agents.chat_assistant import ProjectChatAssistant, ChatResponse
from backend.scoring.health_scorer import ProjectHealthScorer, ProjectHealthReport

logger = logging.getLogger("APIServer")

EXPORT_WHITELIST = {
    "markdown": ("project_documentation.md", "text/markdown"),
    "csv": ("risk_register.csv", "text/csv"),
    "actions": ("action_items.csv", "text/csv"),
    "json": ("generated_docs.json", "application/json"),
    "health": ("health_report.json", "application/json"),
}

REPORT_FILENAMES = {
    "health": "health_report.json",
    "scope": "scope_report.json",
    "risk": "risk_report.json",
    "blocker": "blocker_report.json",
    "docs": "generated_docs.json",
}


# =====================================================================
# Request / Response Models
# =====================================================================

class ChatQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language project question")


class FileIngestResult(BaseModel):
    filename: str
    status: str
    characters_extracted: int = 0
    chunks_indexed: int = 0
    detail: str = ""


class BatchIngestResponse(BaseModel):
    processed: List[FileIngestResult]
    total_database_chunks: int
    reports_stale: bool = False


# =====================================================================
# Helpers
# =====================================================================

def _set_reports_stale(stale: bool) -> None:
    """Persists whether indexed documents have changed since the last analysis run."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    SYNC_STATE_PATH.write_text(
        json.dumps({"reports_stale": bool(stale)}),
        encoding="utf-8",
    )


def _is_reports_stale() -> bool:
    """Returns True if documents changed after the latest cached health report."""
    reports_dir = _get_reports_dir()
    health_path = reports_dir / REPORT_FILENAMES["health"]
    if not health_path.is_file():
        return False
    if not SYNC_STATE_PATH.is_file():
        return False
    try:
        state = json.loads(SYNC_STATE_PATH.read_text(encoding="utf-8"))
        if not bool(state.get("reports_stale", False)):
            return False
        # CLI `analyze-all` refreshes health_report.json directly; clear staleness if report is newer
        if health_path.stat().st_mtime > SYNC_STATE_PATH.stat().st_mtime:
            return False
        return True
    except Exception:
        return False


def _wipe_cached_reports() -> int:
    """Removes cached JSON, Markdown, and CSV intelligence artifacts cleanly."""
    removed = 0
    reports_dir = _get_reports_dir()
    for fname in set(REPORT_FILENAMES.values()) | {name for name, _ in EXPORT_WHITELIST.values()}:
        target = reports_dir / fname
        if target.is_file():
            target.unlink(missing_ok=True)
            removed += 1
    return removed


def _resolve_safe_document_path(filename: str) -> Path:
    """Validates a document filename against path-traversal and allowed extensions."""
    if (
        not filename
        or Path(filename).name != filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
    ):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported document type.")

    docs_root = DOCUMENTS_DIR.resolve()
    target_path = (docs_root / filename).resolve()
    if target_path.parent != docs_root:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    return target_path


def _index_saved_document(
    dest_path: Path,
    source_name: str,
    embedder: DocumentEmbedder,
    vector_store: ProjectVectorStore,
) -> tuple[int, int, int]:
    """Extracts, chunks, embeds, and cleanly replaces chunks for a document."""
    text = extract_text(str(dest_path))
    chunks = chunk_text(text=text, source_file=source_name, chunk_size=500, chunk_overlap=50)
    embeddings = embedder.embed_chunks([c["text"] for c in chunks])
    replaced = vector_store.delete_by_source(source_name)
    added = vector_store.add_chunks(chunks=chunks, embeddings=embeddings)
    return len(text), replaced, added

def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    """Reads a JSON artifact safely, returning None if absent or unreadable."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Failed reading report '{path.name}': {exc}")
        return None


def _get_llm(request: Request) -> BaseLLMClient:
    """Retrieves or lazily initializes the provider-agnostic LLM client."""
    client = getattr(request.app.state, "llm_client", None)
    if client is None:
        client = get_llm_client()
        request.app.state.llm_client = client
    return client


def _get_chat_assistant(request: Request) -> ProjectChatAssistant:
    """Retrieves or initializes the shared conversational assistant."""
    assistant = getattr(request.app.state, "chat_assistant", None)
    if assistant is None:
        assistant = ProjectChatAssistant(
            retriever=request.app.state.retriever,
            llm_client=_get_llm(request),
            reports_dir=str(_get_reports_dir()),
        )
        request.app.state.chat_assistant = assistant
    return assistant


# =====================================================================
# FastAPI Application & Startup Lifespan
# =====================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads heavy embedding weights and persistent ChromaDB once at boot."""
    logger.info("Initializing RAG pipeline and vector store for FastAPI server...")
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    reports_dir = _get_reports_dir()

    embedder = DocumentEmbedder()
    vector_store = ProjectVectorStore(persist_dir=str(CHROMA_DIR))
    retriever = DocumentRetriever(embedder=embedder, vector_store=vector_store)

    app.state.embedder = embedder
    app.state.vector_store = vector_store
    app.state.retriever = retriever
    app.state.reports_dir = reports_dir

    try:
        llm_client = get_llm_client()
        app.state.llm_client = llm_client
        app.state.chat_assistant = ProjectChatAssistant(
            retriever=retriever,
            llm_client=llm_client,
            reports_dir=str(reports_dir),
        )
    except Exception as exc:
        logger.warning(f"LLM client deferred (will initialize on demand): {exc}")
        app.state.llm_client = None
        app.state.chat_assistant = None

    logger.info("FastAPI Intelligence Server ready.")
    yield


app = FastAPI(
    title="AI Project Intelligence & Risk Advisor",
    description="Multi-agent RAG platform for project scope extraction, risk forecasting, health scoring, documentation generation, and grounded Q&A.",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# =====================================================================
# UI & Status Routes
# =====================================================================

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_dashboard(request: Request):
    """Renders the executive Project Insights & Risk Summary Web Dashboard."""
    return templates.TemplateResponse(request=request, name="dashboard.html", context={})


@app.get("/api/status")
def get_status(request: Request) -> Dict[str, Any]:
    """Returns project document readiness and report availability without exposing internal plumbing."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    reports_dir = _get_reports_dir()
    doc_files = sorted(
        (
            f
            for f in DOCUMENTS_DIR.iterdir()
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )
    documents_meta = [
        {
            "name": f.name,
            "extension": f.suffix.lstrip(".").upper(),
            "size_kb": round(f.stat().st_size / 1024.0, 1),
            "can_revert": (HISTORY_DIR / f.name).is_file(),
        }
        for f in doc_files
    ]
    available_reports = {
        key: (reports_dir / fname).is_file()
        for key, fname in REPORT_FILENAMES.items()
    }

    report_mtimes = [
        (reports_dir / fname).stat().st_mtime
        for fname in REPORT_FILENAMES.values()
        if (reports_dir / fname).is_file()
    ]
    last_analyzed = (
        datetime.fromtimestamp(max(report_mtimes)).strftime("%b %d, %Y • %I:%M %p")
        if report_mtimes
        else None
    )

    return {
        "is_ready": request.app.state.vector_store.count() > 0,
        "document_count": len(documents_meta),
        "documents": documents_meta,
        "available_reports": available_reports,
        "last_analyzed": last_analyzed,
        "reports_stale": _is_reports_stale(),
    }


@app.get("/api/dashboard")
def get_dashboard_data(request: Request) -> Dict[str, Any]:
    """Returns consolidated intelligence reports and status for UI hydration."""
    reports_dir = _get_reports_dir()
    payload: Dict[str, Any] = {
        key: _read_json_if_exists(reports_dir / fname)
        for key, fname in REPORT_FILENAMES.items()
    }
    payload["status"] = get_status(request)
    return payload


# =====================================================================
# Ingestion & Vector Store Routes
# =====================================================================

@app.post("/api/ingest", response_model=BatchIngestResponse)
def ingest_documents(request: Request, files: List[UploadFile] = File(...)):
    """Validates, saves, extracts, chunks, embeds, and indexes uploaded documents."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    embedder: DocumentEmbedder = request.app.state.embedder
    vector_store: ProjectVectorStore = request.app.state.vector_store

    results: List[FileIngestResult] = []

    for upload in files:
        safe_name = Path(upload.filename or "").name
        if not safe_name:
            results.append(FileIngestResult(filename="unknown", status="error", detail="Empty filename."))
            continue

        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            results.append(
                FileIngestResult(
                    filename=safe_name,
                    status="error",
                    detail=f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
                )
            )
            continue

        raw_bytes = upload.file.read(MAX_FILE_SIZE_BYTES + 1)
        if not raw_bytes:
            results.append(FileIngestResult(filename=safe_name, status="error", detail="Uploaded file is empty (0 bytes)."))
            continue
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
            results.append(
                FileIngestResult(
                    filename=safe_name,
                    status="error",
                    detail=f"File exceeds {max_mb} MB upload size limit.",
                )
            )
            continue

        dest_path = DOCUMENTS_DIR / safe_name
        previous_bytes = dest_path.read_bytes() if dest_path.is_file() else None
        dest_path.write_bytes(raw_bytes)

        try:
            char_len, replaced, added = _index_saved_document(
                dest_path=dest_path,
                source_name=safe_name,
                embedder=embedder,
                vector_store=vector_store,
            )
            if previous_bytes is not None:
                HISTORY_DIR.mkdir(parents=True, exist_ok=True)
                (HISTORY_DIR / safe_name).write_bytes(previous_bytes)
            detail = (
                f"Indexed cleanly (replaced {replaced} existing chunks)."
                if replaced > 0
                else "Indexed successfully."
            )
            results.append(
                FileIngestResult(
                    filename=safe_name,
                    status="indexed",
                    characters_extracted=char_len,
                    chunks_indexed=added,
                    detail=detail,
                )
            )
        except Exception as exc:
            if previous_bytes is not None:
                dest_path.write_bytes(previous_bytes)
            else:
                dest_path.unlink(missing_ok=True)
            results.append(FileIngestResult(filename=safe_name, status="error", detail=str(exc)))

    if any(r.status == "indexed" for r in results):
        if getattr(request.app.state, "chat_assistant", None) is not None:
            request.app.state.chat_assistant.clear_history()
        _set_reports_stale(True)

    return BatchIngestResponse(
        processed=results,
        total_database_chunks=vector_store.count(),
        reports_stale=_is_reports_stale(),
    )


@app.post("/api/documents/{filename}/revert")
def revert_document(request: Request, filename: str) -> Dict[str, Any]:
    """Restores the immediately prior version of an incrementally overwritten document."""
    target_path = _resolve_safe_document_path(filename)
    backup_path = HISTORY_DIR / filename
    if not backup_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"No previous version snapshot available to revert '{filename}'.",
        )

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(backup_path.read_bytes())

    embedder: DocumentEmbedder = request.app.state.embedder
    vector_store: ProjectVectorStore = request.app.state.vector_store
    _, replaced, added = _index_saved_document(
        dest_path=target_path,
        source_name=filename,
        embedder=embedder,
        vector_store=vector_store,
    )
    backup_path.unlink(missing_ok=True)
    if getattr(request.app.state, "chat_assistant", None) is not None:
        request.app.state.chat_assistant.clear_history()
    _set_reports_stale(True)

    return {
        "status": "reverted",
        "filename": filename,
        "chunks_replaced": replaced,
        "chunks_indexed": added,
        "total_database_chunks": vector_store.count(),
        "reports_stale": _is_reports_stale(),
    }


@app.delete("/api/documents/{filename}")
def delete_document(request: Request, filename: str) -> Dict[str, Any]:
    """Safely removes an uploaded project document from disk, ChromaDB, and chat history."""
    target_path = _resolve_safe_document_path(filename)

    file_existed = target_path.is_file()
    chunks_removed = request.app.state.vector_store.delete_by_source(filename)
    if not file_existed and chunks_removed == 0:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")

    target_path.unlink(missing_ok=True)
    (HISTORY_DIR / filename).unlink(missing_ok=True)
    if getattr(request.app.state, "chat_assistant", None) is not None:
        request.app.state.chat_assistant.clear_history()

    remaining_docs = [
        f for f in DOCUMENTS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
    ] if DOCUMENTS_DIR.is_dir() else []

    if not remaining_docs and request.app.state.vector_store.count() == 0:
        _wipe_cached_reports()
        _set_reports_stale(False)
    else:
        _set_reports_stale(True)

    return {
        "status": "deleted",
        "filename": filename,
        "chunks_removed": chunks_removed,
        "remaining_documents": len(remaining_docs),
        "reports_stale": _is_reports_stale(),
    }


@app.post("/api/clear")
def clear_knowledge_base(request: Request, full_reset: bool = False) -> Dict[str, Any]:
    """Clears ChromaDB and chat memory; when full_reset=true also wipes uploaded docs & cached reports."""
    request.app.state.vector_store.clear()
    if getattr(request.app.state, "chat_assistant", None) is not None:
        request.app.state.chat_assistant.clear_history()

    files_removed = 0
    reports_removed = 0
    if full_reset:
        if DOCUMENTS_DIR.is_dir():
            for doc in DOCUMENTS_DIR.iterdir():
                if doc.is_file() and doc.suffix.lower() in ALLOWED_EXTENSIONS:
                    doc.unlink(missing_ok=True)
                    files_removed += 1
        if HISTORY_DIR.is_dir():
            for snap in HISTORY_DIR.iterdir():
                if snap.is_file():
                    snap.unlink(missing_ok=True)
        reports_removed = _wipe_cached_reports()
        _set_reports_stale(False)

    return {
        "status": "cleared",
        "total_chunks": 0,
        "files_removed": files_removed,
        "reports_removed": reports_removed,
    }


# =====================================================================
# Multi-Agent Analysis, Documentation & Health Scoring Routes
# =====================================================================

@app.post("/api/analyze")
def run_full_analysis(request: Request) -> Dict[str, Any]:
    """Executes Scope, Risk, and Blocker agents in parallel, then computes Project Health Score."""
    if request.app.state.vector_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Upload and ingest project documents first.",
        )

    retriever: DocumentRetriever = request.app.state.retriever
    llm_client = _get_llm(request)
    reports_dir = str(_get_reports_dir())

    scope_agent = ScopeExtractionAgent(retriever=retriever, llm_client=llm_client, reports_dir=reports_dir)
    risk_agent = RiskDetectionAgent(retriever=retriever, llm_client=llm_client, reports_dir=reports_dir)
    blocker_agent = BlockerIdentificationAgent(retriever=retriever, llm_client=llm_client, reports_dir=reports_dir)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            f_scope = executor.submit(scope_agent.extract_scope, print_to_terminal=False)
            f_risk = executor.submit(risk_agent.detect_risks, print_to_terminal=False)
            f_blocker = executor.submit(blocker_agent.identify_blockers, print_to_terminal=False)

            scope_report = f_scope.result()
            risk_report = f_risk.result()
            blocker_report = f_blocker.result()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Analysis service temporarily unavailable: {exc}",
        ) from exc

    scorer = ProjectHealthScorer(reports_dir=reports_dir)
    health_report = scorer.score_from_models(
        scope=scope_report,
        risk_report=risk_report,
        blocker_report=blocker_report,
        print_to_terminal=False,
    )

    doc_agent = DocumentationGenerationAgent(
        retriever=retriever,
        llm_client=llm_client,
        reports_dir=reports_dir,
    )
    try:
        doc_report = doc_agent.generate_docs(print_to_terminal=False)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Documentation synthesis service temporarily unavailable: {exc}",
        ) from exc

    if getattr(request.app.state, "chat_assistant", None) is not None:
        request.app.state.chat_assistant.clear_history()
    _set_reports_stale(False)

    return {
        "scope": scope_report.model_dump(),
        "risk": risk_report.model_dump(),
        "blocker": blocker_report.model_dump(),
        "health": health_report.model_dump(),
        "docs": doc_report.model_dump(),
    }


@app.post("/api/generate-docs")
def generate_documentation(request: Request) -> Dict[str, Any]:
    """Synthesizes Agile User Stories, Risk Register, and Action Items."""
    if request.app.state.vector_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Upload and ingest project documents first.",
        )

    doc_agent = DocumentationGenerationAgent(
        retriever=request.app.state.retriever,
        llm_client=_get_llm(request),
        reports_dir=str(_get_reports_dir()),
    )
    try:
        report = doc_agent.generate_docs(print_to_terminal=False)
        return report.model_dump()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Documentation synthesis service temporarily unavailable: {exc}",
        ) from exc


@app.post("/api/health-score", response_model=ProjectHealthReport)
def recompute_health_score() -> ProjectHealthReport:
    """Deterministically recomputes the 0-100 health scorecard from existing JSON reports."""
    scorer = ProjectHealthScorer(reports_dir=str(_get_reports_dir()))
    try:
        return scorer.compute_health_score(print_to_terminal=False)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/export/{artifact}")
def export_artifact(artifact: str):
    """Downloads generated documentation or risk register artifacts cleanly."""
    entry = EXPORT_WHITELIST.get(artifact.lower())
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown export key '{artifact}'. Valid keys: {list(EXPORT_WHITELIST.keys())}",
        )

    filename, media_type = entry
    file_path = _get_reports_dir() / filename
    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Artifact '{filename}' has not been generated yet.",
        )

    return FileResponse(path=str(file_path), filename=filename, media_type=media_type)


# =====================================================================
# Conversational Assistant Routes
# =====================================================================

@app.post("/api/chat", response_model=ChatResponse)
def ask_assistant(request: Request, payload: ChatQueryRequest) -> ChatResponse:
    """Answers a natural-language project question grounded in uploaded docs and reports."""
    assistant = _get_chat_assistant(request)
    try:
        return assistant.ask(payload.question, print_to_terminal=False)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Assistant temporarily unavailable (check API/network): {exc}",
        ) from exc


@app.post("/api/chat/clear")
def clear_chat_history(request: Request) -> Dict[str, str]:
    """Resets the conversational assistant sliding-window memory."""
    if getattr(request.app.state, "chat_assistant", None) is not None:
        request.app.state.chat_assistant.clear_history()
    return {"status": "chat_history_cleared"}
