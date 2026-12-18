<div align="center">

<img src="frontend/static/projectmind-logo.png" alt="ProjectMind — AI Project Intelligence & Risk Advisor" width="320" />

### AI Project Intelligence & Risk Advisor

**Turn scattered project documents into grounded executive intelligence, deterministic health scores, automated delivery documentation, and citation-verified RAG Q&A.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.166-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_RAG-FF6F00)
![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-2563EB)
![Tests](https://img.shields.io/badge/E2E_Tests-11%2F11_Passing-10B981)
![License](https://img.shields.io/badge/License-MIT-0F172A)

</div>

---

## Live Platform Walkthrough

<div align="center">
  <img src="docs/demo.gif" alt="ProjectMind Interactive Dashboard Walkthrough" width="100%" />
</div>

<details>
<summary><strong>View Full-Resolution Dashboard Screenshots (8 Views)</strong></summary>

| Executive Overview & 4-Axis Radar | Upload Documents & Library |
| :---: | :---: |
| <img src="docs/screenshots/01_overview.png" width="460" alt="Overview Dashboard" /> | <img src="docs/screenshots/02_upload_library.png" width="460" alt="Upload Documents & Library" /> |

| Incremental Update & Chunk Replacement | Scope & Deliverables Agent |
| :---: | :---: |
| <img src="docs/screenshots/03_incremental_update.png" width="460" alt="Incremental Update" /> | <img src="docs/screenshots/04_scope.png" width="460" alt="Scope & Deliverables" /> |

| Risks & Delivery Forecasts | Blockers & Action Items |
| :---: | :---: |
| <img src="docs/screenshots/05_risks.png" width="460" alt="Risks & Forecasts" /> | <img src="docs/screenshots/06_blockers.png" width="460" alt="Blockers & Actions" /> |

| Generated Documentation & Exports | Floating Ask AI (Grounded RAG Chat) |
| :---: | :---: |
| <img src="docs/screenshots/07_generated_docs.png" width="460" alt="Generated Documents" /> | <img src="docs/screenshots/08_ask_ai.png" width="460" alt="Floating Ask AI Chatbot" /> |

</details>

---

## Executive Overview

Software engineering teams routinely scatter critical delivery signals across **project proposals (`.pdf`)**, **sprint reports (`.docx`)**, **meeting transcripts (`.txt`)**, and **task backlogs (`.csv`)**. Manually stitching those artifacts together to spot slippage, unresolved blockers, or missing documentation slows delivery and hides risk until deadlines slip.

**ProjectMind** solves this with a production-structured **Multi-Agent Retrieval-Augmented Generation (RAG)** platform:
- **Zero-Hallucination Grounding:** Every extracted risk, blocker, user story, and chat answer is retrieved from indexed ChromaDB chunks (`all-MiniLM-L6-v2`, `384-dim`) above a strict relevance floor (`0.25` cosine similarity) and filtered against verified source citations.
- **Deterministic + Auditable Health Scoring:** Combines LLM intelligence extraction with a pure rule-based **0–100 Health Scoring Engine** across *Scope Clarity (30 pts)*, *Timeline & Risk Exposure (40 pts)*, and *Blocker & Impediment Load (30 pts)*.
- **Dynamic Incremental Updates & Safe Rollback:** Supports adding/replacing individual sprint reports in place (clean `delete_by_source` chunk replacement), automatically re-running multi-agent analysis, persisting stale-state indicators, and rolling back overwritten files via **`↩ Revert`** snapshots.

---

## System Architecture

```mermaid
flowchart LR
    U["Uploaded Artifacts<br/>(.pdf, .docx, .csv, .txt)"] --> V["Validator & Extractor<br/>Magic Bytes + 20 MB Cap<br/>PyMuPDF / python-docx / pandas"]
    V --> C["Overlapping Chunker<br/>500 chars | 50 overlap"]
    C --> E["Local Embeddings<br/>all-MiniLM-L6-v2 (384-dim)"]
    E --> DB[("Persistent ChromaDB<br/>Cosine Similarity + Source Metadata")]

    DB --> R["DocumentRetriever<br/>Multi-Source Balanced Retrieval<br/>(threshold >= 0.25)"]

    subgraph MA ["Parallel Multi-Agent Suite (ThreadPoolExecutor)"]
        S["ScopeExtractionAgent"]
        RK["RiskDetectionAgent"]
        B["BlockerIdentificationAgent"]
    end

    R --> S & RK & B
    S & RK & B --> HS["ProjectHealthScorer<br/>Deterministic 0-100 Scoring Model"]
    S & RK & B & R --> DG["DocumentationGenerationAgent<br/>User Stories | Risk Register | Actions"]

    DB --> QA["ProjectChatAssistant<br/>Bounded 5-Turn Memory + Citation Whitelist<br/>+ OOD Abstention Gate"]
    HS & DG & QA --> API["FastAPI REST API & Jinja2 Dashboard<br/>(http://127.0.0.1:8000)"]
```

---

## Core Engineering & Security Highlights

| Area | Implementation | Why It Matters |
| :--- | :--- | :--- |
| **RAG Grounding & Traceability** | Multi-source balanced retrieval in `BaseProjectAgent`, `0.25` relevance floor, `_verify_citations()` source whitelist, and automatic abstention (`is_grounded=false`) when evidence is insufficient | Prevents unretrieved or fabricated citations and eliminates blind LLM guessing on out-of-domain queries |
| **Parallel Multi-Agent Orchestration** | Runs Scope, Risk, and Blocker agents concurrently via `ThreadPoolExecutor(max_workers=3)`, then synthesizes User Stories, Risk Register, Action Items, and deterministic Health Scoreframes | Cuts full-suite latency significantly while validating every output strictly via **Pydantic v2** schemas |
| **Resilient LLM Adapter Layer** | `BaseLLMClient` ABC with `GeminiClient` (Google Gemini REST + `x-goog-api-key` header auth, persistent `httpx.Client` connection pooling, `300s` cooldown circuit-breaker failover) and `OpenAICompatibleClient` | Keeps provider swaps trivial and recovers automatically from `429`/`503` upstream capacity spikes without leaking API keys in URLs |
| **Incremental Sync & Rollback** | Per-source ChromaDB chunk replacement (`delete_by_source` before `add_chunks`), pre-overwrite version backups in `data/.history/`, `POST /api/documents/{filename}/revert`, and persistent `reports_stale` sync state | Allows teams to drop updated sprint docs into an active workspace, auto-refresh health scores, and safely delete or revert mistakes |
| **Security & Input Guardrails** | Path traversal protection (`_resolve_safe_document_path`), `20 MB` per-file cap, magic-byte header verification (`%PDF-`, `PK` ZIP/DOCX, UTF-8/latin-1 binary rejection), export whitelisting, and prompt-injection isolation rules | Blocks spoofed executables, directory escapes, and untrusted prompt overrides inside uploaded files |

---

## Project Structure

```text
ai-risk-advisor/
├── main.py                              # Unified CLI entry point (ingest, analyze, chat, serve)
├── requirements.txt                     # Pinned Python dependencies
├── LICENSE                              # MIT License
├── .env                                 # Local environment configuration (gitignored)
├── backend/
│   ├── config.py                        # Centralized path & environment resolution
│   ├── ingestion/
│   │   ├── validator.py                 # Extension, 20 MB size, and magic-byte validation
│   │   ├── extractor.py                 # PyMuPDF, python-docx, pandas CSV, UTF-8/latin-1 text extractors
│   │   └── chunker.py                   # Sliding-window text chunking (500 chars / 50 overlap)
│   ├── rag/
│   │   ├── embedder.py                  # Local SentenceTransformer wrapper (all-MiniLM-L6-v2)
│   │   ├── vector_store.py              # Persistent ChromaDB wrapper with source filtering & listing
│   │   └── retriever.py                 # Cosine threshold filtering & citation formatting
│   ├── agents/
│   │   ├── llm_client.py                # BaseLLMClient ABC, GeminiClient, OpenAICompatibleClient
│   │   ├── base_agent.py                # Shared RAG retrieval & Pydantic/citation validation base class
│   │   ├── scope_agent.py               # Scope, objectives, milestones, deliverables & team extraction
│   │   ├── risk_agent.py                # Risk identification & latest-sprint delivery forecasting
│   │   ├── blocker_agent.py             # Blocker lifecycle tracking (Active/Triaged/Resolved), ADRs & actions
│   │   ├── doc_agent.py                 # User Stories, Risk Register, Action Items + MD/CSV exporters
│   │   └── chat_assistant.py            # Multi-turn Ask AI assistant with OOD gate & citation whitelist
│   ├── scoring/
│   │   └── health_scorer.py             # Deterministic 0-100 health scorecard engine (30/40/30 weights)
│   └── api/
│       └── server.py                    # FastAPI server, hardened upload/revert/delete & export routes
├── frontend/
│   ├── static/                          # ProjectMind logo & favicon assets
│   └── templates/dashboard.html         # Single-page executive dashboard + floating Ask AI widget
├── data/
│   ├── documents/                       # Sample Project Nexus benchmark dataset (.pdf, .docx, .csv, .txt)
│   ├── chroma_db/                       # Runtime ChromaDB persistence (gitignored)
│   ├── reports/                         # Generated JSON/MD/CSV artifacts (gitignored)
│   └── .history/                        # Overwrite rollback snapshots & stale sync state (gitignored)
├── docs/
│   ├── demo.gif                         # Animated 8-view dashboard walkthrough
│   └── screenshots/                     # High-resolution DevTools screenshots
├── SDLC_Docs/                           # Agile backlog, defect log, and QA unit test plan
└── tests/
    ├── test_ingestion_rag.py            # Validation, 4-format extraction, chunking & incremental RAG tests
    ├── test_agents_and_scoring.py       # Health scoring, failover, DocAgent exports & citation guardrail tests
    └── test_api_server.py               # Full FastAPI TestClient, security, revert, export & chat E2E suite
```

---

## Quickstart

### 1. Clone & Set Up Virtual Environment

```powershell
git clone <your-repo-url>
cd ai-risk-advisor
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

Create a `.env` file in `ai-risk-advisor/` (never committed to Git):

```env
GEMINI_API_KEY=your_google_gemini_api_key
MODEL_NAME=gemini-3.5-flash-lite
FALLBACK_MODEL=gemini-3.1-flash-lite
REPORTS_DIR=data/reports
SAVE_REPORTS=true
```

### 3. Ingest Sample Project & Launch Dashboard

```powershell
# Ingest the 4 bundled Project Nexus artifacts
python main.py ingest-all data/documents

# Run Scope, Risk, and Blocker agents in parallel + deterministic health scoring
python main.py analyze-all

# Generate Agile User Stories, Risk Register, and Action Items (JSON, MD, CSV)
python main.py generate-docs

# Launch the Web Dashboard at http://127.0.0.1:8000
python main.py serve --host 127.0.0.1 --port 8000
```

---

## CLI & REST API Reference

<details>
<summary><strong>Available CLI Commands (`main.py`)</strong></summary>

| Command | Description |
| :--- | :--- |
| `python main.py ingest <file_path>` | Validate, extract, chunk, embed, and index a single file |
| `python main.py ingest-all <folder_path>` | Batch ingest all `.pdf`, `.docx`, `.csv`, `.txt` files in a folder |
| `python main.py query "<question>" [--top-k 3 --threshold 0.25]` | Inspect raw vector search chunks and similarity scores |
| `python main.py analyze-scope` / `analyze-risks` / `analyze-blockers` | Run individual intelligence extraction agents |
| `python main.py analyze-all` | Run Scope, Risk, and Blocker agents in parallel + compute health score |
| `python main.py generate-docs` | Generate User Stories, Risk Register, and Action Items (`JSON`, `.md`, `.csv`) |
| `python main.py health-score` | Recompute deterministic `0–100` scorecard from saved JSON reports |
| `python main.py ask "<question>"` / `chat` | Single-turn or interactive multi-turn grounded CLI assistant |
| `python main.py serve [--host 127.0.0.1 --port 8000]` | Start the FastAPI web dashboard and REST service |

</details>

<details>
<summary><strong>FastAPI REST Endpoints (`backend/api/server.py`)</strong></summary>

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the ProjectMind web dashboard |
| `GET` | `/api/status` | Document readiness, `can_revert` flags, and `reports_stale` sync state |
| `GET` | `/api/dashboard` | Hydrates overview, agent views, generated docs, and status |
| `POST` | `/api/ingest` | Validates & indexes files with clean chunk replacement and overwrite backups |
| `POST` | `/api/documents/{filename}/revert` | Rolls back an overwritten document to its prior snapshot |
| `DELETE` | `/api/documents/{filename}` | Deletes a document from disk, ChromaDB, and history; updates `reports_stale` |
| `POST` | `/api/clear?full_reset=true\|false` | Resets ChromaDB, chat history, and optionally docs/reports |
| `POST` | `/api/analyze` | Executes parallel agents, health scorer, and documentation synthesis |
| `POST` | `/api/generate-docs` | Synthesizes User Stories, Risk Register, and Action Items standalone |
| `POST` | `/api/health-score` | Recomputes deterministic health scorecard |
| `GET` | `/api/export/{markdown\|csv\|actions\|json\|health}` | Downloads whitelisted documentation or health artifacts |
| `POST` | `/api/chat` / `/api/chat/clear` | Grounded RAG Q&A with citation verification and session reset |

</details>

---

## Automated Verification & Test Suite

The end-to-end test suite covers ingestion security, 4-format parsing, chunk overlap, incremental chunk replacement, deterministic scoring bounds, LLM failover & header auth, citation verification/abstention, revert snapshots, and all REST routes:

```powershell
python -u -m unittest discover -s tests -v
```

Latest verified run: **`Ran 11 tests in 9.521s — OK`** across:
- `tests/test_ingestion_rag.py`
- `tests/test_agents_and_scoring.py`
- `tests/test_api_server.py`

*(Verified in headless/live Chrome DevTools with 0 application console errors, 0 accessibility warnings, and 0 HTTP 4xx/5xx dashboard errors.)*

---

## License

Licensed under the [MIT License](LICENSE) — Copyright (c) 2026 **Nasrulla Shaik**.
