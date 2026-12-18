"""
Command Line Interface (CLI) for the AI Project Intelligence & Risk Advisor.
Provides commands for:
- Document ingestion (PDF, DOCX, CSV, TXT) and ChromaDB indexing
- Semantic search and context retrieval with grounded citations
- Automated project intelligence agents (scope, risk forecasting, blocker triage)
- Formal documentation synthesis (User Stories, Risk Register, Action Items)
- Deterministic project health scoring (0-100 across weighted dimensions)
- Grounded conversational Q&A assistant (single-shot and interactive chat)
"""

import argparse
import sys
import concurrent.futures
from pathlib import Path

from backend.ingestion.extractor import extract_text
from backend.ingestion.chunker import chunk_text
from backend.rag.embedder import DocumentEmbedder
from backend.rag.vector_store import ProjectVectorStore
from backend.rag.retriever import DocumentRetriever
from backend.agents.llm_client import get_llm_client
from backend.agents.scope_agent import ScopeExtractionAgent
from backend.agents.risk_agent import RiskDetectionAgent
from backend.agents.blocker_agent import BlockerIdentificationAgent
from backend.agents.doc_agent import DocumentationGenerationAgent
from backend.agents.chat_assistant import ProjectChatAssistant
from backend.scoring.health_scorer import ProjectHealthScorer


# Global cached pipeline singleton to prevent reloading model weights repeatedly
_CACHED_PIPELINE = None


def get_pipeline():
    """Initializes or returns cached RAG pipeline components."""
    global _CACHED_PIPELINE
    if _CACHED_PIPELINE is None:
        embedder = DocumentEmbedder()
        vector_store = ProjectVectorStore()
        retriever = DocumentRetriever(embedder=embedder, vector_store=vector_store)
        _CACHED_PIPELINE = (embedder, vector_store, retriever)
    return _CACHED_PIPELINE


def handle_ingest(file_path: str):
    """Processes, chunks, embeds, and indexes a single document."""
    path = Path(file_path)
    print(f"\n📂 Processing file: {path.name}...")

    try:
        # 1. Validate & Extract text
        text = extract_text(str(path))
        print(f"   ✓ Extracted {len(text)} characters of text.")

        # 2. Chunk text
        chunks = chunk_text(text=text, source_file=path.name, chunk_size=500, chunk_overlap=50)
        print(f"   ✓ Generated {len(chunks)} chunks (size=500, overlap=50).")

        # 3. Generate embeddings & store
        embedder, vector_store, _ = get_pipeline()
        texts = [c["text"] for c in chunks]
        embeddings = embedder.embed_chunks(texts)
        print(f"   ✓ Generated {len(embeddings)} dense embeddings (384-dim).")

        # 4. Save to ChromaDB (replace stale chunks if filename was previously indexed)
        replaced = vector_store.delete_by_source(path.name)
        added = vector_store.add_chunks(chunks=chunks, embeddings=embeddings)
        if replaced:
            print(f"   ↻ Replaced {replaced} prior chunks for '{path.name}'.")
        print(f"   ✅ Successfully indexed {added} chunks into ChromaDB!")
        print(f"   📊 Total database chunks now: {vector_store.count()}\n")

    except Exception as e:
        print(f"   ❌ Ingestion failed: {e}\n")
        raise e


def handle_ingest_all(folder_path: str):
    """Processes all supported documents in a given directory."""
    folder = Path(folder_path)
    if not folder.is_dir():
        print(f"❌ '{folder_path}' is not a valid directory.")
        sys.exit(1)

    allowed_exts = {".pdf", ".docx", ".csv", ".txt"}
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in allowed_exts]

    if not files:
        print(f"⚠️ No supported files (.pdf, .docx, .csv, .txt) found in '{folder_path}'.")
        return

    print(f"\n📂 Found {len(files)} document(s) to ingest in '{folder.name}':")
    for f in files:
        print(f"   - {f.name}")

    success_count = 0
    fail_count = 0

    for f in files:
        try:
            handle_ingest(str(f))
            success_count += 1
        except SystemExit:
            fail_count += 1
        except Exception as e:
            print(f"   ❌ Ingestion failed for {f.name}: {e}\n")
            fail_count += 1

    print(f"\n📊 Batch complete: {success_count} succeeded, {fail_count} failed.\n")


def handle_query(query_text: str, top_k: int = 3, threshold: float = 0.25):
    """Queries the knowledge base and displays retrieved cited chunks."""
    print(f"\n🔍 Query: '{query_text}'")
    print(f"   Parameters: top_k={top_k}, similarity_threshold={threshold}")

    _, _, retriever = get_pipeline()
    result = retriever.retrieve(query=query_text, top_k=top_k, similarity_threshold=threshold)

    if not result["has_relevant_context"]:
        print(f"\n⚠️ No relevant project documentation found above threshold ({threshold}).")
        print("   The query may be out of domain or documents need to be ingested first.\n")
        return

    print(f"\n✅ Found {result['total_matches']} relevant context chunk(s):\n")
    print("=" * 70)
    print(result["context_block"])
    print("=" * 70 + "\n")


def handle_status():
    """Prints current status of the knowledge base."""
    _, vector_store, _ = get_pipeline()
    total = vector_store.count()
    print("\n📊 --- Knowledge Base Status ---")
    print(f"   Storage Location: {vector_store.persist_dir.resolve()}")
    print(f"   Collection Name:  {vector_store.collection_name}")
    print(f"   Total Chunks:     {total}")
    print("--------------------------------\n")


def handle_clear():
    """Clears all indexed chunks."""
    _, vector_store, _ = get_pipeline()
    vector_store.clear()
    print("\n🗑️ Knowledge base collection cleared. Total chunks: 0\n")


# =====================================================================
# Agent Handlers
# =====================================================================

def handle_analyze_scope():
    """Executes Scope & Deliverables Extraction Agent."""
    _, _, retriever = get_pipeline()
    agent = ScopeExtractionAgent(retriever=retriever)
    agent.extract_scope()


def handle_analyze_risks():
    """Executes Risk Detection & Delivery Forecasting Agent."""
    _, _, retriever = get_pipeline()
    agent = RiskDetectionAgent(retriever=retriever)
    agent.detect_risks()


def handle_analyze_blockers():
    """Executes Blocker & Action Item Identification Agent."""
    _, _, retriever = get_pipeline()
    agent = BlockerIdentificationAgent(retriever=retriever)
    agent.identify_blockers()


def handle_analyze_all():
    """Runs all AI Intelligence Agents in parallel using ThreadPoolExecutor."""
    _, _, retriever = get_pipeline()
    llm_client = get_llm_client()

    print("\n" + "=" * 76)
    print("🚀 RUNNING MULTI-AGENT PROJECT INTELLIGENCE SUITE (PARALLEL EXECUTION)")
    print("=" * 76)
    print("⚡ Launching Scope, Risk, and Blocker agents concurrently in worker threads...\n")

    scope_agent = ScopeExtractionAgent(retriever=retriever, llm_client=llm_client)
    risk_agent = RiskDetectionAgent(retriever=retriever, llm_client=llm_client)
    blocker_agent = BlockerIdentificationAgent(retriever=retriever, llm_client=llm_client)

    # Execute all 3 agents in parallel to maximize throughput
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_scope = executor.submit(scope_agent.extract_scope, print_to_terminal=False)
        future_risk = executor.submit(risk_agent.detect_risks, print_to_terminal=False)
        future_blocker = executor.submit(blocker_agent.identify_blockers, print_to_terminal=False)

        # Collect validated report models as threads finish
        scope_report = future_scope.result()
        risk_report = future_risk.result()
        blocker_report = future_blocker.result()

    print("✅ All parallel worker threads completed and validated their schemas.")
    print("   Rendering consolidated intelligence reports:\n")

    # Orderly, clean sequential printing to avoid terminal interleaving
    print(">>> Phase 1/3: Project Scope Intelligence:")
    scope_agent.print_summary(scope_report)

    print(">>> Phase 2/3: Delivery Risk & Forecasting Intelligence:")
    risk_agent.print_summary(risk_report)

    print(">>> Phase 3/3: Blockers, Decisions & Action Items:")
    blocker_agent.print_summary(blocker_report)

    print(">>> Consolidated Project Health Scorecard:")
    scorer = ProjectHealthScorer()
    scorer.score_from_models(scope=scope_report, risk_report=risk_report, blocker_report=blocker_report)

    print("\n" + "=" * 76)
    print("✨ ALL INTELLIGENCE AGENTS EXECUTED SUCCESSFULLY IN PARALLEL!")
    print("   Generated JSON Artifacts:")
    print("   1. Scope Report:     reports/scope_report.json")
    print("   2. Risk Report:      reports/risk_report.json")
    print("   3. Blocker Report:   reports/blocker_report.json")
    print("   4. Health Report:    reports/health_report.json")
    print("=" * 76 + "\n")


def handle_generate_docs():
    """Generates User Stories, Risk Register, and Action Items from project docs."""
    _, _, retriever = get_pipeline()
    agent = DocumentationGenerationAgent(retriever=retriever)
    agent.generate_docs()


def handle_health_score():
    """Computes and displays the deterministic 0-100 Project Health Scorecard."""
    scorer = ProjectHealthScorer()
    scorer.compute_health_score()


def handle_ask(question: str):
    """Answers a single project question grounded in documents and reports."""
    _, _, retriever = get_pipeline()
    assistant = ProjectChatAssistant(retriever=retriever)
    assistant.ask(question)


def handle_chat():
    """Launches the interactive multi-turn conversational intelligence assistant."""
    _, _, retriever = get_pipeline()
    assistant = ProjectChatAssistant(retriever=retriever)
    assistant.start_interactive_session()


def handle_serve(host: str = "127.0.0.1", port: int = 8000):
    """Starts the FastAPI Web Dashboard server via Uvicorn."""
    import uvicorn

    print(f"\n🌐 Starting AI Project Intelligence Dashboard on http://{host}:{port}\n")
    uvicorn.run("backend.api.server:app", host=host, port=port, reload=False)


def main():
    parser = argparse.ArgumentParser(
        description="AI Project Intelligence & Risk Advisor"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: ingest <file>
    ingest_parser = subparsers.add_parser("ingest", help="Ingest and index a single document")
    ingest_parser.add_argument("file_path", type=str, help="Path to document (.pdf, .docx, .csv, .txt)")

    # Command: ingest-all <folder>
    ingest_all_parser = subparsers.add_parser("ingest-all", help="Ingest all supported documents in a folder")
    ingest_all_parser.add_argument("folder_path", type=str, help="Path to directory containing documents")

    # Command: query <question>
    query_parser = subparsers.add_parser("query", help="Query the project knowledge base")
    query_parser.add_argument("question", type=str, help="Question or search query")
    query_parser.add_argument("--top-k", type=int, default=3, help="Max results to return (default: 3)")
    query_parser.add_argument("--threshold", type=float, default=0.25, help="Similarity threshold (default: 0.25)")

    # Command: status
    subparsers.add_parser("status", help="Show total chunks indexed in ChromaDB")

    # Command: clear
    subparsers.add_parser("clear", help="Clear all indexed chunks in ChromaDB")

    # Agent & Analytics Commands
    subparsers.add_parser("analyze-scope", help="Extract scope, deliverables, milestones, and team roles")
    subparsers.add_parser("analyze-risks", help="Detect technical/schedule risks and forecast delivery velocity")
    subparsers.add_parser("analyze-blockers", help="Identify active blockers, architectural decisions, and action items")
    subparsers.add_parser("analyze-all", help="Run parallel extraction suite and compute project health score")
    subparsers.add_parser("generate-docs", help="Synthesize User Stories, Risk Register, and Action Items")
    subparsers.add_parser("health-score", help="Compute deterministic 0-100 project health score breakdown")

    ask_parser = subparsers.add_parser("ask", help="Ask the grounded conversational assistant a single question")
    ask_parser.add_argument("question", type=str, help="Natural-language question about the project")

    subparsers.add_parser("chat", help="Start interactive multi-turn conversational project assistant")

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI Web Dashboard & REST API")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")

    args = parser.parse_args()

    dispatch = {
        "ingest": lambda: handle_ingest(args.file_path),
        "ingest-all": lambda: handle_ingest_all(args.folder_path),
        "query": lambda: handle_query(args.question, top_k=args.top_k, threshold=args.threshold),
        "status": handle_status,
        "clear": handle_clear,
        "analyze-scope": handle_analyze_scope,
        "analyze-risks": handle_analyze_risks,
        "analyze-blockers": handle_analyze_blockers,
        "analyze-all": handle_analyze_all,
        "generate-docs": handle_generate_docs,
        "health-score": handle_health_score,
        "ask": lambda: handle_ask(args.question),
        "chat": handle_chat,
        "serve": lambda: handle_serve(host=args.host, port=args.port),
    }

    handler = dispatch.get(args.command)
    if handler:
        handler()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
