"""
main.py
-------
Command Line Interface (CLI) for the AI Project Intelligence & Risk Advisor.
Milestone 1 Entry Point:
- Ingestion of single documents (.pdf, .docx, .csv, .txt)
- Batch ingestion of an entire documents/ folder
- RAG semantic retrieval & augmented prompt inspection
- Vector database status and maintenance
"""

import argparse
import sys
from pathlib import Path
from typing import List

from ingestion.validator import ALLOWED_EXTENSIONS
from ingestion.extractor import extract_text
from ingestion.chunker import chunk_text
from rag.embedder import DocumentEmbedder
from rag.vector_store import ProjectVectorStore
from rag.retriever import DocumentRetriever


def get_pipeline():
    """Initializes shared RAG components once."""
    embedder = DocumentEmbedder()
    vector_store = ProjectVectorStore()
    retriever = DocumentRetriever(embedder=embedder, vector_store=vector_store)
    return embedder, vector_store, retriever


def handle_ingest(file_path: str):
    """Processes a single file from raw document to ChromaDB vector index."""
    print(f"\n📂 [Ingestion] Starting ingestion for: '{file_path}'")
    
    # 1. Extract text (internally validates format, existence, non-empty)
    try:
        raw_text = extract_text(file_path)
    except Exception as e:
        print(f"❌ [Extraction Failed] {e}")
        return

    path_obj = Path(file_path)
    source_name = path_obj.name
    print(f"   ✓ Extracted {len(raw_text):,} characters from {source_name}")

    # 2. Chunk text
    chunks = chunk_text(raw_text, source_file=source_name, chunk_size=500, chunk_overlap=50)
    print(f"   ✓ Generated {len(chunks)} chunks (size=500, overlap=50)")

    # 3. Generate embeddings & index into ChromaDB
    print("   ⏳ Loading embedding model and indexing into ChromaDB...")
    embedder, vector_store, _ = get_pipeline()

    texts = [c["text"] for c in chunks]
    vectors = embedder.embed_chunks(texts)
    added_count = vector_store.add_chunks(chunks, vectors)

    print(f"✅ [Success] Successfully indexed {added_count} chunks into ChromaDB.")
    print(f"   Current total chunks in database: {vector_store.count()}\n")


def handle_ingest_all(folder_path: str):
    """Batch ingests all supported files found inside a directory."""
    folder = Path(folder_path)
    if not folder.is_dir():
        print(f"❌ [Error] Directory not found: '{folder_path}'")
        return

    # Find all supported files
    files_to_process: List[Path] = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
    ]

    if not files_to_process:
        print(f"⚠️ [Warning] No supported files found in '{folder_path}'.")
        print(f"   Supported extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
        return

    print(f"\n📁 [Batch Ingest] Found {len(files_to_process)} documents in '{folder_path}'")
    for file in sorted(files_to_process):
        handle_ingest(str(file))

    embedder, vector_store, _ = get_pipeline()
    print(f"🎉 [Batch Complete] All documents indexed. Total collection count: {vector_store.count()}\n")


def handle_query(query: str, top_k: int = 3, min_sim: float = 0.20):
    """Performs semantic search and builds the augmented prompt."""
    print(f"\n🔍 [Query] \"{query}\"")
    print(f"   Parameters: top_k={top_k}, min_similarity={min_sim:.2f}")

    embedder, vector_store, retriever = get_pipeline()
    total_stored = vector_store.count()

    if total_stored == 0:
        print("⚠️ [Warning] Knowledge base is empty! Ingest some documents first using 'python main.py ingest <file>'.\n")
        return

    result = retriever.build_augmented_prompt(query, top_k=top_k, min_similarity=min_sim)
    chunks = result["chunks"]

    print(f"\n📄 [Retrieved Chunks]: Found {len(chunks)} relevant chunk(s)")
    if not chunks:
        print("   (No chunks met the minimum similarity threshold. The query is unrelated to uploaded documents.)\n")
        return

    for i, c in enumerate(chunks, start=1):
        src = c["metadata"].get("source_file", "unknown")
        idx = c["metadata"].get("chunk_index", 0)
        sim = c["similarity"]
        print(f"\n   --- Result {i} [Source: {src} | Chunk {idx} | Relevance: {sim:.2%}] ---")
        print(f"   {c['text']}")

    print("\n" + "=" * 60)
    print("🤖 [Augmented Prompt Preview for LLM]:")
    print("=" * 60)
    print(result["augmented_prompt"])
    print("=" * 60 + "\n")


def handle_status():
    """Displays knowledge base status."""
    _, vector_store, _ = get_pipeline()
    count = vector_store.count()
    print("\n📊 [Knowledge Base Status]")
    print(f"   Collection Name: '{vector_store.collection_name}'")
    print(f"   Storage Path:    '{vector_store.persist_dir.resolve()}'")
    print(f"   Total Chunks:    {count}")
    print(f"   Status:          {'Ready' if count > 0 else 'Empty (Needs ingestion)'}\n")


def handle_clear():
    """Clears all indexed chunks from the database."""
    _, vector_store, _ = get_pipeline()
    vector_store.clear()
    print(f"\n🗑️ [Reset] Cleared all data from collection '{vector_store.collection_name}'. Count: 0\n")


def main():
    parser = argparse.ArgumentParser(
        description="AI Project Intelligence & Risk Advisor - Milestone 1 CLI"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: ingest
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a single document")
    ingest_parser.add_argument("file_path", help="Path to document (.pdf, .docx, .csv, .txt)")

    # Command: ingest-all
    ingest_all_parser = subparsers.add_parser("ingest-all", help="Batch ingest all documents in a folder")
    ingest_all_parser.add_argument("folder_path", default="documents", nargs="?", help="Folder path (default: documents)")

    # Command: query
    query_parser = subparsers.add_parser("query", help="Query the RAG knowledge base")
    query_parser.add_argument("question", help="Natural language question to ask")
    query_parser.add_argument("--top-k", type=int, default=3, help="Max chunks to retrieve (default: 3)")
    query_parser.add_argument("--min-sim", type=float, default=0.20, help="Min similarity cutoff (default: 0.20)")

    # Command: status
    subparsers.add_parser("status", help="Check database status and total chunks")

    # Command: clear
    subparsers.add_parser("clear", help="Clear all stored chunks from ChromaDB")

    args = parser.parse_args()

    if args.command == "ingest":
        handle_ingest(args.file_path)
    elif args.command == "ingest-all":
        handle_ingest_all(args.folder_path)
    elif args.command == "query":
        handle_query(args.question, top_k=args.top_k, min_sim=args.min_sim)
    elif args.command == "status":
        handle_status()
    elif args.command == "clear":
        handle_clear()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
