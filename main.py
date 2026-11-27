"""
Command Line Interface (CLI) for the AI Project Intelligence & Risk Advisor.
Milestone 1 Entry Point:
- Ingest single documents (PDF, DOCX, CSV, TXT)
- Ingest entire document directories
- Semantic search & context retrieval with citations
- Vector store status & management
"""

import argparse
import sys
from pathlib import Path

from ingestion.extractor import extract_text
from ingestion.chunker import chunk_text
from rag.embedder import DocumentEmbedder
from rag.vector_store import ProjectVectorStore
from rag.retriever import DocumentRetriever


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

        # 4. Save to ChromaDB
        added = vector_store.add_chunks(chunks=chunks, embeddings=embeddings)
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


def main():
    parser = argparse.ArgumentParser(
        description="AI Project Intelligence & Risk Advisor - Milestone 1 CLI"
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

    args = parser.parse_args()

    if args.command == "ingest":
        handle_ingest(args.file_path)
    elif args.command == "ingest-all":
        handle_ingest_all(args.folder_path)
    elif args.command == "query":
        handle_query(args.question, top_k=args.top_k, threshold=args.threshold)
    elif args.command == "status":
        handle_status()
    elif args.command == "clear":
        handle_clear()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
