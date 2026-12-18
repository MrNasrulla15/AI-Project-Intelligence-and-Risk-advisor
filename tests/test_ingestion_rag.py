"""End-to-end tests for document validation, multi-format extraction, chunking, and incremental RAG storage."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import DOCUMENTS_DIR
from backend.ingestion.chunker import chunk_text
from backend.ingestion.extractor import extract_text
from backend.ingestion.validator import MAX_FILE_SIZE_BYTES, validate_file
from backend.rag.embedder import DocumentEmbedder
from backend.rag.retriever import DocumentRetriever
from backend.rag.vector_store import ProjectVectorStore


class TestIngestionAndRAG(unittest.TestCase):
    """Covers file security checks, 4-format extraction, chunk overlap, and incremental vector updates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.embedder = DocumentEmbedder()

    def test_validator_rejects_invalid_and_spoofed_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                validate_file(str(tmp_path / "missing.txt"))
            with self.assertRaises(ValueError):
                validate_file(str(tmp_path))

            empty_txt = tmp_path / "empty.txt"
            empty_txt.write_bytes(b"")
            with self.assertRaises(ValueError):
                validate_file(str(empty_txt))

            bad_ext = tmp_path / "script.exe"
            bad_ext.write_bytes(b"MZ...")
            with self.assertRaises(ValueError):
                validate_file(str(bad_ext))

            fake_pdf = tmp_path / "spoofed.pdf"
            fake_pdf.write_bytes(b"MZ\x90\x00fake")
            with self.assertRaises(ValueError):
                validate_file(str(fake_pdf))

            fake_docx = tmp_path / "spoofed.docx"
            fake_docx.write_bytes(b"NOT_A_ZIP_HEADER")
            with self.assertRaises(ValueError):
                validate_file(str(fake_docx))

            binary_txt = tmp_path / "binary.txt"
            binary_txt.write_bytes(b"hello\x00world")
            with self.assertRaises(ValueError):
                validate_file(str(binary_txt))

            oversized = tmp_path / "huge.txt"
            with open(oversized, "wb") as f:
                f.seek(MAX_FILE_SIZE_BYTES + 1)
                f.write(b"X")
            with self.assertRaises(ValueError):
                validate_file(str(oversized))

    def test_multi_format_extraction_all_four_types(self) -> None:
        expected_docs = (
            ("Project_Proposal.pdf", "Project Nexus"),
            ("Sprint_Report.docx", "Sprint"),
            ("Meeting_Notes.txt", "Keshav"),
            ("Tasks_Backlog.csv", ": "),
        )
        for fname, marker in expected_docs:
            doc_path = DOCUMENTS_DIR / fname
            self.assertTrue(doc_path.is_file(), f"Missing benchmark document: {doc_path}")
            text = extract_text(str(doc_path))
            self.assertGreater(len(text.strip()), 100)
            self.assertIn(marker, text)

    def test_chunking_overlap_and_guards(self) -> None:
        sample = ("PostgreSQLIndexMigration" * 40)[:950]
        chunks = chunk_text(sample, source_file="sample.txt", chunk_size=500, chunk_overlap=50)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["chunk_index"], 0)
        self.assertEqual(chunks[0]["source_file"], "sample.txt")
        self.assertEqual(chunks[0]["text"][-50:], chunks[1]["text"][:50])

        with self.assertRaises(ValueError):
            chunk_text(sample, source_file="sample.txt", chunk_size=100, chunk_overlap=100)

    def test_incremental_upload_replaces_stale_chunks_and_filters_cutoff(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = ProjectVectorStore(persist_dir=str(Path(tmp) / "chroma"))
            retriever = DocumentRetriever(embedder=self.embedder, vector_store=store)

            # v1: 1,100 chars -> 3 chunks
            v1_text = (
                "Sprint 4 release meeting update: Legacy PostgreSQL auth migration blocker resolved by Rajesh Iyer. "
                + ("Additional deployment log details and Redis cache warmup steps. " * 20)
            )
            v1_chunks = chunk_text(v1_text, source_file="Sprint_4_Notes.txt", chunk_size=500, chunk_overlap=50)
            self.assertGreaterEqual(len(v1_chunks), 3)
            v1_embs = self.embedder.embed_chunks([c["text"] for c in v1_chunks])
            self.assertEqual(len(v1_embs[0]), 384)
            store.add_chunks(v1_chunks, v1_embs)
            self.assertEqual(store.count(), len(v1_chunks))

            hit = retriever.retrieve("PostgreSQL auth migration blocker Rajesh", top_k=2, similarity_threshold=0.25)
            self.assertTrue(hit["has_relevant_context"])
            self.assertIn("Sprint_4_Notes.txt", hit["context_block"])

            miss = retriever.retrieve("Who won the FIFA World Cup in 2022?", top_k=2, similarity_threshold=0.25)
            self.assertFalse(miss["has_relevant_context"])

            # v2: shorter replacement (1 chunk) must delete old chunk #1/#2 instead of leaving stale fragments
            v2_text = "Sprint 4 final update: Auth migration verified clean in staging by Sneha Patel."
            v2_chunks = chunk_text(v2_text, source_file="Sprint_4_Notes.txt", chunk_size=500, chunk_overlap=50)
            self.assertEqual(len(v2_chunks), 1)
            v2_embs = self.embedder.embed_chunks([c["text"] for c in v2_chunks])

            removed = store.delete_by_source("Sprint_4_Notes.txt")
            self.assertEqual(removed, len(v1_chunks))
            store.add_chunks(v2_chunks, v2_embs)
            self.assertEqual(store.count(), 1)

            hit_v2 = retriever.retrieve("Auth migration verified Sneha Patel", top_k=2, similarity_threshold=0.25)
            self.assertTrue(hit_v2["has_relevant_context"])
            self.assertNotIn("Redis cache warmup", hit_v2["context_block"])


if __name__ == "__main__":
    unittest.main()
