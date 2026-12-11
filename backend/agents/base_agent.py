"""
Base Project Agent.
Provides shared RAG context retrieval, citation deduplication, LLM JSON generation,
Pydantic schema validation, and configurable report persistence for all agents.
"""

import os
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar
from pydantic import BaseModel

from backend.config import get_reports_dir
from backend.rag.retriever import DocumentRetriever
from backend.agents.llm_client import BaseLLMClient, get_llm_client

TModel = TypeVar("TModel", bound=BaseModel)


class BaseProjectAgent(ABC):
    """
    Abstract base class encapsulating shared retrieval, LLM invocation,
    schema validation, and persistence behavior across project intelligence agents.
    """

    TARGETED_QUERIES: List[str] = []
    RETRIEVAL_TOP_K: int = 3
    SIMILARITY_THRESHOLD: float = 0.25

    def __init__(
        self,
        retriever: DocumentRetriever,
        llm_client: Optional[BaseLLMClient] = None,
        reports_dir: Optional[str] = None,
        save_reports: Optional[bool] = None,
    ):
        """
        Initializes shared agent dependencies and persistence configuration.

        Args:
            retriever (DocumentRetriever): RAG retrieval pipeline connected to ChromaDB.
            llm_client (BaseLLMClient, optional): LLM adapter satisfying BaseLLMClient.
                                                  Defaults to factory `get_llm_client()`.
            reports_dir (str, optional): Output directory for generated JSON reports.
                                         Defaults to REPORTS_DIR from .env or 'data/reports'.
            save_reports (bool, optional): Whether to persist JSON artifacts to disk.
                                           Defaults to SAVE_REPORTS from .env or True.
        """
        self.retriever = retriever
        self.llm_client = llm_client or get_llm_client()
        self.reports_dir = get_reports_dir(reports_dir)
        self.logger = logging.getLogger(self.__class__.__name__)

        if save_reports is not None:
            self.save_reports = save_reports
        else:
            self.save_reports = os.getenv("SAVE_REPORTS", "true").lower() in ("true", "1", "yes")

    def _retrieve_grounded_context(self) -> Dict[str, Any]:
        """Executes multi-query semantic retrieval and deduplicates cited chunks."""
        unique_chunks: Dict[tuple, Dict[str, Any]] = {}
        sources_seen = set()

        for query in self.TARGETED_QUERIES:
            result = self.retriever.retrieve(
                query=query,
                top_k=self.RETRIEVAL_TOP_K,
                similarity_threshold=self.SIMILARITY_THRESHOLD,
            )
            for item in result.get("results", []):
                meta = item.get("metadata", {})
                source = meta.get("source_file", "unknown")
                chunk_idx = meta.get("chunk_index", 0)
                sources_seen.add(source)

                key = (source, chunk_idx)
                if key not in unique_chunks:
                    unique_chunks[key] = {
                        "source": source,
                        "chunk_index": chunk_idx,
                        "similarity": item.get("similarity", 0.0),
                        "text": item.get("text", ""),
                    }

        context_parts = [
            f"[Citation {i} | Source: {c['source']} | Chunk: {c['chunk_index']} | Score: {c['similarity']:.2f}]\n{c['text']}"
            for i, c in enumerate(unique_chunks.values(), start=1)
        ]

        return {
            "context_block": "\n\n".join(context_parts),
            "sources": sorted(sources_seen),
            "chunk_count": len(unique_chunks),
        }

    def _generate_validated_report(
        self,
        schema_cls: Type[TModel],
        system_instruction: str,
        user_prompt: str,
        sources: List[str],
        temperature: float = 0.1,
    ) -> TModel:
        """Invokes the LLM client, enforces source citations, and validates against Pydantic."""
        raw_json = self.llm_client.generate_json(
            prompt=user_prompt,
            system_instruction=system_instruction,
            temperature=temperature,
        )
        if not raw_json.get("source_citations"):
            raw_json["source_citations"] = sources

        return schema_cls.model_validate(raw_json)

    def _save_json_report(self, report: BaseModel, filename: str) -> Optional[Path]:
        """Persists a validated Pydantic report to `reports_dir` if saving is enabled."""
        if not self.save_reports:
            self.logger.info("Report saving skipped (SAVE_REPORTS=false).")
            return None

        self.reports_dir.mkdir(parents=True, exist_ok=True)
        output_file = self.reports_dir / filename
        output_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        self.logger.info(f"Report saved to: {output_file.resolve()}")
        return output_file

    @abstractmethod
    def print_summary(self, report: Any) -> None:
        """Prints a formatted executive summary of the validated report to stdout."""
        pass
