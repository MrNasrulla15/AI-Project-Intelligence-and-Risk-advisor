"""
Blocker & Action Item Identification Agent.
Identifies active impediments, architectural consensus decisions, and action items
with assigned owners and verification criteria using grounded semantic retrieval.
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from rag.retriever import DocumentRetriever
from agents.llm_client import BaseLLMClient, get_llm_client

logger = logging.getLogger("BlockerAgent")


# =====================================================================
# Pydantic Schemas for Strict Data Validation
# =====================================================================

class BlockerItem(BaseModel):
    blocker_id: str = Field(description="Unique blocker identifier, e.g., BLOCK-01, BLOCK-02")
    title: str = Field(description="Concise summary title of the blocker or impediment")
    impacted_module: str = Field(description="Affected module: Auth, Database, Core APIs, Integrations, Testing")
    severity: str = Field(description="Severity rating: Critical, High, Medium, or Low")
    status: str = Field(description="Status: Active, Triaged, or Resolved")
    owner_or_reporter: str = Field(description="Engineer who reported the blocker or owns its resolution")
    resolution_path: str = Field(description="Concrete action required or taken to unblock the team")
    source_reference: str = Field(description="Document source citation where this blocker was found")


class PendingDecision(BaseModel):
    decision_topic: str = Field(description="Subject of architectural debate or engineering decision")
    options_considered: List[str] = Field(description="Technical alternatives discussed by the team")
    resolution_or_consensus: str = Field(description="Agreed consensus or current state of the decision")
    stakeholders: List[str] = Field(description="Engineers involved in the discussion")


class ActionItem(BaseModel):
    action_id: str = Field(description="Unique action identifier, e.g., ACT-01, ACT-02")
    task_description: str = Field(description="Clear, actionable task description")
    owner: str = Field(description="Engineer assigned to execute this action item")
    deadline_or_sprint: str = Field(description="Target deadline, sprint milestone, or due date")
    priority: str = Field(description="Priority rating: Critical, High, Medium, or Low")
    verification_criteria: str = Field(description="Concrete proof or test criteria confirming completion")


class BlockerActionReport(BaseModel):
    project_name: str = Field(description="Official project name")
    triage_summary: str = Field(description="Executive summary of the impediment triage status")
    active_blockers: List[BlockerItem] = Field(description="Active or triaged blockers impeding development")
    architectural_decisions: List[PendingDecision] = Field(description="Technical debates and resolved decisions")
    action_items: List[ActionItem] = Field(description="Committed action items with assigned owners and deadlines")
    source_citations: List[str] = Field(description="Source documents cited during blocker discovery")


# =====================================================================
# Blocker Identification Agent Implementation
# =====================================================================

class BlockerIdentificationAgent:
    """
    Identifies active delivery blockers, architectural decisions, and action items
    from meeting notes and project backlogs using grounded semantic retrieval.
    """

    TARGETED_QUERIES = [
        "active blockers impediments disk space error 507 sandbox credentials expired and pending Google OAuth approval",
        "architectural debates discussions JWT cookies and frontend backend API response format consensus",
        "assigned action items commitments owners deadlines and sprint triage corrective tasks",
    ]

    def __init__(
        self,
        retriever: DocumentRetriever,
        llm_client: Optional[BaseLLMClient] = None,
        reports_dir: Optional[str] = None,
        save_reports: Optional[bool] = None,
    ):
        """
        Initializes the Blocker Identification Agent.

        Args:
            retriever (DocumentRetriever): RAG retrieval pipeline connected to ChromaDB.
            llm_client (BaseLLMClient, optional): LLM adapter satisfying BaseLLMClient.
                                                  Defaults to factory `get_llm_client()`.
            reports_dir (str, optional): Folder path where generated JSON reports are saved.
                                         Defaults to REPORTS_DIR from .env or 'reports'.
            save_reports (bool, optional): Whether to persist JSON to disk.
                                          Defaults to SAVE_REPORTS from .env or True.
        """
        self.retriever = retriever
        self.llm_client = llm_client or get_llm_client()
        target_dir = reports_dir or os.getenv("REPORTS_DIR", "reports")
        self.reports_dir = Path(target_dir)

        if save_reports is not None:
            self.save_reports = save_reports
        else:
            self.save_reports = os.getenv("SAVE_REPORTS", "true").lower() in ("true", "1", "yes")

    def _retrieve_grounded_context(self) -> Dict[str, Any]:
        """
        Executes multi-query targeted retrieval against ChromaDB,
        deduplicating chunks and assembling a cited context block.
        """
        unique_chunks: Dict[tuple, Dict[str, Any]] = {}
        sources_seen = set()

        for query in self.TARGETED_QUERIES:
            result = self.retriever.retrieve(query=query, top_k=3, similarity_threshold=0.25)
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

        # Build numbered citation context block
        context_parts = []
        for i, chunk in enumerate(unique_chunks.values(), start=1):
            header = f"[Citation {i} | Source: {chunk['source']} | Chunk: {chunk['chunk_index']} | Score: {chunk['similarity']:.2f}]"
            context_parts.append(f"{header}\n{chunk['text']}")

        return {
            "context_block": "\n\n".join(context_parts),
            "sources": sorted(list(sources_seen)),
            "chunk_count": len(unique_chunks),
        }

    def identify_blockers(self, print_to_terminal: bool = True) -> BlockerActionReport:
        """
        Runs the full blocker and action item identification pipeline:
        1. Targeted multi-query context retrieval.
        2. Prompt generation with grounded context.
        3. LLM JSON generation.
        4. Pydantic schema validation.
        5. Report saving and terminal summary.

        Args:
            print_to_terminal (bool): Whether to print executive summary to terminal.

        Returns:
            BlockerActionReport: Validated Pydantic model with blockers, decisions, and action items.
        """
        logger.info("Starting Blocker & Action Item Identification...")

        # 1. Retrieve grounded context
        retrieval = self._retrieve_grounded_context()
        context_block = retrieval["context_block"]
        sources = retrieval["sources"]

        if not context_block:
            raise RuntimeError(
                "No relevant project context retrieved from vector store. "
                "Ensure documents are ingested before running blocker analysis."
            )

        logger.info(f"Retrieved {retrieval['chunk_count']} unique chunks across sources: {sources}")

        # 2. Prepare System & User Prompts
        system_instruction = (
            "You are a Senior Technical Delivery Lead. Analyze the provided engineering meeting notes, "
            "retrospectives, and task backlogs to extract active blockers, architectural decisions, "
            "and concrete action items.\n"
            "STRICT FACTUAL GROUNDING RULES:\n"
            "1. Extract ONLY facts supported by the provided citations.\n"
            "2. Identify clear blockers with owners and actionable resolution paths.\n"
            "3. Ground all action items with assigned engineers, deadlines, and verification criteria.\n"
            "4. Return a valid JSON object matching the requested schema."
        )

        user_prompt = f"""
Analyze the following cited project documentation extracts and produce a comprehensive Blocker & Action Item Triage Report.

GROUNDED DOCUMENTATION CONTEXT:
======================================================================
{context_block}
======================================================================

EXTRACTION REQUIREMENTS:
1. Extract 4 to 8 critical active or triaged blockers impeding development (e.g. staging disk space exhaustion, expired sandbox credentials, OAuth verification, API contract clashes).
2. Extract key architectural decisions or debates logged in meeting transcripts (e.g. JWT vs Cookies, JSON envelope formatting).
3. Extract 5 to 10 concrete, assigned action items with specified owners, target deadlines, and verification criteria.

REQUIRED JSON SCHEMA STRUCTURE:
{{
  "project_name": "string",
  "triage_summary": "string",
  "active_blockers": [
    {{
      "blocker_id": "BLOCK-01",
      "title": "string",
      "impacted_module": "string",
      "severity": "Critical|High|Medium|Low",
      "status": "Active|Triaged|Resolved",
      "owner_or_reporter": "string",
      "resolution_path": "string",
      "source_reference": "string"
    }}
  ],
  "architectural_decisions": [
    {{
      "decision_topic": "string",
      "options_considered": ["string", ...],
      "resolution_or_consensus": "string",
      "stakeholders": ["string", ...]
    }}
  ],
  "action_items": [
    {{
      "action_id": "ACT-01",
      "task_description": "string",
      "owner": "string",
      "deadline_or_sprint": "string",
      "priority": "Critical|High|Medium|Low",
      "verification_criteria": "string"
    }}
  ],
  "source_citations": {json.dumps(sources)}
}}

Return ONLY valid JSON.
"""

        # 3. Call LLM
        raw_json = self.llm_client.generate_json(
            prompt=user_prompt,
            system_instruction=system_instruction,
            temperature=0.1,
        )

        # Ensure source_citations are populated if LLM omitted them
        if not raw_json.get("source_citations"):
            raw_json["source_citations"] = sources

        # 4. Validate with Pydantic
        blocker_report = BlockerActionReport.model_validate(raw_json)

        # 5. Save JSON report to disk if configured
        if self.save_reports:
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            output_file = self.reports_dir / "blocker_report.json"
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(blocker_report.model_dump_json(indent=2))
            logger.info(f"Blocker report saved to: {output_file.resolve()}")
        else:
            logger.info("Report saving skipped (SAVE_REPORTS=false).")

        # 6. Display human-readable terminal summary if requested
        if print_to_terminal:
            self.print_summary(blocker_report)

        return blocker_report

    def print_summary(self, report: BlockerActionReport):
        """Prints a clean, executive terminal summary of the blocker and action item report."""
        print("\n" + "=" * 76)
        print(f"🛑 PROJECT BLOCKERS, DECISIONS & ACTION ITEMS REPORT")
        print(f"   Project: {report.project_name}")
        print("=" * 76)

        print("\n📌 TRIAGE SUMMARY:")
        print(f"   {report.triage_summary}")

        print("\n🚧 ACTIVE & TRIAGED BLOCKERS:")
        for b in report.active_blockers:
            print(f"\n   [{b.blocker_id}] {b.title} ({b.impacted_module})")
            print(f"       Severity:   {b.severity.upper()} | Status: {b.status.upper()}")
            print(f"       Reporter:   {b.owner_or_reporter}")
            print(f"       Resolution: {b.resolution_path}")
            print(f"       Source:     {b.source_reference}")

        print("\n⚖️ ARCHITECTURAL DECISIONS & CONSENSUS:")
        for d in report.architectural_decisions:
            print(f"\n   • Topic: {d.decision_topic}")
            print(f"       Options:     {', '.join(d.options_considered)}")
            print(f"       Consensus:   {d.resolution_or_consensus}")
            print(f"       Stakeholders: {', '.join(d.stakeholders)}")

        print("\n📋 COMMITTED ACTION ITEMS:")
        for a in report.action_items:
            print(f"\n   [{a.action_id}] {a.task_description}")
            print(f"       Assignee: {a.owner} | Target: {a.deadline_or_sprint} | Priority: {a.priority.upper()}")
            print(f"       Proof:    {a.verification_criteria}")

        print("\n📚 SOURCE CITATIONS:")
        for src in report.source_citations:
            print(f"   📄 {src}")

        print("\n💾 Full report persisted to: reports/blocker_report.json")
        print("=" * 76 + "\n")
