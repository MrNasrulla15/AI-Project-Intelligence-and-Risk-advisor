"""
Scope and Deliverables Extraction Agent.
Extracts project scope, roadmap milestones, granular deliverables, and team ownership
from technical documentation using multi-query semantic retrieval and Pydantic validation.
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from rag.retriever import DocumentRetriever
from agents.llm_client import BaseLLMClient, get_llm_client

logger = logging.getLogger("ScopeAgent")


# =====================================================================
# Pydantic Schemas for Strict Data Validation
# =====================================================================

class DeliverableItem(BaseModel):
    title: str = Field(description="Name or title of the deliverable")
    module: str = Field(description="Associated core module, e.g., Auth, Database, Core APIs")
    owner: str = Field(description="Engineer or lead responsible for delivery")
    deadline: str = Field(description="Target completion date or sprint milestone")
    priority: str = Field(description="Priority level: Critical, High, Medium, or Low")
    status: str = Field(description="Current delivery status, e.g., Completed, In-Progress, Delayed")


class MilestoneItem(BaseModel):
    milestone_name: str = Field(description="Milestone name, e.g., Milestone 1: Architecture & Schema")
    timeline: str = Field(description="Timeline window, e.g., Weeks 1-2")
    key_deliverables: List[str] = Field(description="Key deliverables planned for this milestone")


class ScopeBoundaries(BaseModel):
    in_scope: List[str] = Field(description="Features, tasks, and systems explicitly included in scope")
    out_of_scope: List[str] = Field(description="Items, features, or platforms explicitly excluded")


class TeamRole(BaseModel):
    name: str = Field(description="Full name of the team member")
    role: str = Field(description="Job title or role on the project")
    primary_responsibilities: str = Field(description="Summary of core ownership areas")


class ScopeReport(BaseModel):
    project_name: str = Field(description="Official name or codename of the project")
    executive_summary: str = Field(description="High-level summary of the modernization initiative")
    core_objectives: List[str] = Field(description="Measurable business and engineering objectives")
    scope_boundaries: ScopeBoundaries = Field(description="In-scope and out-of-scope technical boundaries")
    milestones: List[MilestoneItem] = Field(description="Chronological project milestones")
    key_deliverables: List[DeliverableItem] = Field(description="Extracted granular deliverables")
    team_roles: List[TeamRole] = Field(description="Identified project team members and their assignments")
    source_citations: List[str] = Field(description="Source document files cited during extraction")


# =====================================================================
# Scope Extraction Agent Implementation
# =====================================================================

class ScopeExtractionAgent:
    """
    Extracts project scope, deliverables, milestones, and team ownership
    from indexed project documentation using grounded semantic retrieval.
    """

    TARGETED_QUERIES = [
        "Project Nexus executive summary high-level goals and business objectives",
        "in-scope technical deliverables and explicit out-of-scope boundaries",
        "project schedule 8-week milestone roadmap delivery timelines and target dates",
        "engineering team roles technical lead assignees and resource allocation",
    ]

    def __init__(
        self,
        retriever: DocumentRetriever,
        llm_client: Optional[BaseLLMClient] = None,
        reports_dir: Optional[str] = None,
        save_reports: Optional[bool] = None,
    ):
        """
        Initializes the Scope Extraction Agent.

        Args:
            retriever (DocumentRetriever): RAG retrieval pipeline connected to ChromaDB.
            llm_client (BaseLLMClient, optional): LLM client satisfying the BaseLLMClient interface.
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

    def extract_scope(self, print_to_terminal: bool = True) -> ScopeReport:
        """
        Runs the full scope extraction pipeline:
        1. Targeted multi-query context retrieval.
        2. Prompt generation with grounded context.
        3. LLM JSON generation.
        4. Pydantic schema validation.
        5. Report saving and terminal summary.

        Args:
            print_to_terminal (bool): Whether to print executive summary to terminal.

        Returns:
            ScopeReport: Validated Pydantic model with extracted project scope data.
        """
        logger.info("Starting Scope & Deliverable Extraction...")

        # 1. Retrieve grounded context
        retrieval = self._retrieve_grounded_context()
        context_block = retrieval["context_block"]
        sources = retrieval["sources"]

        if not context_block:
            raise RuntimeError(
                "No relevant project context retrieved from vector store. "
                "Ensure documents are ingested before running scope analysis."
            )

        logger.info(f"Retrieved {retrieval['chunk_count']} unique chunks across sources: {sources}")

        # 2. Prepare System & User Prompts
        system_instruction = (
            "You are a Senior Project Intelligence Agent. Analyze the provided project documentation "
            "excerpts and extract a comprehensive, accurate Project Scope & Deliverable Report.\n"
            "STRICT FACTUAL GROUNDING RULES:\n"
            "1. Extract ONLY facts supported by the provided citations.\n"
            "2. Do NOT invent dates, names, or deliverables.\n"
            "3. If details are not explicitly stated, mark them as 'Not Specified'.\n"
            "4. Return a valid JSON object matching the requested schema."
        )

        user_prompt = f"""
Analyze the following cited project documentation extracts and produce a complete Project Scope & Deliverables Report.

GROUNDED DOCUMENTATION CONTEXT:
======================================================================
{context_block}
======================================================================

EXTRACTION REQUIREMENTS:
1. Extract ALL identified project milestones and sprint phases mentioned in the context.
2. Extract 8 to 15 key deliverables across all core modules (Auth, Database, Core APIs, Integrations, Testing), specifying their module, owner, deadline, priority, and status.
3. Extract all team members identified in the text with their roles and responsibilities.
4. Extract explicit in-scope items and out-of-scope boundaries.

REQUIRED JSON SCHEMA STRUCTURE:
{{
  "project_name": "string",
  "executive_summary": "string",
  "core_objectives": ["string", ...],
  "scope_boundaries": {{
    "in_scope": ["string", ...],
    "out_of_scope": ["string", ...]
  }},
  "milestones": [
    {{
      "milestone_name": "string",
      "timeline": "string",
      "key_deliverables": ["string", ...]
    }}
  ],
  "key_deliverables": [
    {{
      "title": "string",
      "module": "string",
      "owner": "string",
      "deadline": "string",
      "priority": "Critical|High|Medium|Low",
      "status": "string"
    }}
  ],
  "team_roles": [
    {{
      "name": "string",
      "role": "string",
      "primary_responsibilities": "string"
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
        scope_report = ScopeReport.model_validate(raw_json)

        # 5. Save JSON report to disk if configured
        if self.save_reports:
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            output_file = self.reports_dir / "scope_report.json"
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(scope_report.model_dump_json(indent=2))
            logger.info(f"Scope report saved to: {output_file.resolve()}")
        else:
            logger.info("Report saving skipped (SAVE_REPORTS=false).")

        # 6. Display human-readable terminal summary if requested
        if print_to_terminal:
            self.print_summary(scope_report)

        return scope_report

    def print_summary(self, report: ScopeReport):
        """Prints a clean, executive terminal summary of the scope extraction report."""
        print("\n" + "=" * 76)
        print(f"📋 PROJECT SCOPE & DELIVERABLE INTELLIGENCE REPORT")
        print(f"   Project: {report.project_name}")
        print("=" * 76)

        print("\n📌 EXECUTIVE SUMMARY:")
        print(f"   {report.executive_summary}")

        print("\n🎯 CORE OBJECTIVES:")
        for obj in report.core_objectives:
            print(f"   • {obj}")

        print("\n🛡️ SCOPE BOUNDARIES:")
        print("   [In-Scope Deliverables]:")
        for item in report.scope_boundaries.in_scope[:5]:
            print(f"     ✓ {item}")
        if len(report.scope_boundaries.in_scope) > 5:
            print(f"     ... and {len(report.scope_boundaries.in_scope) - 5} more items.")

        print("   [Out-of-Scope Exclusions]:")
        for item in report.scope_boundaries.out_of_scope[:4]:
            print(f"     ✗ {item}")

        print("\n🗓️ PROJECT MILESTONES & ROADMAP:")
        for m in report.milestones:
            print(f"   • {m.milestone_name} ({m.timeline})")
            for d in m.key_deliverables[:2]:
                print(f"       - {d}")

        print("\n👥 TEAM ROLES & RESPONSIBILITIES:")
        for role in report.team_roles:
            print(f"   • {role.name} - {role.role} | Ownership: {role.primary_responsibilities}")

        print("\n📦 KEY EXTRACTED DELIVERABLES (SAMPLE):")
        for d in report.key_deliverables[:6]:
            print(f"   • [{d.priority.upper()}] {d.title} ({d.module})")
            print(f"       Assignee: {d.owner} | Target: {d.deadline} | Status: {d.status}")

        print("\n📚 SOURCE CITATIONS:")
        for src in report.source_citations:
            print(f"   📄 {src}")

        print("\n💾 Full report persisted to: reports/scope_report.json")
        print("=" * 76 + "\n")
