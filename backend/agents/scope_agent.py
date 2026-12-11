"""
Scope and Deliverables Extraction Agent.
Extracts project scope, roadmap milestones, granular deliverables, and team ownership
from technical documentation using multi-query semantic retrieval and Pydantic validation.
"""

import json
from typing import List
from pydantic import BaseModel, Field

from backend.agents.base_agent import BaseProjectAgent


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
    project_name: str = Field(description="Short official name or codename of the project")
    project_title: str = Field(
        default="",
        description="Full descriptive project title in one concise line (without repeating project_name)",
    )
    executive_summary: str = Field(description="High-level summary of the initiative")
    core_objectives: List[str] = Field(description="Measurable business and engineering objectives")
    scope_boundaries: ScopeBoundaries = Field(description="In-scope and out-of-scope technical boundaries")
    milestones: List[MilestoneItem] = Field(description="Chronological project milestones")
    key_deliverables: List[DeliverableItem] = Field(description="Extracted granular deliverables")
    team_roles: List[TeamRole] = Field(description="Identified project team members and their assignments")
    source_citations: List[str] = Field(description="Source document files cited during extraction")


# =====================================================================
# Scope Extraction Agent Implementation
# =====================================================================

class ScopeExtractionAgent(BaseProjectAgent):
    """
    Extracts project scope, deliverables, milestones, and team ownership
    from indexed project documentation using grounded semantic retrieval.
    """

    TARGETED_QUERIES = [
        "project name codename full title executive summary goals and business objectives",
        "in-scope technical deliverables and explicit out-of-scope boundaries",
        "project milestone roadmap delivery timelines and target dates",
        "engineering team roles technical lead assignees and resource allocation",
    ]

    def extract_scope(self, print_to_terminal: bool = True) -> ScopeReport:
        """
        Runs the full scope extraction pipeline and saves `scope_report.json`.

        Args:
            print_to_terminal (bool): Whether to print executive summary to terminal.

        Returns:
            ScopeReport: Validated Pydantic model with extracted project scope data.
        """
        self.logger.info("Starting Scope & Deliverable Extraction...")

        retrieval = self._retrieve_grounded_context()
        context_block = retrieval["context_block"]
        sources = retrieval["sources"]

        if not context_block:
            raise RuntimeError(
                "No relevant project context retrieved from vector store. "
                "Ensure documents are ingested before running scope analysis."
            )

        self.logger.info(f"Retrieved {retrieval['chunk_count']} unique chunks across sources: {sources}")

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
1. Extract the short `project_name` (or codename) and the full one-line `project_title` explicitly stated in the documents (without repeating `project_name` inside `project_title`).
2. Extract ALL identified project milestones and sprint phases mentioned in the context.
3. Extract 8 to 15 key deliverables across all core modules/workstreams mentioned, specifying their module, owner, deadline, priority, and status.
4. Extract all team members identified in the text with their roles and responsibilities.
5. Extract explicit in-scope items and out-of-scope boundaries.

REQUIRED JSON SCHEMA STRUCTURE:
{{
  "project_name": "string",
  "project_title": "string",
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

        scope_report = self._generate_validated_report(
            schema_cls=ScopeReport,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            sources=sources,
        )
        self._save_json_report(scope_report, "scope_report.json")

        if print_to_terminal:
            self.print_summary(scope_report)

        return scope_report

    def print_summary(self, report: ScopeReport):
        """Prints a clean, executive terminal summary of the scope extraction report."""
        print("\n" + "=" * 76)
        print(f"📋 PROJECT SCOPE & DELIVERABLE INTELLIGENCE REPORT")
        print(f"   Project: {report.project_name}")
        if report.project_title:
            print(f"   Title:   {report.project_title}")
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
