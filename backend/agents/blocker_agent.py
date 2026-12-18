"""
Blocker & Action Item Identification Agent.
Identifies active impediments, architectural consensus decisions, and action items
with assigned owners and verification criteria using grounded semantic retrieval.
"""

import json
from typing import List
from pydantic import BaseModel, Field

from backend.agents.base_agent import BaseProjectAgent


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

class BlockerIdentificationAgent(BaseProjectAgent):
    """
    Identifies active delivery blockers, architectural decisions, and action items
    from meeting notes and project backlogs using grounded semantic retrieval.
    """

    RETRIEVAL_TOP_K: int = 4

    TARGETED_QUERIES = [
        "active open blockers pending approvals remaining watchlist impediments",
        "blocker resolution completed migration database scaling load test verification status recovered",
        "architectural decisions technical consensus engineering debates and API contracts",
        "assigned action items owners target deadlines sprint commitments and verification criteria",
    ]

    def identify_blockers(self, print_to_terminal: bool = True) -> BlockerActionReport:
        """
        Runs the full blocker and action item identification pipeline and saves `blocker_report.json`.

        Args:
            print_to_terminal (bool): Whether to print executive summary to terminal.

        Returns:
            BlockerActionReport: Validated Pydantic model with blockers, decisions, and action items.
        """
        self.logger.info("Starting Blocker & Action Item Identification...")

        retrieval = self._retrieve_grounded_context()
        context_block = retrieval["context_block"]
        sources = retrieval["sources"]

        if not context_block:
            raise RuntimeError(
                "No relevant project context retrieved from vector store. "
                "Ensure documents are ingested before running blocker analysis."
            )

        self.logger.info(f"Retrieved {retrieval['chunk_count']} unique chunks across sources: {sources}")

        # 2. Prepare System & User Prompts
        system_instruction = (
            "You are a Senior Technical Delivery Lead. Analyze the provided engineering meeting notes, "
            "sprint progress reports, and task backlogs to extract blockers, architectural decisions, "
            "and concrete action items.\n"
            "STRICT FACTUAL & TEMPORAL GROUNDING RULES:\n"
            "1. Extract ONLY facts supported by the provided citations.\n"
            "2. Check if any newer sprint/status report closes or resolves an earlier blocker; if so, set its "
            "status strictly to \"Resolved\" (keep only unresolved items as \"Active\" or \"Triaged\").\n"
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
1. Extract critical blockers and reflect their CURRENT lifecycle status ("Active", "Triaged", or "Resolved" if later updates verify closure/mitigation).
2. Extract key architectural decisions or resolved engineering consensus from the documentation.
3. Extract 4 to 10 concrete assigned action items with owners, deadlines, and verification criteria.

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

        blocker_report = self._generate_validated_report(
            schema_cls=BlockerActionReport,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            sources=sources,
        )
        self._save_json_report(blocker_report, "blocker_report.json")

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
