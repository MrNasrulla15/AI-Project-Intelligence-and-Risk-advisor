"""
Documentation Generation Agent.
Synthesizes formal Agile User Stories, a Risk Register, and Structured Action Items
from ingested project documentation using grounded semantic retrieval and Pydantic validation.
"""

import csv
import json
from pathlib import Path
from typing import List
from pydantic import BaseModel, Field

from backend.agents.base_agent import BaseProjectAgent


# =====================================================================
# Pydantic Schemas for Strict Data Validation
# =====================================================================

class UserStoryItem(BaseModel):
    story_id: str = Field(description="Unique story identifier, e.g., US-01")
    module: str = Field(description="Project module, e.g., Authentication, Database, Core APIs")
    title: str = Field(description="Concise feature or capability title")
    story_statement: str = Field(description="Standard format: As a <role>, I want <goal>, so that <benefit>.")
    acceptance_criteria: List[str] = Field(description="Testable pass/fail acceptance criteria")
    priority: str = Field(description="Priority rating: Critical, High, Medium, or Low")
    source_citation: str = Field(description="Document source supporting this user story")


class RiskRegisterEntry(BaseModel):
    risk_id: str = Field(description="Unique register ID, e.g., RR-01")
    risk_title: str = Field(description="Summary title of the risk")
    category: str = Field(description="Category: Technical, Schedule, External Dependency, or Resource")
    probability: str = Field(description="Likelihood of occurrence: High, Medium, or Low")
    impact: str = Field(description="Impact severity: Critical, High, Medium, or Low")
    risk_score: str = Field(description="Combined severity rating: Critical, High, Medium, or Low")
    mitigation_plan: str = Field(description="Proactive steps taken before occurrence to reduce likelihood or impact")
    contingency_plan: str = Field(description="Reactive fallback plan if the risk materializes")
    owner: str = Field(description="Responsible team member or lead")
    status: str = Field(description="Current status: Open, Mitigating, or Closed")
    source_citation: str = Field(description="Document source supporting this risk entry")


class ActionItemEntry(BaseModel):
    action_id: str = Field(description="Unique action identifier, e.g., ACT-01")
    action_description: str = Field(description="Clear, executable action item")
    owner: str = Field(description="Assigned owner responsible for completion")
    target_deadline: str = Field(description="Target sprint, milestone, or date")
    priority: str = Field(description="Priority rating: Critical, High, Medium, or Low")
    status: str = Field(description="Current status: Pending, In Progress, or Completed")
    verification_criteria: str = Field(description="Concrete criteria verifying completion")
    source_citation: str = Field(description="Document source supporting this action item")


class GeneratedDocsReport(BaseModel):
    project_name: str = Field(description="Official project name")
    generated_summary: str = Field(description="Brief executive summary of generated documentation coverage")
    user_stories: List[UserStoryItem] = Field(description="Generated Agile user stories with acceptance criteria")
    risk_register: List[RiskRegisterEntry] = Field(description="Formal risk register entries")
    action_items: List[ActionItemEntry] = Field(description="Structured list of project action items")
    source_citations: List[str] = Field(description="Unique source documents cited")


# =====================================================================
# Documentation Generation Agent Implementation
# =====================================================================

class DocumentationGenerationAgent(BaseProjectAgent):
    """
    Generates formal User Stories, a Risk Register, and Structured Action Items
    from indexed project documents and renders JSON, Markdown, and CSV views.
    """

    TARGETED_QUERIES = [
        "core product features user requirements authentication APIs database caching and testing deliverables",
        "technical risks schedule slippage database outages third-party dependencies and resource constraints",
        "engineering action items sprint commitments migration tasks schema handoffs and owners",
    ]
    RETRIEVAL_TOP_K = 4

    def _load_existing_intelligence_summary(self) -> str:
        """
        Loads previously extracted JSON reports (scope, risk, blocker) if present
        to enrich synthesized user stories and risk registers without extra retrieval cost.
        """
        report_files = ("scope_report.json", "risk_report.json", "blocker_report.json")
        summaries = []

        for filename in report_files:
            path = self.reports_dir / filename
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    summaries.append(f"--- Existing Intelligence ({filename}) ---\n{json.dumps(data, indent=2)}")
                except Exception as exc:
                    self.logger.warning(f"Skipping unreadable report '{filename}': {exc}")

        return "\n\n".join(summaries)

    def _render_markdown(self, report: GeneratedDocsReport) -> str:
        """Deterministically formats the validated report into a clean Markdown document."""
        lines = [
            f"# {report.project_name} — Generated Project Documentation",
            "",
            f"**Summary:** {report.generated_summary}",
            "",
            f"**Grounded Sources:** {', '.join(report.source_citations)}",
            "",
            "---",
            "",
            "## 1. Agile User Stories",
            "",
        ]

        for story in report.user_stories:
            lines.extend([
                f"### {story.story_id}: {story.title} `[{story.priority}]`",
                f"- **Module:** {story.module}",
                f"- **Story:** {story.story_statement}",
                "- **Acceptance Criteria:**",
            ])
            for ac in story.acceptance_criteria:
                lines.append(f"  - [ ] {ac}")
            lines.append(f"- **Source:** `{story.source_citation}`")
            lines.append("")

        lines.extend([
            "---",
            "",
            "## 2. Formal Risk Register",
            "",
            "| ID | Risk | Category | Prob. | Impact | Score | Owner | Status | Mitigation Plan | Contingency Plan |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])

        for r in report.risk_register:
            lines.append(
                f"| {r.risk_id} | {r.risk_title} | {r.category} | {r.probability} | "
                f"{r.impact} | {r.risk_score} | {r.owner} | {r.status} | "
                f"{r.mitigation_plan} | {r.contingency_plan} |"
            )

        lines.extend([
            "",
            "---",
            "",
            "## 3. Structured Action Items",
            "",
            "| ID | Action Description | Owner | Target Deadline | Priority | Status | Verification Criteria |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])

        for act in report.action_items:
            lines.append(
                f"| {act.action_id} | {act.action_description} | {act.owner} | "
                f"{act.target_deadline} | {act.priority} | {act.status} | {act.verification_criteria} |"
            )

        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _write_csv(headers: List[str], rows: List[List[str]], csv_path: Path) -> None:
        """Writes rows with headers to a UTF-8 CSV file."""
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)

    def _write_risk_register_csv(self, report: GeneratedDocsReport, csv_path: Path) -> None:
        """Writes the validated risk register entries to a UTF-8 CSV file."""
        headers = [
            "Risk_ID",
            "Risk_Title",
            "Category",
            "Probability",
            "Impact",
            "Risk_Score",
            "Owner",
            "Status",
            "Mitigation_Plan",
            "Contingency_Plan",
            "Source_Citation",
        ]
        rows = [
            [
                r.risk_id, r.risk_title, r.category, r.probability, r.impact,
                r.risk_score, r.owner, r.status, r.mitigation_plan,
                r.contingency_plan, r.source_citation,
            ]
            for r in report.risk_register
        ]
        self._write_csv(headers, rows, csv_path)

    def _write_action_items_csv(self, report: GeneratedDocsReport, csv_path: Path) -> None:
        """Writes the validated structured action items to a UTF-8 CSV file."""
        headers = [
            "Action_ID",
            "Action_Description",
            "Owner",
            "Target_Deadline",
            "Priority",
            "Status",
            "Verification_Criteria",
            "Source_Citation",
        ]
        rows = [
            [
                a.action_id, a.action_description, a.owner, a.target_deadline,
                a.priority, a.status, a.verification_criteria, a.source_citation,
            ]
            for a in report.action_items
        ]
        self._write_csv(headers, rows, csv_path)

    def generate_docs(self, print_to_terminal: bool = True) -> GeneratedDocsReport:
        """
        Synthesizes User Stories, Risk Register, and Action Items from project context.

        Args:
            print_to_terminal (bool): Whether to display a formatted summary on stdout.

        Returns:
            GeneratedDocsReport: Validated Pydantic documentation bundle.
        """
        self.logger.info("Starting Formal Documentation Generation...")

        retrieval = self._retrieve_grounded_context()
        context_block = retrieval["context_block"]
        sources = retrieval["sources"]

        if not context_block:
            raise RuntimeError(
                "No relevant project context retrieved from vector store. "
                "Ensure documents are ingested before generating documentation."
            )

        existing_intel = self._load_existing_intelligence_summary()
        self.logger.info(f"Retrieved {retrieval['chunk_count']} unique chunks across sources: {sources}")

        system_instruction = (
            "You are a Senior Technical Delivery Lead and Agile Documentation Architect. "
            "Synthesize formal, audit-ready User Stories, a Risk Register, and Structured Action Items "
            "strictly from the provided project documentation and intelligence summaries.\n"
            "STRICT GROUNDING RULES:\n"
            "1. Every story, risk, owner, and action item MUST trace directly to the provided context.\n"
            "2. Distinguish clearly between Mitigation Plan (proactive prevention before risk occurs) "
            "and Contingency Plan (reactive fallback if the risk triggers).\n"
            "3. Include concrete, testable acceptance criteria for every user story.\n"
            "4. Return ONLY valid JSON matching the required schema."
        )

        intel_section = (
            f"\nEXISTING EXTRACTED INTELLIGENCE:\n{'=' * 70}\n{existing_intel}\n{'=' * 70}\n"
            if existing_intel
            else ""
        )

        user_prompt = f"""
Synthesize formal project documentation from the following grounded citations and extracted reports.

GROUNDED DOCUMENTATION CONTEXT:
======================================================================
{context_block}
======================================================================
{intel_section}
GENERATION REQUIREMENTS:
1. Generate 6 to 8 Agile User Stories spanning core modules (Authentication, Database/Caching, Core APIs, Third-Party Integrations, Testing/Release), each with 2-3 testable acceptance criteria.
2. Generate 5 to 8 formal Risk Register entries with distinct proactive Mitigation Plans and reactive Contingency Plans, clear owners, and severity ratings.
3. Generate 5 to 8 structured Action Items with owners, deadlines, priority, status, and verification criteria.

REQUIRED JSON SCHEMA STRUCTURE:
{{
  "project_name": "string",
  "generated_summary": "string",
  "user_stories": [
    {{
      "story_id": "US-01",
      "module": "string",
      "title": "string",
      "story_statement": "As a <role>, I want <capability>, so that <benefit>.",
      "acceptance_criteria": ["string", ...],
      "priority": "Critical|High|Medium|Low",
      "source_citation": "string"
    }}
  ],
  "risk_register": [
    {{
      "risk_id": "RR-01",
      "risk_title": "string",
      "category": "Technical|Schedule|External Dependency|Resource",
      "probability": "High|Medium|Low",
      "impact": "Critical|High|Medium|Low",
      "risk_score": "Critical|High|Medium|Low",
      "mitigation_plan": "string",
      "contingency_plan": "string",
      "owner": "string",
      "status": "Open|Mitigating|Closed",
      "source_citation": "string"
    }}
  ],
  "action_items": [
    {{
      "action_id": "ACT-01",
      "action_description": "string",
      "owner": "string",
      "target_deadline": "string",
      "priority": "Critical|High|Medium|Low",
      "status": "Pending|In Progress|Completed",
      "verification_criteria": "string",
      "source_citation": "string"
    }}
  ],
  "source_citations": {json.dumps(sources)}
}}

Return ONLY valid JSON.
"""

        docs_report = self._generate_validated_report(
            schema_cls=GeneratedDocsReport,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            sources=sources,
        )

        if self._save_json_report(docs_report, "generated_docs.json"):
            md_path = self.reports_dir / "project_documentation.md"
            md_path.write_text(self._render_markdown(docs_report), encoding="utf-8")

            self._write_risk_register_csv(docs_report, self.reports_dir / "risk_register.csv")
            self._write_action_items_csv(docs_report, self.reports_dir / "action_items.csv")
            self.logger.info(f"Documentation artifacts saved in: {self.reports_dir.resolve()}")

        if print_to_terminal:
            self.print_summary(docs_report)

        return docs_report

    def print_summary(self, report: GeneratedDocsReport) -> None:
        """Prints a concise terminal overview of generated documentation artifacts."""
        print("\n" + "=" * 76)
        print("📝 GENERATED PROJECT DOCUMENTATION SUITE")
        print(f"   Project: {report.project_name}")
        print("=" * 76)

        print("\n📌 SUMMARY:")
        print(f"   {report.generated_summary}")

        print(f"\n📘 GENERATED USER STORIES ({len(report.user_stories)} Total):")
        for story in report.user_stories[:5]:
            print(f"   [{story.story_id} | {story.priority.upper()}] {story.title} ({story.module})")
            print(f"       {story.story_statement}")
            print(f"       Criteria: {len(story.acceptance_criteria)} checks | Source: {story.source_citation}")
        if len(report.user_stories) > 5:
            print(f"   ... and {len(report.user_stories) - 5} more stories in exported docs.")

        print(f"\n🛡️ FORMAL RISK REGISTER ({len(report.risk_register)} Entries):")
        for risk in report.risk_register[:5]:
            print(
                f"   [{risk.risk_id} | {risk.risk_score.upper()}] {risk.risk_title} "
                f"(Owner: {risk.owner} | Status: {risk.status})"
            )
            print(f"       Mitigation:  {risk.mitigation_plan}")
            print(f"       Contingency: {risk.contingency_plan}")

        print(f"\n✅ STRUCTURED ACTION ITEMS ({len(report.action_items)} Items):")
        for act in report.action_items[:5]:
            print(
                f"   [{act.action_id} | {act.priority.upper()}] {act.action_description} "
                f"-> {act.owner} ({act.target_deadline})"
            )

        print("\n💾 Exported Deliverables:")
        print("   • JSON Canonical:    reports/generated_docs.json")
        print("   • Markdown Spec:     reports/project_documentation.md")
        print("   • CSV Risk Register: reports/risk_register.csv")
        print("   • CSV Action Items:  reports/action_items.csv")
        print("=" * 76 + "\n")
