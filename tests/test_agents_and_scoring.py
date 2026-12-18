"""End-to-end tests for deterministic health scoring, LLM failover/security, doc synthesis, and chat guardrails."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.agents.base_agent import BaseProjectAgent
from backend.agents.blocker_agent import ActionItem, BlockerActionReport, BlockerItem
from backend.agents.chat_assistant import ProjectChatAssistant
from backend.agents.doc_agent import DocumentationGenerationAgent, GeneratedDocsReport
from backend.agents.llm_client import GeminiClient
from backend.agents.risk_agent import DeliveryForecast, RiskForecastReport, RiskItem
from backend.agents.scope_agent import DeliverableItem, MilestoneItem, ScopeBoundaries, ScopeReport, TeamRole
from backend.config import get_reports_dir
from backend.scoring.health_scorer import ProjectHealthScorer


class _StubRetriever:
    """Deterministic stub retriever for offline unit testing of chat guardrails."""

    def __init__(self, has_context: bool = False):
        self.has_context = has_context

    def retrieve(self, query: str, top_k: int = 5, similarity_threshold: float = 0.25):
        if not self.has_context:
            return {"results": [], "context_block": "", "has_relevant_context": False}
        return {
            "results": [{"metadata": {"source_file": "Sprint_Report.docx", "chunk_index": 0}, "text": "Sprint 3 velocity 26/40."}],
            "context_block": "[Source: Sprint_Report.docx | Chunk 0]\nSprint 3 velocity 26/40.",
            "has_relevant_context": True,
        }


class _CountingStubLLM:
    def __init__(self):
        self.calls = 0

    def generate_json(self, prompt: str, system_instruction: str = "", temperature: float = 0.1):
        self.calls += 1
        return {"answer": "Stub grounded response.", "citations": ["Sprint_Report.docx"], "is_grounded": True}


class TestAgentsAndScoring(unittest.TestCase):
    """Validates health scoring math, GeminiClient failover/header auth, DocAgent exports, and Chat gates."""

    def _build_synthetic_models(self, deficit: float = 0.0, slippage: int = 0, risk_count: int = 0, blocker_count: int = 0):
        scope = ScopeReport(
            project_name="Synthetic Control",
            project_title="Clean Delivery Control",
            executive_summary="Clean delivery.",
            core_objectives=["Deliver v1"],
            scope_boundaries=ScopeBoundaries(in_scope=["API"], out_of_scope=["Mobile"]),
            milestones=[MilestoneItem(milestone_name="M1", timeline="Week 1", key_deliverables=["API"])],
            key_deliverables=[
                DeliverableItem(
                    title="Core API", module="API", owner="Ananya Rao", deadline="Week 2", priority="High", status="Completed"
                )
            ],
            team_roles=[TeamRole(name="Ananya Rao", role="Lead", primary_responsibilities="APIs")],
            source_citations=["Project_Proposal.pdf"],
        )
        risks = [
            RiskItem(
                risk_id=f"R-{i}", title="Heavy Risk", category="Technical", severity="Critical",
                likelihood="High", impact_analysis="Delay", mitigation_strategy="Mitigate", source_reference="Sprint_Report.docx",
            )
            for i in range(risk_count)
        ]
        risk_report = RiskForecastReport(
            project_name="Synthetic Control",
            overall_risk_status="Low" if not risks else "Critical",
            executive_summary="Forecast summary.",
            identified_risks=risks,
            delivery_forecast=DeliveryForecast(
                current_sprint="Sprint 4",
                planned_velocity=40,
                actual_velocity=int(40 * (1 - deficit / 100.0)),
                velocity_deficit_percentage=deficit,
                schedule_variance_days=slippage,
                forecasted_completion_impact="None" if slippage == 0 else "Delayed",
                confidence_level="High",
            ),
            immediate_recommendations=["Keep testing"],
            source_citations=["Sprint_Report.docx"],
        )
        blockers = [
            BlockerItem(
                blocker_id=f"B-{i}", title="Critical Blocker", impacted_module="DB", severity="Critical",
                status="Active", owner_or_reporter="Rajesh Iyer", resolution_path="Fix", source_reference="Meeting_Notes.txt",
            )
            for i in range(blocker_count)
        ]
        blocker_report = BlockerActionReport(
            project_name="Synthetic Control",
            triage_summary="Triage summary.",
            active_blockers=blockers,
            architectural_decisions=[],
            action_items=[
                ActionItem(
                    action_id="ACT-1", task_description="Verify API", owner="Sneha Patel",
                    deadline_or_sprint="Sprint 4", priority="High", verification_criteria="All tests pass",
                )
            ],
            source_citations=["Meeting_Notes.txt"],
        )
        return scope, risk_report, blocker_report

    def test_health_scorer_baseline_clamping_and_live_reports(self) -> None:
        scorer = ProjectHealthScorer(save_reports=False)

        # Clean baseline must score exact 100.0 Healthy
        scope, risk_rep, blk_rep = self._build_synthetic_models()
        clean = scorer.score_from_models(scope, risk_rep, blk_rep, print_to_terminal=False)
        self.assertEqual(clean.overall_score, 100.0)
        self.assertEqual(clean.health_status, "Healthy")

        # Severe overload must clamp every dimension cleanly >= 0.0
        s_bad, r_bad, b_bad = self._build_synthetic_models(deficit=90.0, slippage=20, risk_count=12, blocker_count=8)
        bad = scorer.score_from_models(s_bad, r_bad, b_bad, print_to_terminal=False)
        self.assertGreaterEqual(bad.overall_score, 0.0)
        self.assertEqual(bad.health_status, "Critical")
        for dim in bad.dimensions:
            self.assertGreaterEqual(dim.earned_score, 0.0)
            self.assertLessEqual(dim.earned_score, dim.max_score)

        # Existing Project Nexus reports on disk (if generated)
        reports_dir = get_reports_dir()
        if (reports_dir / "scope_report.json").is_file():
            nexus = ProjectHealthScorer(reports_dir=str(reports_dir), save_reports=False).compute_health_score(
                print_to_terminal=False
            )
            self.assertGreaterEqual(nexus.overall_score, 0.0)
            self.assertLessEqual(nexus.overall_score, 100.0)
            self.assertEqual(len(nexus.dimensions), 3)

    def test_gemini_client_header_auth_and_fast_failover(self) -> None:
        client = GeminiClient(
            api_key="dummy-test-key-not-secret",
            model_name="gemini-3.5-flash-lite",
            fallback_model="gemini-3.1-flash-lite",
            cooldown_seconds=300.0,
        )
        seen_calls = []

        def fake_post(url, json=None, headers=None):
            seen_calls.append((url, headers))
            req = httpx.Request("POST", url)
            if "gemini-3.5-flash-lite" in url:
                resp = httpx.Response(503, request=req)
                raise httpx.HTTPStatusError("503 Unavailable", request=req, response=resp)
            return httpx.Response(
                200,
                request=req,
                json={"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]},
            )

        client._http_client.post = fake_post
        out = client.generate_json("Return ok")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(seen_calls), 2)
        for url, headers in seen_calls:
            self.assertNotIn("key=", url)
            self.assertEqual(headers.get("x-goog-api-key"), "dummy-test-key-not-secret")
        # Cooled model must now be demoted behind healthy model
        self.assertEqual(client._get_ordered_models()[0], "gemini-3.1-flash-lite")

    def test_doc_agent_deterministic_exports_and_schema(self) -> None:
        reports_dir = get_reports_dir()
        docs_path = reports_dir / "generated_docs.json"
        if not docs_path.is_file():
            self.skipTest("generated_docs.json not present yet.")

        report = GeneratedDocsReport.model_validate(json.loads(docs_path.read_text(encoding="utf-8")))
        self.assertGreaterEqual(len(report.user_stories), 5)
        self.assertGreaterEqual(len(report.risk_register), 5)
        self.assertGreaterEqual(len(report.action_items), 5)
        for rr in report.risk_register:
            self.assertTrue(rr.mitigation_plan.strip())
            self.assertTrue(rr.contingency_plan.strip())

        with tempfile.TemporaryDirectory() as tmp:
            agent = DocumentationGenerationAgent(
                retriever=_StubRetriever(), llm_client=_CountingStubLLM(), reports_dir=tmp, save_reports=False
            )
            md = agent._render_markdown(report)
            self.assertIn("Agile User Stories", md)
            self.assertIn("Formal Risk Register", md)
            self.assertIn("Structured Action Items", md)

            rr_csv = Path(tmp) / "risk_register.csv"
            act_csv = Path(tmp) / "action_items.csv"
            agent._write_risk_register_csv(report, rr_csv)
            agent._write_action_items_csv(report, act_csv)
            self.assertIn("Mitigation_Plan", rr_csv.read_text(encoding="utf-8"))
            self.assertIn("Verification_Criteria", act_csv.read_text(encoding="utf-8"))

    def test_chat_assistant_preflight_ood_gate_makes_zero_llm_calls(self) -> None:
        with tempfile.TemporaryDirectory() as empty_reports:
            llm = _CountingStubLLM()
            assistant = ProjectChatAssistant(
                retriever=_StubRetriever(has_context=False),
                llm_client=llm,
                reports_dir=empty_reports,
            )
            refusal = assistant.ask("Who won the FIFA World Cup in 2022?", print_to_terminal=False)
            self.assertFalse(refusal.is_grounded)
            self.assertEqual(refusal.citations, [])
            self.assertEqual(llm.calls, 0)

    def test_chat_citation_verification_and_abstention_traceability(self) -> None:
        class _MixedCiteLLM:
            def generate_json(self, prompt: str, system_instruction: str = "", temperature: float = 0.1):
                return {
                    "answer": "Velocity recovered per Sprint_Report.docx.",
                    "citations": ["Sprint_Report.docx", "fabricated_unretrieved_file.pdf"],
                    "is_grounded": True,
                }

        class _AbstainWithLeakedCiteLLM:
            def generate_json(self, prompt: str, system_instruction: str = "", temperature: float = 0.1):
                return {
                    "answer": "This detail is not present in the uploaded documents.",
                    "citations": ["Sprint_Report.docx"],
                    "is_grounded": False,
                }

        with tempfile.TemporaryDirectory() as empty_reports:
            assistant = ProjectChatAssistant(
                retriever=_StubRetriever(has_context=True),
                llm_client=_MixedCiteLLM(),
                reports_dir=empty_reports,
            )
            res = assistant.ask("What is Sprint 3 velocity?", print_to_terminal=False)
            self.assertTrue(res.is_grounded)
            self.assertEqual(res.citations, ["Sprint_Report.docx (Chunk 0)"])

            abstaining = ProjectChatAssistant(
                retriever=_StubRetriever(has_context=True),
                llm_client=_AbstainWithLeakedCiteLLM(),
                reports_dir=empty_reports,
            )
            abs_res = abstaining.ask("What is the unknown budget figure?", print_to_terminal=False)
            self.assertFalse(abs_res.is_grounded)
            self.assertEqual(abs_res.citations, [])

    def test_base_agent_filters_unretrieved_source_citations(self) -> None:
        class _SourceReportLLM:
            def generate_json(self, prompt: str, system_instruction: str = "", temperature: float = 0.1):
                return {
                    "project_name": "Synthetic",
                    "project_title": "Test",
                    "executive_summary": "Summary",
                    "core_objectives": ["Goal"],
                    "scope_boundaries": {"in_scope": ["API"], "out_of_scope": []},
                    "milestones": [],
                    "key_deliverables": [],
                    "team_roles": [],
                    "source_citations": ["Project_Proposal.pdf", "hallucinated.txt"],
                }

        class _AgentImpl(BaseProjectAgent):
            def print_summary(self, report):
                pass

        with tempfile.TemporaryDirectory() as empty_reports:
            agent = _AgentImpl(
                retriever=_StubRetriever(has_context=False),
                llm_client=_SourceReportLLM(),
                reports_dir=empty_reports,
                save_reports=False,
            )
            validated = agent._generate_validated_report(
                ScopeReport,
                "sys",
                "user",
                sources=["Project_Proposal.pdf"],
            )
            self.assertEqual(validated.source_citations, ["Project_Proposal.pdf"])


if __name__ == "__main__":
    unittest.main()
