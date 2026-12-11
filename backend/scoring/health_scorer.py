"""
Project Health Scoring Module.
Computes an auditable 0-100 project health score with dimension-wise breakdown
across Scope Clarity, Timeline & Risk Exposure, and Blocker Load using
deterministic rules derived from extracted Pydantic intelligence reports.
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

from backend.config import get_reports_dir
from backend.agents.scope_agent import ScopeReport
from backend.agents.risk_agent import RiskForecastReport
from backend.agents.blocker_agent import BlockerActionReport

logger = logging.getLogger("HealthScorer")


# =====================================================================
# Pydantic Schemas for Health Score Output
# =====================================================================

class DimensionScore(BaseModel):
    dimension: str = Field(description="Health dimension name")
    max_score: float = Field(description="Maximum possible points for this dimension")
    earned_score: float = Field(description="Earned points clamped to [0, max_score]")
    percentage: float = Field(description="Dimension score as a 0-100 percentage")
    status: str = Field(description="Dimension health band: Healthy, At Risk, or Critical")
    deduction_reasons: List[str] = Field(description="Transparent rule-based deduction explanations")


class ProjectHealthReport(BaseModel):
    project_name: str = Field(description="Official project name")
    overall_score: float = Field(description="Total project health score (0-100)")
    health_status: str = Field(description="Overall health classification: Healthy, At Risk, or Critical")
    dimensions: List[DimensionScore] = Field(description="Dimension-wise score breakdown")
    summary_flags: List[str] = Field(description="Top drivers impacting project health")
    report_sources: List[str] = Field(description="Intelligence report files used in calculation")


# =====================================================================
# Deterministic Health Scoring Engine
# =====================================================================

class ProjectHealthScorer:
    """
    Deterministic scoring engine (0-100) evaluating project health across three dimensions:
    1. Scope Clarity (30 pts)
    2. Timeline & Risk Exposure (40 pts)
    3. Blocker & Impediment Load (30 pts)
    """

    UNSPECIFIED_TOKENS = {"", "not specified", "tbd", "none", "n/a", "unknown"}

    RISK_SEVERITY_WEIGHTS = {
        "critical": 4.0,
        "high": 2.5,
        "medium": 1.0,
        "low": 0.5,
    }

    BLOCKER_SEVERITY_WEIGHTS = {
        "critical": 10.0,
        "high": 7.0,
        "medium": 3.5,
        "low": 1.5,
    }

    def __init__(
        self,
        reports_dir: Optional[str] = None,
        save_reports: Optional[bool] = None,
    ):
        """
        Initializes the health scoring engine.

        Args:
            reports_dir (str, optional): Folder containing extracted JSON reports.
                                         Defaults to REPORTS_DIR from .env or 'data/reports'.
            save_reports (bool, optional): Whether to persist health_report.json.
                                           Defaults to SAVE_REPORTS from .env or True.
        """
        self.reports_dir = get_reports_dir(reports_dir)

        if save_reports is not None:
            self.save_reports = save_reports
        else:
            self.save_reports = os.getenv("SAVE_REPORTS", "true").lower() in ("true", "1", "yes")

    @staticmethod
    def _classify_band(percentage: float) -> str:
        """Maps a 0-100 percentage score to Healthy, At Risk, or Critical."""
        if percentage >= 80.0:
            return "Healthy"
        if percentage >= 50.0:
            return "At Risk"
        return "Critical"

    @classmethod
    def _is_missing(cls, value: Optional[str]) -> bool:
        """Checks whether a text field is blank or an unspecified placeholder."""
        return (value or "").strip().lower() in cls.UNSPECIFIED_TOKENS

    def _score_scope_clarity(self, scope: ScopeReport) -> DimensionScore:
        """Scores Scope Clarity out of 30 points based on boundaries, roadmap, roles, and deadlines."""
        max_pts = 30.0
        score = max_pts
        deductions: List[str] = []

        if not scope.core_objectives:
            score -= 6.0
            deductions.append("-6.0 pts: Core objectives are missing.")

        if not scope.scope_boundaries.in_scope:
            score -= 5.0
            deductions.append("-5.0 pts: In-scope deliverables list is empty.")

        if not scope.scope_boundaries.out_of_scope:
            score -= 4.0
            deductions.append("-4.0 pts: Explicit out-of-scope boundaries are undefined.")

        if not scope.milestones:
            score -= 5.0
            deductions.append("-5.0 pts: Project milestones/timeline roadmap not defined.")

        if not scope.team_roles:
            score -= 4.0
            deductions.append("-4.0 pts: Team ownership roles are unassigned.")

        if not scope.key_deliverables:
            score -= 4.0
            deductions.append("-4.0 pts: No granular deliverables extracted.")
        else:
            missing_deadlines = sum(1 for d in scope.key_deliverables if self._is_missing(d.deadline))
            if missing_deadlines > 0:
                penalty = min(6.0, missing_deadlines * 2.0)
                score -= penalty
                deductions.append(
                    f"-{penalty:.1f} pts: {missing_deadlines} key deliverable(s) lack target deadlines."
                )

        earned = round(max(0.0, min(max_pts, score)), 2)
        pct = round((earned / max_pts) * 100.0, 1)
        return DimensionScore(
            dimension="Scope Clarity",
            max_score=max_pts,
            earned_score=earned,
            percentage=pct,
            status=self._classify_band(pct),
            deduction_reasons=deductions or ["No deductions: scope boundaries, roles, and roadmap are well-defined."],
        )

    def _score_timeline_and_risk(self, risk_report: RiskForecastReport) -> DimensionScore:
        """Scores Timeline & Risk Exposure out of 40 points from velocity deficit, slippage, and risks."""
        max_pts = 40.0
        score = max_pts
        deductions: List[str] = []

        vf = risk_report.delivery_forecast
        deficit = max(0.0, float(vf.velocity_deficit_percentage))
        if deficit > 0:
            vel_penalty = round(min(15.0, deficit * 0.35), 2)
            score -= vel_penalty
            deductions.append(
                f"-{vel_penalty:.2f} pts: Sprint velocity deficit of {deficit:.1f}% "
                f"({vf.actual_velocity}/{vf.planned_velocity} pts completed)."
            )

        slippage = max(0, int(vf.schedule_variance_days))
        if slippage > 0:
            slip_penalty = round(min(12.0, slippage * 2.0), 2)
            score -= slip_penalty
            deductions.append(f"-{slip_penalty:.2f} pts: Schedule slippage of +{slippage} day(s).")

        raw_risk_penalty = 0.0
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for item in risk_report.identified_risks:
            sev = item.severity.strip().lower()
            weight = self.RISK_SEVERITY_WEIGHTS.get(sev, 1.0)
            raw_risk_penalty += weight
            if sev in severity_counts:
                severity_counts[sev] += 1

        if raw_risk_penalty > 0:
            capped_risk_penalty = round(min(13.0, raw_risk_penalty), 2)
            score -= capped_risk_penalty
            active_summary = ", ".join(
                f"{cnt} {sev.title()}" for sev, cnt in severity_counts.items() if cnt > 0
            )
            deductions.append(
                f"-{capped_risk_penalty:.2f} pts: {len(risk_report.identified_risks)} identified risks ({active_summary})."
            )

        earned = round(max(0.0, min(max_pts, score)), 2)
        pct = round((earned / max_pts) * 100.0, 1)
        return DimensionScore(
            dimension="Timeline & Risk Exposure",
            max_score=max_pts,
            earned_score=earned,
            percentage=pct,
            status=self._classify_band(pct),
            deduction_reasons=deductions or ["No deductions: sprint velocity on track with minimal risks."],
        )

    def _score_blockers(self, blocker_report: BlockerActionReport) -> DimensionScore:
        """Scores Blocker & Impediment Load out of 30 points from unresolved blockers and action ownership."""
        max_pts = 30.0
        score = max_pts
        deductions: List[str] = []

        blocker_penalty = 0.0
        unresolved_count = 0
        for b in blocker_report.active_blockers:
            status = b.status.strip().lower()
            if status == "resolved":
                continue

            unresolved_count += 1
            base_weight = self.BLOCKER_SEVERITY_WEIGHTS.get(b.severity.strip().lower(), 3.5)
            multiplier = 0.6 if status == "triaged" else 1.0
            blocker_penalty += base_weight * multiplier

        if unresolved_count > 0:
            capped_blocker_penalty = round(min(24.0, blocker_penalty), 2)
            score -= capped_blocker_penalty
            deductions.append(
                f"-{capped_blocker_penalty:.2f} pts: {unresolved_count} unresolved/triaged blocker(s) impacting delivery."
            )

        unowned_actions = sum(
            1 for a in blocker_report.action_items
            if self._is_missing(a.owner) or self._is_missing(a.deadline_or_sprint)
        )
        if unowned_actions > 0:
            action_penalty = round(min(6.0, unowned_actions * 2.0), 2)
            score -= action_penalty
            deductions.append(
                f"-{action_penalty:.2f} pts: {unowned_actions} action item(s) missing owner or deadline."
            )

        earned = round(max(0.0, min(max_pts, score)), 2)
        pct = round((earned / max_pts) * 100.0, 1)
        return DimensionScore(
            dimension="Blocker & Impediment Load",
            max_score=max_pts,
            earned_score=earned,
            percentage=pct,
            status=self._classify_band(pct),
            deduction_reasons=deductions or ["No deductions: zero unresolved blockers and all action items owned."],
        )

    def score_from_models(
        self,
        scope: ScopeReport,
        risk_report: RiskForecastReport,
        blocker_report: BlockerActionReport,
        report_sources: Optional[List[str]] = None,
        print_to_terminal: bool = True,
    ) -> ProjectHealthReport:
        """
        Computes the overall project health report from validated Pydantic intelligence models.

        Args:
            scope (ScopeReport): Extracted project scope report.
            risk_report (RiskForecastReport): Extracted risk and velocity forecast report.
            blocker_report (BlockerActionReport): Extracted blockers and action items report.
            report_sources (List[str], optional): Source report filenames.
            print_to_terminal (bool): Whether to render the formatted summary on stdout.

        Returns:
            ProjectHealthReport: Audited 0-100 project health report.
        """
        dim_scope = self._score_scope_clarity(scope)
        dim_timeline = self._score_timeline_and_risk(risk_report)
        dim_blockers = self._score_blockers(blocker_report)

        dimensions = [dim_scope, dim_timeline, dim_blockers]
        overall = round(sum(d.earned_score for d in dimensions), 2)
        overall_status = self._classify_band(overall)

        summary_flags = [
            f"{d.dimension}: {d.earned_score:.1f}/{d.max_score:.0f} ({d.percentage:.1f}% - {d.status})"
            for d in dimensions
        ]

        health_report = ProjectHealthReport(
            project_name=scope.project_name,
            overall_score=overall,
            health_status=overall_status,
            dimensions=dimensions,
            summary_flags=summary_flags,
            report_sources=report_sources or [
                "scope_report.json",
                "risk_report.json",
                "blocker_report.json",
            ],
        )

        if self.save_reports:
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.reports_dir / "health_report.json"
            out_path.write_text(health_report.model_dump_json(indent=2), encoding="utf-8")
            logger.info(f"Health report saved to: {out_path.resolve()}")

        if print_to_terminal:
            self.print_summary(health_report)

        return health_report

    def compute_health_score(self, print_to_terminal: bool = True) -> ProjectHealthReport:
        """
        Loads extracted JSON reports from `reports_dir` and computes the health score.

        Raises:
            FileNotFoundError: If any required intelligence report JSON is missing.
        """
        required = {
            "scope": self.reports_dir / "scope_report.json",
            "risk": self.reports_dir / "risk_report.json",
            "blocker": self.reports_dir / "blocker_report.json",
        }

        missing = [str(p.name) for p in required.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing required analysis report(s): {', '.join(missing)}. "
                f"Run 'python main.py analyze-all' first to generate them."
            )

        scope = ScopeReport.model_validate(json.loads(required["scope"].read_text(encoding="utf-8")))
        risk = RiskForecastReport.model_validate(json.loads(required["risk"].read_text(encoding="utf-8")))
        blocker = BlockerActionReport.model_validate(json.loads(required["blocker"].read_text(encoding="utf-8")))

        return self.score_from_models(
            scope=scope,
            risk_report=risk,
            blocker_report=blocker,
            report_sources=[p.name for p in required.values()],
            print_to_terminal=print_to_terminal,
        )

    def print_summary(self, report: ProjectHealthReport) -> None:
        """Prints a clear, auditable executive health scorecard."""
        badge = {"Healthy": "🟢", "At Risk": "🟡", "Critical": "🔴"}.get(report.health_status, "⚪")

        print("\n" + "=" * 76)
        print(f"🩺 PROJECT HEALTH SCORECARD — {report.project_name}")
        print(f"   Overall Score: {report.overall_score:.2f} / 100.0  |  Status: {badge} {report.health_status.upper()}")
        print("=" * 76)

        for dim in report.dimensions:
            dim_badge = {"Healthy": "🟢", "At Risk": "🟡", "Critical": "🔴"}.get(dim.status, "⚪")
            print(
                f"\n📊 {dim.dimension}: {dim.earned_score:.2f} / {dim.max_score:.0f} "
                f"({dim.percentage:.1f}%)  [{dim_badge} {dim.status}]"
            )
            for reason in dim.deduction_reasons:
                print(f"   • {reason}")

        print(f"\n📚 Scored Using: {', '.join(report.report_sources)}")
        if self.save_reports:
            print("💾 Full report persisted to: reports/health_report.json")
        print("=" * 76 + "\n")
