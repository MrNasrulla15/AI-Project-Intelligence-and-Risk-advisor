"""
Risk Detection & Delivery Forecasting Agent.
Analyzes sprint velocity performance, identifies technical and delivery risks,
and forecasts schedule slippage using grounded retrieval and Pydantic validation.
"""

import json
from typing import List
from pydantic import BaseModel, Field

from backend.agents.base_agent import BaseProjectAgent


# =====================================================================
# Pydantic Schemas for Strict Data Validation
# =====================================================================

class RiskItem(BaseModel):
    risk_id: str = Field(description="Unique risk identifier, e.g., RISK-01, RISK-02")
    title: str = Field(description="Concise summary title of the risk")
    category: str = Field(description="Category: Technical, Schedule, External Dependency, or Resource")
    severity: str = Field(description="Severity rating: Critical, High, Medium, or Low")
    likelihood: str = Field(description="Likelihood rating: High, Medium, or Low")
    impact_analysis: str = Field(description="Concrete operational or engineering impact on project deliverables")
    mitigation_strategy: str = Field(description="Recommended or enacted corrective mitigation action")
    source_reference: str = Field(description="Document source citation where this risk was discovered")


class DeliveryForecast(BaseModel):
    current_sprint: str = Field(description="Current sprint being analyzed, e.g., Sprint 3")
    planned_velocity: int = Field(description="Planned velocity in story points")
    actual_velocity: int = Field(description="Actual completed velocity in story points")
    velocity_deficit_percentage: float = Field(description="Percentage deficit between planned and actual")
    schedule_variance_days: int = Field(description="Estimated slippage or schedule extension in days")
    forecasted_completion_impact: str = Field(description="Forecast of downstream milestone impact")
    confidence_level: str = Field(description="Confidence rating of the forecast: High, Medium, or Low")


class RiskForecastReport(BaseModel):
    project_name: str = Field(description="Official project name")
    overall_risk_status: str = Field(description="Overall project risk status: Critical, High, Moderate, or Low")
    executive_summary: str = Field(description="Executive summary of the risk posture and delivery velocity")
    identified_risks: List[RiskItem] = Field(description="Comprehensive list of identified project risks")
    delivery_forecast: DeliveryForecast = Field(description="Quantitative delivery velocity and schedule forecast")
    immediate_recommendations: List[str] = Field(description="Actionable engineering recommendations to recover schedule")
    source_citations: List[str] = Field(description="Source documents cited during risk discovery")


# =====================================================================
# Risk Detection Agent Implementation
# =====================================================================

class RiskDetectionAgent(BaseProjectAgent):
    """
    Analyzes sprint delivery velocity, identifies technical and operational risks,
    and forecasts schedule slippage based on documented team performance.
    """

    RETRIEVAL_TOP_K: int = 4

    TARGETED_QUERIES = [
        "latest current sprint planned velocity actual story points completed recovery status and schedule slippage",
        "database storage migration outage caching infrastructure scaling and reliability risk",
        "security audit credentials secrets management API contract rate limits and third-party integrations",
        "team capacity resource availability QA testing release readiness and CI pipeline",
    ]

    def detect_risks(self, print_to_terminal: bool = True) -> RiskForecastReport:
        """
        Runs the full risk detection and delivery forecasting pipeline and saves `risk_report.json`.

        Args:
            print_to_terminal (bool): Whether to print executive summary to terminal.

        Returns:
            RiskForecastReport: Validated Pydantic model with detected risks and forecast.
        """
        self.logger.info("Starting Risk Detection & Delivery Forecasting...")

        retrieval = self._retrieve_grounded_context()
        context_block = retrieval["context_block"]
        sources = retrieval["sources"]

        if not context_block:
            raise RuntimeError(
                "No relevant project context retrieved from vector store. "
                "Ensure documents are ingested before running risk analysis."
            )

        self.logger.info(f"Retrieved {retrieval['chunk_count']} unique chunks across sources: {sources}")

        # 2. Prepare System & User Prompts
        system_instruction = (
            "You are a Senior Technical Delivery Analyst. Analyze the provided project documentation "
            "excerpts to identify concrete remaining risks, evaluate latest sprint velocity performance, "
            "and forecast schedule impact.\n"
            "STRICT FACTUAL & TEMPORAL GROUNDING RULES:\n"
            "1. Extract ONLY facts supported by the provided citations.\n"
            "2. Always prioritize the MOST RECENT sprint/status update for velocity, slippage, and overall status "
            "(if a newer report confirms sprint recovery or mitigated risks, reflect the latest numbers and keep only "
            "unresolved or watchlist risks).\n"
            "3. Set schedule_variance_days to 0 when the latest status confirms the release is recovered / on track.\n"
            "4. Return a valid JSON object matching the requested schema."
        )

        user_prompt = f"""
Analyze the following cited project documentation extracts and produce a comprehensive Risk Detection & Delivery Forecasting Report.

GROUNDED DOCUMENTATION CONTEXT:
======================================================================
{context_block}
======================================================================

EXTRACTION REQUIREMENTS:
1. Extract 3 to 8 concrete unresolved or watchlist risks spanning Technical, Schedule, External Dependency, and Resource categories (omit risks explicitly confirmed closed/mitigated in newer sprint reports).
2. Ground velocity metrics strictly in the LATEST sprint reported (current_sprint, planned_velocity, actual_velocity, velocity_deficit_percentage, and remaining schedule_variance_days).
3. Evaluate the forecasted impact on upcoming release milestones.
4. Formulate 3 to 6 actionable priority engineering recommendations.

REQUIRED JSON SCHEMA STRUCTURE:
{{
  "project_name": "string",
  "overall_risk_status": "Critical|High|Moderate|Low",
  "executive_summary": "string",
  "identified_risks": [
    {{
      "risk_id": "RISK-01",
      "title": "string",
      "category": "Technical|Schedule|External Dependency|Resource",
      "severity": "Critical|High|Medium|Low",
      "likelihood": "High|Medium|Low",
      "impact_analysis": "string",
      "mitigation_strategy": "string",
      "source_reference": "string"
    }}
  ],
  "delivery_forecast": {{
    "current_sprint": "string (latest active/reported sprint)",
    "planned_velocity": 0,
    "actual_velocity": 0,
    "velocity_deficit_percentage": 0.0,
    "schedule_variance_days": 0,
    "forecasted_completion_impact": "string",
    "confidence_level": "High|Medium|Low"
  }},
  "immediate_recommendations": ["string", ...],
  "source_citations": {json.dumps(sources)}
}}

Return ONLY valid JSON.
"""

        risk_report = self._generate_validated_report(
            schema_cls=RiskForecastReport,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            sources=sources,
        )
        self._save_json_report(risk_report, "risk_report.json")

        if print_to_terminal:
            self.print_summary(risk_report)

        return risk_report

    def print_summary(self, report: RiskForecastReport):
        """Prints a clean, executive terminal summary of the risk report."""
        print("\n" + "=" * 76)
        print(f"⚠️ PROJECT RISK & DELIVERY FORECASTING REPORT")
        print(f"   Project: {report.project_name} | Overall Status: [{report.overall_risk_status.upper()}]")
        print("=" * 76)

        print("\n📌 EXECUTIVE SUMMARY:")
        print(f"   {report.executive_summary}")

        print("\n📈 DELIVERY VELOCITY & SCHEDULE FORECAST:")
        vf = report.delivery_forecast
        print(f"   • Current Sprint:          {vf.current_sprint}")
        print(f"   • Planned Velocity:        {vf.planned_velocity} Story Points")
        print(f"   • Actual Completed:        {vf.actual_velocity} Story Points")
        print(f"   • Velocity Deficit:        {vf.velocity_deficit_percentage:.1f}%")
        print(f"   • Schedule Slippage:       +{vf.schedule_variance_days} Days")
        print(f"   • Forecast Confidence:     {vf.confidence_level}")
        print(f"   • Downstream Impact:       {vf.forecasted_completion_impact}")

        print("\n🚨 IDENTIFIED RISKS BREAKDOWN:")
        for r in report.identified_risks:
            print(f"\n   [{r.risk_id}] {r.title}")
            print(f"       Category:   {r.category} | Severity: {r.severity.upper()} | Likelihood: {r.likelihood}")
            print(f"       Impact:     {r.impact_analysis}")
            print(f"       Mitigation: {r.mitigation_strategy}")
            print(f"       Source:     {r.source_reference}")

        print("\n💡 IMMEDIATE CORRECTIVE RECOMMENDATIONS:")
        for rec in report.immediate_recommendations:
            print(f"   ✓ {rec}")

        print("\n📚 SOURCE CITATIONS:")
        for src in report.source_citations:
            print(f"   📄 {src}")

        print("\n💾 Full report persisted to: reports/risk_report.json")
        print("=" * 76 + "\n")
