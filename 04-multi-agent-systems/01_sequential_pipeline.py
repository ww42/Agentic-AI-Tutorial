"""
Module 4 -- Example 1: Sequential Loan Processing Pipeline
===========================================================

This script demonstrates how to use Google ADK's **SequentialAgent** to build
a multi-step loan underwriting pipeline.  Four specialised agents execute in
order, each building on the analysis produced by the previous one:

    1. Document Verification Agent  -- checks application completeness
    2. Credit Analysis Agent        -- evaluates creditworthiness
    3. Risk Assessment Agent        -- assigns a risk category
    4. Decision Agent               -- makes the final recommendation

Key ADK concepts illustrated:
    - ``SequentialAgent`` for ordered multi-agent execution
    - Per-agent ``instruction`` prompts for domain specialisation
    - Shared session **state** as the communication channel between agents
    - ``FunctionTool`` wrappers for Python callables
    - ``InMemoryRunner`` for local execution without a server

Financial Services context:
    We process sample loan applications from ``utils.fsi_data``.  In
    production these agents would call real credit-bureau APIs, document
    verification services, and risk-model endpoints.  Here we use lightweight
    tool functions that simulate those calls so the tutorial runs offline.
"""

from __future__ import annotations

import asyncio
import json
import sys
import os

# ---------------------------------------------------------------------------
# Ensure the repository root is on sys.path so that ``utils`` is importable
# when running the script directly (e.g. ``python 04-multi-agent-systems/...``).
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from google.adk.agents import Agent, SequentialAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

from utils.fsi_data import SAMPLE_LOAN_APPLICATIONS
from utils.helpers import ensure_gcp_auth, print_event, console

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = "gemini-2.5-flash"
APP_NAME = "loan_processing_pipeline"
USER_ID = "loan_officer_01"
SESSION_ID = "session_loan_pipeline_001"

# =========================================================================
# Tool Functions
# =========================================================================
# Each agent in the pipeline has one or more *tools* -- plain Python functions
# that the LLM can call.  ADK wraps these automatically using ``FunctionTool``
# when you pass them to an Agent's ``tools`` parameter.
#
# Important: every tool function that needs to read or write shared state must
# accept a ``tool_context`` parameter (the ADK ``ToolContext`` object).  The
# session state lives at ``tool_context.state``.
# =========================================================================


def verify_documents(
    app_id: str,
    applicant: str,
    loan_type: str,
    amount_requested: float,
    annual_revenue: float,
    credit_score: int,
    years_in_business: int,
    collateral_value: float,
    industry: str,
    debt_to_income: float,
) -> dict:
    """Verify that a loan application has all required documents and data fields.

    This simulates a document-verification service.  In production this would
    call an OCR/document-AI pipeline to validate uploaded PDFs, bank statements,
    tax returns, etc.

    Args:
        app_id: The unique application identifier.
        applicant: Name of the applicant or business entity.
        loan_type: Type of loan requested (e.g. commercial_real_estate).
        amount_requested: Dollar amount requested.
        annual_revenue: Applicant's annual revenue.
        credit_score: Applicant's credit score.
        years_in_business: Number of years in operation.
        collateral_value: Value of pledged collateral.
        industry: Industry sector of the applicant.
        debt_to_income: Debt-to-income ratio.

    Returns:
        A dict with verification status and any missing items.
    """
    # --- Simulate validation logic ---
    missing_items: list[str] = []

    if amount_requested <= 0:
        missing_items.append("Valid loan amount")
    if annual_revenue <= 0:
        missing_items.append("Annual revenue documentation")
    if credit_score <= 0:
        missing_items.append("Credit score report")
    if collateral_value <= 0 and loan_type == "commercial_real_estate":
        missing_items.append("Collateral appraisal")

    is_complete = len(missing_items) == 0

    verification_result = {
        "app_id": app_id,
        "applicant": applicant,
        "verification_status": "COMPLETE" if is_complete else "INCOMPLETE",
        "missing_items": missing_items,
        "documents_checked": [
            "business_license",
            "tax_returns_3yr",
            "bank_statements_12mo",
            "collateral_appraisal",
            "personal_guarantee",
        ],
        "loan_type": loan_type,
        "amount_requested": amount_requested,
        "annual_revenue": annual_revenue,
        "credit_score": credit_score,
        "years_in_business": years_in_business,
        "collateral_value": collateral_value,
        "industry": industry,
        "debt_to_income": debt_to_income,
    }

    return verification_result


def evaluate_credit(
    app_id: str,
    credit_score: int,
    annual_revenue: float,
    debt_to_income: float,
    years_in_business: int,
) -> dict:
    """Evaluate the creditworthiness of a loan applicant.

    Simulates a credit-bureau lookup and internal scoring model.  In
    production this would call Experian/Equifax/TransUnion APIs plus any
    proprietary scoring engine.

    Args:
        app_id: The unique application identifier.
        credit_score: Applicant's FICO or equivalent score.
        annual_revenue: Applicant's annual revenue.
        debt_to_income: Debt-to-income ratio (0.0 -- 1.0).
        years_in_business: Years in business.

    Returns:
        A dict containing the credit grade, limits, and flags.
    """
    # --- Determine credit grade ---
    if credit_score >= 750:
        grade = "A"
    elif credit_score >= 700:
        grade = "B+"
    elif credit_score >= 680:
        grade = "B"
    elif credit_score >= 650:
        grade = "C+"
    elif credit_score >= 620:
        grade = "C"
    else:
        grade = "D"

    # --- Determine DTI assessment ---
    if debt_to_income < 0.30:
        dti_assessment = "Excellent -- low leverage"
    elif debt_to_income < 0.40:
        dti_assessment = "Acceptable -- moderate leverage"
    elif debt_to_income < 0.50:
        dti_assessment = "Elevated -- close monitoring recommended"
    else:
        dti_assessment = "High -- significant default risk"

    # --- Max recommended exposure ---
    revenue_multiplier = {"A": 0.40, "B+": 0.35, "B": 0.30, "C+": 0.25, "C": 0.20, "D": 0.10}
    max_exposure = round(annual_revenue * revenue_multiplier.get(grade, 0.10), 2)

    credit_report = {
        "app_id": app_id,
        "credit_score": credit_score,
        "credit_grade": grade,
        "dti_ratio": debt_to_income,
        "dti_assessment": dti_assessment,
        "years_in_business": years_in_business,
        "max_recommended_exposure": max_exposure,
        "flags": [],
    }

    # --- Add flags ---
    if years_in_business < 3:
        credit_report["flags"].append("Limited operating history (< 3 years)")
    if debt_to_income > 0.50:
        credit_report["flags"].append("Debt-to-income exceeds 50%")
    if credit_score < 650:
        credit_report["flags"].append("Below-average credit score")

    return credit_report


def assess_risk(
    app_id: str,
    amount_requested: float,
    credit_grade: str,
    collateral_value: float,
    industry: str,
    dti_ratio: float,
    max_recommended_exposure: float,
    flags: list[str],
) -> dict:
    """Assess the overall risk of a loan application.

    Combines credit analysis output with collateral and industry data to
    produce a risk category and loss-given-default estimate.

    Args:
        app_id: The unique application identifier.
        amount_requested: Dollar amount requested.
        credit_grade: Credit grade from the credit analysis step.
        collateral_value: Appraised value of pledged collateral.
        industry: Industry sector.
        dti_ratio: Debt-to-income ratio.
        max_recommended_exposure: Maximum recommended exposure from credit analysis.
        flags: Any flags raised during credit analysis.

    Returns:
        A dict containing risk category, LTV, LGD estimate, and conditions.
    """
    # --- Loan-to-value ---
    ltv = round(amount_requested / collateral_value, 2) if collateral_value > 0 else 999.0

    # --- Industry risk modifier ---
    high_risk_industries = {"Hospitality", "Restaurants", "Retail", "Construction"}
    moderate_risk_industries = {"Agriculture", "Transportation", "Manufacturing"}
    industry_risk = (
        "HIGH" if industry in high_risk_industries
        else "MODERATE" if industry in moderate_risk_industries
        else "LOW"
    )

    # --- Composite risk score (simplified) ---
    risk_points = 0
    grade_points = {"A": 0, "B+": 1, "B": 2, "C+": 3, "C": 4, "D": 6}
    risk_points += grade_points.get(credit_grade, 5)

    if ltv > 0.90:
        risk_points += 3
    elif ltv > 0.75:
        risk_points += 1

    if industry_risk == "HIGH":
        risk_points += 2
    elif industry_risk == "MODERATE":
        risk_points += 1

    if dti_ratio > 0.50:
        risk_points += 2
    elif dti_ratio > 0.40:
        risk_points += 1

    if amount_requested > max_recommended_exposure:
        risk_points += 2

    risk_points += len(flags)

    # --- Map to category ---
    if risk_points <= 2:
        risk_category = "LOW"
        lgd_estimate = 0.10
    elif risk_points <= 5:
        risk_category = "MODERATE"
        lgd_estimate = 0.25
    elif risk_points <= 8:
        risk_category = "HIGH"
        lgd_estimate = 0.45
    else:
        risk_category = "VERY HIGH"
        lgd_estimate = 0.65

    # --- Conditions ---
    conditions: list[str] = []
    if ltv > 0.80:
        conditions.append("Require additional collateral or reduce loan amount")
    if amount_requested > max_recommended_exposure:
        conditions.append(
            f"Loan amount (${amount_requested:,.0f}) exceeds recommended max "
            f"(${max_recommended_exposure:,.0f}). Consider reducing."
        )
    if industry_risk == "HIGH":
        conditions.append(f"Industry ({industry}) is high-risk. Require enhanced monitoring.")
    if len(flags) > 0:
        conditions.append("Address credit flags before final approval")

    risk_assessment = {
        "app_id": app_id,
        "risk_category": risk_category,
        "risk_points": risk_points,
        "ltv_ratio": ltv,
        "industry_risk": industry_risk,
        "lgd_estimate_pct": round(lgd_estimate * 100, 1),
        "exceeds_max_exposure": amount_requested > max_recommended_exposure,
        "conditions": conditions,
    }

    return risk_assessment


def make_decision(
    app_id: str,
    risk_category: str,
    credit_grade: str,
    ltv_ratio: float,
    exceeds_max_exposure: bool,
    conditions: list[str],
    amount_requested: float,
    risk_points: int,
) -> dict:
    """Produce a final loan decision based on all preceding analyses.

    Args:
        app_id: The unique application identifier.
        risk_category: Overall risk category (LOW, MODERATE, HIGH, VERY HIGH).
        credit_grade: Credit grade (A through D).
        ltv_ratio: Loan-to-value ratio.
        exceeds_max_exposure: Whether the amount exceeds recommended exposure.
        conditions: List of conditions from the risk assessment.
        amount_requested: Original requested amount.
        risk_points: Composite risk score.

    Returns:
        A dict with the decision, reasoning, and any stipulations.
    """
    # --- Decision logic ---
    if risk_category == "LOW" and not exceeds_max_exposure:
        decision = "APPROVED"
        stipulations = conditions if conditions else ["Standard documentation only"]
    elif risk_category == "MODERATE":
        decision = "APPROVED_WITH_CONDITIONS"
        stipulations = conditions + ["Senior underwriter review required"]
    elif risk_category == "HIGH":
        if credit_grade in ("A", "B+") and ltv_ratio < 0.85:
            decision = "APPROVED_WITH_CONDITIONS"
            stipulations = conditions + [
                "Executive committee review required",
                "Quarterly financial reporting mandatory",
            ]
        else:
            decision = "REFERRED_TO_COMMITTEE"
            stipulations = conditions + [
                "Full committee review required",
                "Additional collateral documentation needed",
            ]
    else:  # VERY HIGH
        decision = "DENIED"
        stipulations = conditions + ["Risk exceeds institutional appetite"]

    final_decision = {
        "app_id": app_id,
        "decision": decision,
        "risk_category": risk_category,
        "credit_grade": credit_grade,
        "amount_requested": amount_requested,
        "risk_points": risk_points,
        "stipulations": stipulations,
    }

    return final_decision


# =========================================================================
# Agent Definitions
# =========================================================================
# Each agent has:
#   - A unique ``name`` (used for logging and state namespacing)
#   - A ``model`` (the Gemini model to use)
#   - An ``instruction`` (the system prompt that defines the agent's role)
#   - A list of ``tools`` (Python functions the agent can invoke)
#
# The agents do NOT know about each other directly.  They communicate
# exclusively through the shared session state that ADK maintains.
# =========================================================================

doc_verification_agent = Agent(
    name="doc_verifier",
    model=MODEL_ID,
    instruction="""You are a Document Verification Specialist at a commercial bank.

Your job is to review loan applications for completeness and verify that all
required supporting documents are present.

When you receive a loan application you MUST call the ``verify_documents`` tool
with ALL of the application fields. After receiving the tool's result,
summarise the verification outcome clearly, noting:
  - Whether the application is COMPLETE or INCOMPLETE
  - Which documents were checked
  - Any missing items that need to be supplied

Always output a structured summary so the next agent in the pipeline can
proceed with confidence.  Begin your summary with "DOCUMENT VERIFICATION REPORT".""",
    tools=[verify_documents],
)

credit_analysis_agent = Agent(
    name="credit_analyst",
    model=MODEL_ID,
    instruction="""You are a Senior Credit Analyst at a commercial bank.

You evaluate the creditworthiness of loan applicants.  You will receive a
document verification summary from the previous step.  Extract the relevant
financial data (credit score, annual revenue, debt-to-income, years in
business) and call the ``evaluate_credit`` tool.

After receiving the credit evaluation, produce a clear CREDIT ANALYSIS REPORT
that includes:
  - The assigned credit grade and what it means
  - The debt-to-income assessment
  - The maximum recommended loan exposure
  - Any credit flags that were raised

Begin your report with "CREDIT ANALYSIS REPORT".""",
    tools=[evaluate_credit],
)

risk_assessment_agent = Agent(
    name="risk_assessor",
    model=MODEL_ID,
    instruction="""You are a Risk Assessment Officer at a commercial bank.

You evaluate the overall risk profile of loan applications by combining credit
analysis with collateral, industry, and exposure data.  You will receive the
credit analysis from the previous step.

Call the ``assess_risk`` tool with the relevant parameters from the application
and the credit analysis.

After receiving the risk assessment, produce a RISK ASSESSMENT REPORT that
includes:
  - The risk category (LOW / MODERATE / HIGH / VERY HIGH)
  - The loan-to-value ratio and what it means
  - The industry risk classification
  - The estimated loss-given-default percentage
  - Any conditions that must be met

Begin your report with "RISK ASSESSMENT REPORT".""",
    tools=[assess_risk],
)

decision_agent = Agent(
    name="decision_maker",
    model=MODEL_ID,
    instruction="""You are the Chief Lending Officer making the final loan decision.

You have access to all upstream analyses: document verification, credit
analysis, and risk assessment.  Your role is to synthesise these into a final
decision.

Call the ``make_decision`` tool with the relevant parameters gathered from
previous reports.

After receiving the decision, produce a clear FINAL LOAN DECISION that
includes:
  - The decision: APPROVED, APPROVED_WITH_CONDITIONS, REFERRED_TO_COMMITTEE,
    or DENIED
  - A brief justification citing the key factors
  - Any stipulations the borrower must fulfil
  - A summary recommendation

Begin your report with "FINAL LOAN DECISION".  End with your sign-off as
Chief Lending Officer.""",
    tools=[make_decision],
)

# =========================================================================
# Sequential Pipeline Assembly
# =========================================================================
# ``SequentialAgent`` executes its ``sub_agents`` list in order.  Each agent
# receives the full conversation history (including the outputs of all prior
# agents), so context flows naturally through the pipeline.
# =========================================================================

loan_pipeline = SequentialAgent(
    name="loan_processing_pipeline",
    sub_agents=[
        doc_verification_agent,
        credit_analysis_agent,
        risk_assessment_agent,
        decision_agent,
    ],
    description=(
        "A sequential pipeline that processes loan applications through four "
        "stages: document verification, credit analysis, risk assessment, and "
        "final decision."
    ),
)


# =========================================================================
# Runner
# =========================================================================
async def process_loan_application(application: dict) -> None:
    """Run a single loan application through the full pipeline.

    Args:
        application: A loan application dict (from ``SAMPLE_LOAN_APPLICATIONS``).
    """
    console.rule(f"[bold blue]Processing Application: {application['app_id']}[/bold blue]")
    console.print(f"  Applicant   : {application['applicant']}")
    console.print(f"  Loan Type   : {application['loan_type']}")
    console.print(f"  Amount      : ${application['amount_requested']:,.0f}")
    console.print(f"  Credit Score: {application['credit_score']}")
    console.print(f"  DTI Ratio   : {application['debt_to_income']:.0%}")
    console.print()

    # Create an InMemoryRunner for the pipeline.
    # InMemoryRunner stores session state in memory -- perfect for tutorials
    # and testing.  In production you would use a persistent session store.
    runner = InMemoryRunner(
        agent=loan_pipeline,
        app_name=APP_NAME,
    )

    # Build the user message.  We serialise the full application as JSON so
    # the first agent (doc_verifier) can parse all fields.
    user_message = (
        f"Please process the following loan application through the full "
        f"underwriting pipeline:\n\n"
        f"```json\n{json.dumps(application, indent=2)}\n```"
    )

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=user_message)],
    )

    # Run the pipeline and stream events.  Each agent's output will appear
    # as a separate event with the agent's name as the ``author``.
    session_id = f"session_{application['app_id']}"
    console.print("[dim]Starting pipeline...[/dim]\n")

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        print_event(event)

    console.rule("[bold green]Pipeline Complete[/bold green]")
    console.print()


# =========================================================================
# Main
# =========================================================================
async def main() -> None:
    """Process all sample loan applications sequentially."""
    ensure_gcp_auth()

    console.print(
        "\n[bold]Module 4 -- Sequential Loan Processing Pipeline[/bold]\n"
        "This demo passes each loan application through four agents in order:\n"
        "  1. Document Verification\n"
        "  2. Credit Analysis\n"
        "  3. Risk Assessment\n"
        "  4. Final Decision\n"
    )

    # Process each sample application.  You could also process just one:
    #     await process_loan_application(SAMPLE_LOAN_APPLICATIONS[0])
    for application in SAMPLE_LOAN_APPLICATIONS:
        await process_loan_application(application)


if __name__ == "__main__":
    asyncio.run(main())
