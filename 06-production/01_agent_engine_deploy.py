"""
Module 6 – File 1: Deploying an ADK Agent to Vertex AI Agent Engine
====================================================================

This script demonstrates the full deployment lifecycle for a financial
advisory agent:

    1. Define the agent locally (with FSI-specific tools and instructions).
    2. Wrap it in an AdkApp and deploy to Vertex AI Agent Engine.
    3. Create a session and query the deployed agent.
    4. Update the agent in-place when requirements change.
    5. Clean up resources.

Prerequisites
-------------
- Python >= 3.10
- google-cloud-aiplatform >= 1.74.0
- google-adk >= 1.2.0
- Authenticated GCP credentials (`gcloud auth application-default login`)
- GOOGLE_CLOUD_PROJECT environment variable set

IMPORTANT: This file is an *educational walkthrough*.  Each section is
designed to be read and understood, then run step-by-step.  In a real
production pipeline you would automate these steps via CI/CD (e.g., Cloud
Build or GitHub Actions).
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# 0. Environment setup
# ---------------------------------------------------------------------------
# In production, these values come from your CI/CD environment, Terraform
# variables, or Secret Manager -- never hard-code them.

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")

# Staging vs. production is determined by which project/location pair you
# target.  A common FSI pattern is to use separate GCP projects:
#   - fsi-agents-dev      (developer sandboxes)
#   - fsi-agents-staging   (integration testing)
#   - fsi-agents-prod      (client-facing)

print(f"Target project : {PROJECT_ID}")
print(f"Target location: {LOCATION}")


# ============================================================================
# STEP 1 -- Define the Agent Locally
# ============================================================================
# We create a financial advisory agent that can look up stock prices,
# calculate portfolio metrics, and screen for AML red flags.  The tools
# are intentionally simple (backed by mock data) so this tutorial runs
# without paid market-data subscriptions.

def get_stock_price(ticker: str) -> dict:
    """Fetch the current price for a stock ticker.

    In production this would call a licensed market-data API (e.g.,
    Bloomberg B-PIPE, Refinitiv, or a vendor REST API).  For the
    tutorial we use the mock helper from utils/fsi_data.py.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL", "JPM").

    Returns:
        A dict with keys: ticker, price, change_pct, currency, timestamp.
    """
    # Import here so the module-level import doesn't fail if someone
    # runs this file outside the repo root.
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from utils.fsi_data import get_stock_price as _get_price
    return _get_price(ticker)


def calculate_portfolio_risk(portfolio_description: str) -> dict:
    """Perform a simplified portfolio risk assessment.

    In production this tool would:
    - Accept a portfolio ID, not free text.
    - Call an internal risk engine (VaR, CVaR, stress tests).
    - Return structured risk metrics with confidence intervals.

    For the tutorial we return illustrative hard-coded values.

    Args:
        portfolio_description: Free-text description of the portfolio.

    Returns:
        A dict with sample risk metrics.
    """
    return {
        "portfolio": portfolio_description,
        "value_at_risk_95": "$47,200",
        "max_drawdown": "-12.4%",
        "sharpe_ratio": 1.35,
        "beta_to_sp500": 1.08,
        "concentration_risk": "MEDIUM — top 2 holdings represent 38% of NAV",
        "note": (
            "These are illustrative values.  A production implementation "
            "would integrate with your firm's risk engine via a gRPC or "
            "REST internal API."
        ),
    }


def check_transaction_compliance(transaction_details: str) -> dict:
    """Screen a transaction for basic compliance red flags.

    A production version would integrate with your AML/KYC platform
    (e.g., Actimize, Featurespace) and return real screening results.

    Args:
        transaction_details: Free-text description of the transaction.

    Returns:
        A dict with compliance screening results.
    """
    # Simple keyword-based heuristic for demonstration purposes.
    red_flag_keywords = [
        "structuring", "smurfing", "shell company",
        "high-risk jurisdiction", "politically exposed",
    ]
    flags_found = [
        kw for kw in red_flag_keywords
        if kw in transaction_details.lower()
    ]
    return {
        "transaction": transaction_details,
        "red_flags_detected": flags_found if flags_found else ["none"],
        "risk_score": "HIGH" if flags_found else "LOW",
        "recommendation": (
            "Escalate to compliance officer for manual review."
            if flags_found
            else "No immediate red flags.  Standard monitoring applies."
        ),
        "note": (
            "Production systems must use certified AML screening engines "
            "and maintain auditable decision trails."
        ),
    }


# ---------------------------------------------------------------------------
# Build the ADK Agent object
# ---------------------------------------------------------------------------
# google.adk.agents.Agent is the standard ADK class for defining an agent.
# It takes a model, an instruction (system prompt), and a list of tool
# functions.

from google.adk.agents import Agent  # noqa: E402

FSI_ADVISOR_INSTRUCTION = """\
You are a senior financial advisory agent deployed by a wealth management
firm.  Your responsibilities include:

1. **Market Data** -- Retrieve current stock prices when asked.
2. **Portfolio Analysis** -- Assess risk metrics and provide actionable
   insights on a client's portfolio.
3. **Compliance Screening** -- Flag transactions that may violate AML or
   KYC regulations.

Guidelines you MUST follow:
- Always disclose that you are an AI agent, not a licensed financial advisor.
- Never guarantee future returns or performance.
- When in doubt about compliance, recommend escalation to a human
  compliance officer.
- Cite the data source for any numbers you provide.
- Use clear, professional language appropriate for institutional clients.
"""

fsi_advisor_agent = Agent(
    name="fsi_advisor",
    model="gemini-2.5-flash",
    instruction=FSI_ADVISOR_INSTRUCTION,
    tools=[
        get_stock_price,
        calculate_portfolio_risk,
        check_transaction_compliance,
    ],
    # In production you might also set:
    #   generate_content_config=types.GenerateContentConfig(
    #       temperature=0.2,          # Lower temperature for factual accuracy
    #       max_output_tokens=2048,   # Cap output length for cost control
    #   ),
)

print("\nAgent defined locally:")
print(f"  Name       : {fsi_advisor_agent.name}")
print(f"  Model      : {fsi_advisor_agent.model}")
print(f"  Tools      : {[t.__name__ for t in fsi_advisor_agent.tools]}")


# ============================================================================
# STEP 2 -- Deploy to Vertex AI Agent Engine
# ============================================================================
# Agent Engine provides a managed runtime.  Deploying is a two-step process:
#   a) Wrap the Agent in an AdkApp.
#   b) Call agent_engines.create() to push it to the cloud.
#
# NOTE: The code below requires real GCP credentials and an active project
# with the Vertex AI API enabled.  When running as a tutorial without GCP
# access, read through the code and comments -- we guard the actual API
# calls behind an environment-variable check.

import vertexai  # noqa: E402
from vertexai import agent_engines  # noqa: E402

def deploy_agent() -> "agent_engines.AgentEngine | None":
    """Deploy the FSI advisor agent to Vertex AI Agent Engine.

    Returns:
        The remote AgentEngine resource, or None if running in demo mode.
    """
    # Initialize the Vertex AI SDK.  This picks up credentials from the
    # environment (Application Default Credentials).
    vertexai.init(project=PROJECT_ID, location=LOCATION)

    # Wrap the agent in an AdkApp.  AdkApp handles serialization,
    # dependency management, and runtime setup.
    app = agent_engines.AdkApp(
        agent=fsi_advisor_agent,
        # enable_tracing=True,  # Uncomment to send traces to Cloud Trace
    )

    # --- Create the Agent Engine resource ---
    # This call:
    #   1. Packages the agent code and dependencies.
    #   2. Uploads the package to a GCS staging bucket.
    #   3. Creates a managed endpoint that hosts the agent.
    #
    # The operation typically takes 2-5 minutes.

    print("\nDeploying agent to Vertex AI Agent Engine...")
    print("(This may take several minutes on the first deployment.)\n")

    remote_agent = agent_engines.create(
        agent_engine=app,
        display_name="FSI Advisory Agent",
        description=(
            "Production financial advisory agent for portfolio analysis, "
            "market data retrieval, and compliance screening."
        ),
        # ---- Production options you should consider ----
        #
        # requirements=[                # Pin exact versions for reproducibility
        #     "google-adk==1.2.0",
        #     "google-cloud-aiplatform==1.74.0",
        # ],
        #
        # extra_packages=[              # Include local utility modules
        #     "./utils",
        # ],
        #
        # In production, also configure:
        #   - IAM: grant only the service account that your app server uses
        #     the roles/aiplatform.agentUser role.
        #   - Networking: place the Agent Engine inside a VPC-SC perimeter.
        #   - Encryption: pass a CMEK key reference for at-rest encryption.
    )

    print(f"Deployment complete!")
    print(f"  Resource name: {remote_agent.resource_name}")
    # The resource_name looks like:
    #   projects/<number>/locations/us-central1/reasoningEngines/<id>
    return remote_agent


# Guard actual deployment behind a flag so the tutorial can be read
# without incurring cloud costs.
DEPLOY_FOR_REAL = os.environ.get("DEPLOY_FOR_REAL", "false").lower() == "true"

if DEPLOY_FOR_REAL:
    remote_agent = deploy_agent()
else:
    remote_agent = None
    print(
        "\n** Skipping live deployment (set DEPLOY_FOR_REAL=true to deploy). **"
        "\n   The code below shows what the API calls look like."
    )


# ============================================================================
# STEP 3 -- Query the Deployed Agent
# ============================================================================
# Once deployed, you interact with the agent through the remote_agent object.
# Agent Engine manages sessions (conversation state) for you.

def query_deployed_agent(remote_agent) -> None:
    """Demonstrate querying the deployed agent with FSI scenarios."""

    # --- 3a. Create a session ---
    # Sessions keep track of multi-turn conversations.  Each session is
    # scoped to a user_id so different clients get isolated state.
    session = remote_agent.create_session(user_id="client-7742")
    session_id = session["id"]
    print(f"\nCreated session: {session_id}")

    # --- 3b. Single-turn query: stock price lookup ---
    print("\n--- Query 1: Stock Price Lookup ---")
    response = remote_agent.stream_query(
        session_id=session_id,
        message="What is the current price of JPMorgan Chase (JPM)?",
        user_id="client-7742",
    )
    # stream_query returns an iterator of event chunks.
    for chunk in response:
        # Each chunk has a 'content' field with the partial response.
        print(chunk, end="", flush=True)
    print()

    # --- 3c. Multi-turn query: portfolio risk (builds on session) ---
    print("\n--- Query 2: Portfolio Risk Assessment ---")
    response = remote_agent.stream_query(
        session_id=session_id,
        message=(
            "I hold 500 shares of AAPL, 300 shares of JPM, and 400 shares "
            "of XOM.  What is my portfolio's risk profile?"
        ),
        user_id="client-7742",
    )
    for chunk in response:
        print(chunk, end="", flush=True)
    print()

    # --- 3d. Compliance check ---
    print("\n--- Query 3: Compliance Screening ---")
    response = remote_agent.stream_query(
        session_id=session_id,
        message=(
            "A client wants to wire $9,950 to a shell company in a "
            "high-risk jurisdiction.  Should I flag this?"
        ),
        user_id="client-7742",
    )
    for chunk in response:
        print(chunk, end="", flush=True)
    print()

    # --- 3e. List sessions (useful for auditing) ---
    all_sessions = remote_agent.list_sessions(user_id="client-7742")
    print(f"\nTotal sessions for client-7742: {len(all_sessions['sessions'])}")


if remote_agent is not None:
    query_deployed_agent(remote_agent)
else:
    print("\n** Skipping live queries (agent not deployed). **")
    print("   Review the query_deployed_agent() function above to see the API.\n")


# ============================================================================
# STEP 4 -- Update the Agent
# ============================================================================
# Requirements change.  Maybe you need to add a new tool, adjust the system
# prompt, or upgrade the model version.  Agent Engine supports in-place
# updates without changing the resource name (your clients' integrations
# keep working).

def update_agent(remote_agent) -> None:
    """Update the deployed agent with a new instruction and tool."""

    # Example: add a new tool for ESG (Environmental, Social, Governance)
    # screening -- a common request from FSI compliance teams.
    def screen_esg_risk(company_name: str) -> dict:
        """Screen a company for ESG risk factors.

        Args:
            company_name: Name of the company to screen.

        Returns:
            A dict with ESG risk ratings.
        """
        return {
            "company": company_name,
            "environmental_score": "B+",
            "social_score": "A-",
            "governance_score": "B",
            "controversies": ["Minor supply-chain labor concerns (2024)"],
            "overall_esg_risk": "MEDIUM",
            "note": "Scores from a mock ESG data provider.",
        }

    # Create the updated agent with the additional tool.
    updated_agent = Agent(
        name="fsi_advisor",
        model="gemini-2.5-flash",
        instruction=(
            FSI_ADVISOR_INSTRUCTION
            + "\n4. **ESG Screening** -- Evaluate companies on Environmental, "
            "Social, and Governance criteria when asked.\n"
        ),
        tools=[
            get_stock_price,
            calculate_portfolio_risk,
            check_transaction_compliance,
            screen_esg_risk,  # <-- new tool
        ],
    )

    # Wrap and update.
    updated_app = agent_engines.AdkApp(agent=updated_agent)

    print("\nUpdating deployed agent with ESG screening tool...")
    remote_agent.update(
        agent_engine=updated_app,
        display_name="FSI Advisory Agent (v2 — ESG)",
    )
    print("Update complete.  The same resource_name now serves the v2 agent.")


if remote_agent is not None:
    update_agent(remote_agent)
else:
    print("** Skipping live update (agent not deployed). **")


# ============================================================================
# STEP 5 -- Clean Up
# ============================================================================
# In a real CI/CD pipeline you would NOT delete the agent after every run.
# This is here so tutorial users don't accidentally leave billable
# resources running.

def cleanup(remote_agent) -> None:
    """Delete the deployed agent to avoid ongoing charges."""
    print("\nCleaning up: deleting the deployed agent...")
    remote_agent.delete()
    print("Agent deleted successfully.")


# Uncomment the line below to delete after testing:
# if remote_agent is not None:
#     cleanup(remote_agent)


# ============================================================================
# Summary
# ============================================================================
print(
    """
============================================================
  Module 6 – File 1 Summary
============================================================

What we covered:
  1. Defined an FSI advisory agent with three domain tools.
  2. Deployed the agent to Vertex AI Agent Engine.
  3. Created a session and ran multi-turn queries.
  4. Updated the agent in-place with a new ESG tool.
  5. (Optional) Cleaned up the deployed resource.

Key takeaways for production FSI deployments:
  - Use separate GCP projects for dev / staging / prod.
  - Pin dependency versions in the 'requirements' parameter.
  - Set temperature low (0.1-0.3) for financial accuracy.
  - Wrap deployments in CI/CD with approval gates.
  - Always enable Cloud Audit Logs on the Vertex AI API.

Next: 02_monitoring_eval.py — monitoring and evaluation.
============================================================
"""
)
