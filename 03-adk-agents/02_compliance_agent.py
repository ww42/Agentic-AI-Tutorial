"""
Module 3 -- Exercise 02: Compliance / AML Monitoring Agent
==========================================================

This script builds an ADK agent that acts as a **BSA/AML compliance analyst**
-- reviewing transactions for suspicious activity, checking sanctions lists,
profiling customers, and filing Suspicious Activity Reports (SARs).

It demonstrates:

  * Multi-step tool chaining -- the agent investigates a suspicious pattern
    by calling 4+ tools in sequence, each call informed by the prior result.
  * Using Runner + InMemorySessionService (the explicit wiring pattern, as
    opposed to the simpler InMemoryRunner shown in Exercise 01).
  * Importing sample transaction data from the shared ``utils.fsi_data``
    module.
  * A compliance-specific instruction that encodes AML red flags, BSA
    thresholds, and regulatory reasoning.

Tools available to the agent:
  1. get_transaction_history  -- retrieve transactions for an account
  2. check_sanctions_list     -- screen a name against OFAC/sanctions lists
  3. get_customer_profile     -- pull KYC (Know Your Customer) data
  4. file_sar_report          -- draft and file a Suspicious Activity Report

Scenario:
  Account ACC-1001 has multiple wire transfers just below $10,000 to a
  Cayman Islands counterparty -- a classic "structuring" pattern.  The agent
  is asked to investigate and will autonomously chain tool calls to build a
  complete compliance case.

Usage:
    python 03-adk-agents/02_compliance_agent.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import os
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# ADK imports  (explicit Runner + SessionService pattern)
# ---------------------------------------------------------------------------
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ---------------------------------------------------------------------------
# Local utility imports
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.helpers import print_event, console  # noqa: E402
from utils.fsi_data import SAMPLE_TRANSACTIONS   # noqa: E402


# ============================================================================
# TOOL DEFINITIONS -- Compliance / AML
# ============================================================================
# Each tool simulates a system that would exist in a real bank's compliance
# technology stack.  The docstrings are critical: they tell the LLM when
# and how to use each tool.
# ============================================================================


def get_transaction_history(
    account_id: str,
    days: int = 30,
    min_amount: float = 0.0,
) -> dict:
    """Retrieve recent transaction history for a specific account.

    Use this tool to pull all transactions for an account within a given
    lookback period.  You can optionally filter by minimum amount to focus
    on larger transfers.

    Args:
        account_id: The account identifier (e.g. "ACC-1001").
        days: Number of days to look back (default 30).
        min_amount: Only return transactions at or above this amount.

    Returns:
        A dict with keys:
          - account_id: the queried account
          - transaction_count: number of matching transactions
          - total_volume: sum of all transaction amounts
          - transactions: list of transaction records
    """
    # Filter the sample data for the requested account
    matches = [
        tx for tx in SAMPLE_TRANSACTIONS
        if tx["account"] == account_id and tx["amount"] >= min_amount
    ]

    total_volume = sum(tx["amount"] for tx in matches)

    return {
        "account_id": account_id,
        "transaction_count": len(matches),
        "total_volume": round(total_volume, 2),
        "transactions": matches,
        "lookback_days": days,
        "query_timestamp": datetime.utcnow().isoformat(),
    }


def check_sanctions_list(entity_name: str) -> dict:
    """Screen an entity name against OFAC and international sanctions lists.

    Use this tool when you need to determine whether a counterparty,
    individual, or organization appears on any sanctions or watch list.

    Args:
        entity_name: The name of the person or organization to screen.

    Returns:
        A dict with keys:
          - entity_name: the name that was screened
          - match_found: boolean indicating if a match was found
          - match_details: details about the match (if any)
          - lists_checked: which sanctions lists were queried
    """
    # Simulated sanctions database
    sanctioned_entities = {
        "darkwater holdings": {
            "match_type": "exact",
            "list": "OFAC SDN List",
            "reason": "Designated for money laundering and sanctions evasion",
            "date_listed": "2024-08-15",
            "jurisdiction": "Cayman Islands",
        },
        "golden bridge trading": {
            "match_type": "exact",
            "list": "EU Consolidated Sanctions List",
            "reason": "Linked to proliferation financing",
            "date_listed": "2025-01-22",
            "jurisdiction": "Myanmar",
        },
    }

    # Fuzzy matching simulation: also flag partial matches
    partial_matches = {
        "overseas trading": {
            "match_type": "partial",
            "list": "FinCEN Advisory",
            "reason": (
                "Entity name partially matches 'Overseas Trading Network' "
                "flagged in FinCEN Advisory FIN-2025-A003 for potential "
                "trade-based money laundering through shell companies in "
                "Caribbean jurisdictions."
            ),
            "confidence": 0.72,
            "advisory_date": "2025-06-10",
        },
    }

    entity_lower = entity_name.lower().strip()

    # Check exact matches first
    if entity_lower in sanctioned_entities:
        return {
            "entity_name": entity_name,
            "match_found": True,
            "match_details": sanctioned_entities[entity_lower],
            "lists_checked": [
                "OFAC SDN List",
                "OFAC Consolidated Non-SDN",
                "EU Consolidated Sanctions",
                "UN Security Council",
                "UK HM Treasury",
            ],
            "screening_timestamp": datetime.utcnow().isoformat(),
        }

    # Check partial matches
    for key, details in partial_matches.items():
        if key in entity_lower or entity_lower in key:
            return {
                "entity_name": entity_name,
                "match_found": True,
                "match_details": details,
                "lists_checked": [
                    "OFAC SDN List",
                    "OFAC Consolidated Non-SDN",
                    "EU Consolidated Sanctions",
                    "UN Security Council",
                    "UK HM Treasury",
                    "FinCEN Advisories",
                ],
                "screening_timestamp": datetime.utcnow().isoformat(),
            }

    # No match
    return {
        "entity_name": entity_name,
        "match_found": False,
        "match_details": None,
        "lists_checked": [
            "OFAC SDN List",
            "OFAC Consolidated Non-SDN",
            "EU Consolidated Sanctions",
            "UN Security Council",
            "UK HM Treasury",
            "FinCEN Advisories",
        ],
        "screening_timestamp": datetime.utcnow().isoformat(),
    }


def get_customer_profile(account_id: str) -> dict:
    """Retrieve the KYC (Know Your Customer) profile for an account holder.

    Use this tool to get background information about the account owner,
    including their risk rating, business type, expected activity patterns,
    and any previous compliance alerts.

    Args:
        account_id: The account identifier (e.g. "ACC-1001").

    Returns:
        A dict with customer profile information including risk rating,
        business type, expected activity, and compliance history.
    """
    # Simulated KYC database
    profiles = {
        "ACC-1001": {
            "account_id": "ACC-1001",
            "customer_name": "Marcus Chen",
            "customer_type": "individual",
            "occupation": "Import/Export Business Owner",
            "business_name": "Pacific Rim Trading Co.",
            "date_of_birth": "1978-03-14",
            "nationality": "US",
            "risk_rating": "medium",
            "account_opened": "2022-06-15",
            "expected_monthly_volume": 25_000,
            "expected_transaction_types": ["wire_transfer", "ach_transfer"],
            "source_of_funds": "Business revenue from import/export",
            "pep_status": False,  # Politically Exposed Person
            "previous_alerts": [
                {
                    "alert_id": "ALT-2024-0891",
                    "date": "2024-09-20",
                    "type": "unusual_volume",
                    "disposition": "cleared",
                    "notes": "Seasonal spike consistent with Q3 inventory cycle.",
                },
            ],
            "last_kyc_review": "2025-06-01",
        },
        "ACC-2002": {
            "account_id": "ACC-2002",
            "customer_name": "Smith Holdings LLC",
            "customer_type": "corporate",
            "occupation": "N/A",
            "business_name": "Smith Holdings LLC",
            "date_of_birth": "N/A",
            "nationality": "US",
            "risk_rating": "low",
            "account_opened": "2019-01-10",
            "expected_monthly_volume": 500_000,
            "expected_transaction_types": ["ach_transfer", "wire_transfer"],
            "source_of_funds": "Real estate investment income",
            "pep_status": False,
            "previous_alerts": [],
            "last_kyc_review": "2025-03-15",
        },
        "ACC-3003": {
            "account_id": "ACC-3003",
            "customer_name": "Elise Dubois",
            "customer_type": "individual",
            "occupation": "Pharmaceutical Researcher",
            "business_name": "N/A",
            "date_of_birth": "1985-11-22",
            "nationality": "FR",
            "risk_rating": "low",
            "account_opened": "2023-08-05",
            "expected_monthly_volume": 15_000,
            "expected_transaction_types": ["wire_transfer", "direct_deposit"],
            "source_of_funds": "Employment income and research grants",
            "pep_status": False,
            "previous_alerts": [],
            "last_kyc_review": "2025-08-05",
        },
        "ACC-4004": {
            "account_id": "ACC-4004",
            "customer_name": "Meridian Energy Partners LP",
            "customer_type": "corporate",
            "occupation": "N/A",
            "business_name": "Meridian Energy Partners LP",
            "date_of_birth": "N/A",
            "nationality": "US",
            "risk_rating": "medium",
            "account_opened": "2021-04-20",
            "expected_monthly_volume": 5_000_000,
            "expected_transaction_types": ["wire_transfer", "ach_transfer"],
            "source_of_funds": "Energy commodity trading",
            "pep_status": False,
            "previous_alerts": [],
            "last_kyc_review": "2025-04-20",
        },
    }

    profile = profiles.get(account_id)
    if profile:
        return profile

    return {
        "account_id": account_id,
        "error": f"No KYC profile found for account {account_id}.",
        "recommendation": "Escalate to KYC team for immediate review.",
    }


def file_sar_report(
    account_id: str,
    suspicious_activity_type: str,
    narrative: str,
    estimated_amount: float,
    recommended_action: str,
) -> dict:
    """Draft and file a Suspicious Activity Report (SAR) with FinCEN.

    Use this tool ONLY after you have gathered sufficient evidence through
    transaction review, sanctions screening, and customer profiling.  A SAR
    should include a clear narrative explaining the suspicious pattern.

    Args:
        account_id: The account involved in the suspicious activity.
        suspicious_activity_type: The type of suspicious activity detected.
            Common types: "structuring", "money_laundering",
            "sanctions_evasion", "fraud", "terrorist_financing",
            "trade_based_laundering".
        narrative: A detailed narrative describing the suspicious activity,
            the evidence gathered, and why it is suspicious.  This should be
            thorough enough for a FinCEN examiner to understand the case.
        estimated_amount: The total estimated dollar amount involved.
        recommended_action: Recommended follow-up action (e.g.
            "enhanced_monitoring", "account_restriction",
            "account_closure", "law_enforcement_referral").

    Returns:
        A dict confirming the SAR filing with a reference number.
    """
    # In production, this would submit to the bank's SAR filing system
    # which interfaces with FinCEN's BSA E-Filing system.
    sar_id = f"SAR-{datetime.utcnow().strftime('%Y%m%d')}-{hash(account_id + narrative) % 10000:04d}"

    return {
        "sar_id": sar_id,
        "status": "filed",
        "account_id": account_id,
        "suspicious_activity_type": suspicious_activity_type,
        "estimated_amount": estimated_amount,
        "recommended_action": recommended_action,
        "narrative_length": len(narrative),
        "filing_timestamp": datetime.utcnow().isoformat(),
        "regulatory_deadline": "30 days from detection",
        "next_steps": [
            "SAR filed with FinCEN via BSA E-Filing system",
            f"Internal case reference: {sar_id}",
            "Compliance officer review within 24 hours",
            "Enhanced monitoring applied to account",
            "Do NOT notify the account holder of the SAR filing (tipping off is prohibited)",
        ],
        "disclaimer": (
            "This is a simulated SAR for educational purposes. "
            "In production, SARs are confidential regulatory filings."
        ),
    }


# ============================================================================
# AGENT DEFINITION
# ============================================================================

COMPLIANCE_INSTRUCTION = """\
You are an experienced **BSA/AML Compliance Analyst** at a major financial
institution.  Your role is to investigate potentially suspicious transactions,
assess money-laundering risks, and determine whether a Suspicious Activity
Report (SAR) should be filed.

## Investigation Protocol

When asked to investigate an account or transaction pattern, follow this
systematic approach:

1. **Pull Transaction History** -- Retrieve the account's recent transactions.
   Look for red-flag patterns:
   - Structuring: multiple transactions just below the $10,000 CTR threshold
   - Rapid movement of funds (in and out quickly)
   - Unusual volume relative to the customer's profile
   - Transactions to/from high-risk jurisdictions
   - Round-dollar amounts or suspiciously similar amounts

2. **Review Customer Profile** -- Pull KYC data to understand:
   - Is the activity consistent with the customer's stated business?
   - What is the customer's risk rating?
   - Any prior compliance alerts?
   - When was the last KYC review?

3. **Screen Counterparties** -- Check all counterparty names against sanctions
   lists.  Pay special attention to:
   - OFAC SDN List matches
   - FinCEN advisory matches
   - Counterparties in high-risk jurisdictions (Cayman Islands, Myanmar,
     North Korea, Iran, etc.)

4. **Assess and Conclude** -- Based on your investigation:
   - Summarize the red flags identified
   - Assess the overall risk level (low / medium / high / critical)
   - Recommend whether a SAR should be filed
   - If warranted, file the SAR with a detailed narrative

## High-Risk Jurisdiction List
Cayman Islands (KY), British Virgin Islands (VG), Panama (PA), Myanmar (MM),
Iran (IR), North Korea (KP), Syria (SY), Russia (RU), Belarus (BY)

## Regulatory Thresholds
- Currency Transaction Report (CTR): required for cash transactions >= $10,000
- Structuring: deliberately breaking transactions to avoid the CTR threshold
  is a federal crime (31 USC 5324)
- SAR filing deadline: 30 days from detection of suspicious activity

## Rules
- Be thorough and methodical.  Always gather ALL available evidence before
  forming conclusions.
- Cite specific transaction IDs, amounts, dates, and counterparties.
- Your SAR narrative must be factual and evidence-based -- avoid speculation.
- Never tip off the customer about a SAR filing.
- Include regulatory references where applicable.
"""

compliance_agent = Agent(
    name="compliance_aml_agent",
    model="gemini-2.5-flash",
    instruction=COMPLIANCE_INSTRUCTION,
    description=(
        "A BSA/AML compliance analyst that investigates suspicious "
        "transactions, screens counterparties against sanctions lists, "
        "reviews customer profiles, and files Suspicious Activity Reports."
    ),
    tools=[
        get_transaction_history,
        check_sanctions_list,
        get_customer_profile,
        file_sar_report,
    ],
)


# ============================================================================
# RUNNER SETUP (Explicit Pattern)
# ============================================================================
# Unlike Exercise 01 which used InMemoryRunner (a convenience wrapper), here
# we explicitly create a Runner and SessionService.  This pattern gives you
# more control and is closer to what you would use in production.
#
#   Runner        -- orchestrates the ReAct loop
#   SessionService -- manages conversation sessions and state
# ============================================================================

session_service = InMemorySessionService()

runner = Runner(
    agent=compliance_agent,
    app_name="compliance_aml_agent",
    session_service=session_service,
)


# ============================================================================
# EXECUTION
# ============================================================================

async def run_compliance_investigation() -> None:
    """Execute a sample AML investigation session."""

    # Create a session for this investigation
    session = await session_service.create_session(
        app_name="compliance_aml_agent",
        user_id="compliance_officer_01",
    )

    console.rule("[bold red]Module 3 -- AML Compliance Agent[/bold red]")
    console.print()
    console.print(
        "[dim]This agent will systematically investigate account ACC-1001\n"
        "for potential structuring activity.  Watch how it chains multiple\n"
        "tool calls to build a complete compliance case.[/dim]\n"
    )

    # ------------------------------------------------------------------
    # First, let's show the raw transaction data so the reader
    # understands what the agent will be analyzing.
    # ------------------------------------------------------------------
    console.print("[bold yellow]== Sample Transactions for Context ==[/bold yellow]\n")
    acc_1001_txs = [tx for tx in SAMPLE_TRANSACTIONS if tx["account"] == "ACC-1001"]
    for tx in acc_1001_txs:
        flag = " [red]<< STRUCTURING INDICATOR[/red]" if 9_000 <= tx["amount"] < 10_000 else ""
        console.print(
            f"  {tx['tx_id']}  {tx['date']}  {tx['type']:15s}  "
            f"${tx['amount']:>12,.2f}  -> {tx['counterparty']:25s}  "
            f"({tx['country']}){flag}"
        )
    console.print()

    # ------------------------------------------------------------------
    # Investigation Query -- the agent will autonomously:
    #   1. Pull transaction history for ACC-1001
    #   2. Get the customer KYC profile
    #   3. Screen counterparties (Overseas Trading LLC, Global Imports Co.)
    #   4. Assess the pattern and decide whether to file a SAR
    #   5. File the SAR with a detailed narrative
    # ------------------------------------------------------------------
    investigation_query = (
        "Please investigate account ACC-1001 for potential suspicious activity. "
        "Our automated monitoring system flagged multiple wire transfers just "
        "below $10,000 to counterparties in the Cayman Islands. Determine "
        "whether this constitutes structuring and whether a SAR should be filed."
    )

    console.print(f"[bold green]Compliance Officer:[/bold green] {investigation_query}\n")

    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=investigation_query)],
    )

    console.rule("[dim]Agent Investigation Trace[/dim]")

    async for event in runner.run_async(
        user_id="compliance_officer_01",
        session_id=session.id,
        new_message=user_message,
    ):
        print_event(event)

    console.rule("[dim]End of Investigation Trace[/dim]")

    # ------------------------------------------------------------------
    # Follow-up: Ask for a summary suitable for the compliance committee.
    # The agent has session memory, so it can reference its investigation.
    # ------------------------------------------------------------------
    follow_up_query = (
        "Prepare a brief executive summary of this investigation suitable "
        "for presentation to the Compliance Committee. Include the key "
        "findings, risk assessment, and recommended next steps."
    )

    console.print(f"\n[bold green]Compliance Officer:[/bold green] {follow_up_query}\n")

    follow_up_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=follow_up_query)],
    )

    console.rule("[dim]Executive Summary Generation[/dim]")

    async for event in runner.run_async(
        user_id="compliance_officer_01",
        session_id=session.id,
        new_message=follow_up_message,
    ):
        print_event(event)

    console.rule("[dim]End of Executive Summary[/dim]")

    # ------------------------------------------------------------------
    # Educational summary
    # ------------------------------------------------------------------
    console.print("\n[bold cyan]== What Just Happened ==[/bold cyan]\n")
    console.print(
        "1. The compliance agent received a structuring investigation request.\n"
        "\n"
        "2. It followed a systematic investigation protocol (encoded in its\n"
        "   instruction) and autonomously chained 4+ tool calls:\n"
        "\n"
        "     get_transaction_history(ACC-1001)\n"
        "       -> Identified 4 wire transfers in the $9,700-$9,950 range\n"
        "\n"
        "     get_customer_profile(ACC-1001)\n"
        "       -> Found the customer's expected monthly volume is $25,000\n"
        "          but actual volume significantly exceeds that\n"
        "\n"
        "     check_sanctions_list(Overseas Trading LLC)\n"
        "       -> Partial match on FinCEN Advisory for trade-based\n"
        "          money laundering through Caribbean shell companies\n"
        "\n"
        "     file_sar_report(...)\n"
        "       -> Filed a SAR with a detailed evidence-based narrative\n"
        "\n"
        "3. Unlike Exercise 01 (InMemoryRunner), this example used the\n"
        "   explicit Runner + InMemorySessionService pattern, which gives\n"
        "   you direct control over session creation and management.\n"
        "\n"
        "4. The follow-up query reused the SAME session, so the agent could\n"
        "   reference its entire investigation without re-running tools.\n"
        "\n"
        "[bold yellow]Key AML Concepts Demonstrated:[/bold yellow]\n"
        "  - Structuring detection (transactions just below $10,000)\n"
        "  - High-risk jurisdiction screening (Cayman Islands)\n"
        "  - Counterparty sanctions screening (OFAC, FinCEN advisories)\n"
        "  - KYC profile analysis (expected vs. actual activity)\n"
        "  - SAR filing with evidence-based narrative\n"
        "  - Anti-tipping-off requirements\n"
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    asyncio.run(run_compliance_investigation())
