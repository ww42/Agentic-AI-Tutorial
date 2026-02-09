"""
Module 4 -- Example 2: Coordinator Pattern -- FSI Operations Center
====================================================================

This script demonstrates the **hierarchical coordinator pattern** using
Google ADK.  A top-level *coordinator agent* receives user queries and
delegates them to the most appropriate specialist sub-agent(s):

    - Market Analyst       -- analyses market data, trends, and price movements
    - Compliance Officer   -- reviews trades, transactions, and regulatory rules
    - Portfolio Manager    -- manages portfolio construction and rebalancing
    - Risk Analyst         -- evaluates risk exposures and stress scenarios

Key ADK concepts illustrated:
    - Parent ``Agent`` with ``sub_agents`` for hierarchical orchestration
    - LLM-driven routing: the coordinator *reasons* about which specialist
      to invoke rather than following a fixed sequence
    - Each sub-agent carries its own tools and domain-specific instructions
    - ``transfer_to_<agent_name>`` -- ADK's built-in mechanism for the
      coordinator to hand off control to a sub-agent

Financial Services context:
    This mirrors how a real FSI operations center works: a senior desk head
    triages incoming requests and routes them to the right specialist.  The
    coordinator may consult multiple specialists for complex queries.
"""

from __future__ import annotations

import asyncio
import json
import sys
import os

# ---------------------------------------------------------------------------
# Ensure the repository root is on sys.path
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types

from utils.fsi_data import (
    SAMPLE_PORTFOLIO,
    SAMPLE_TRANSACTIONS,
    get_stock_price,
    get_price_history,
    calculate_portfolio_metrics,
)
from utils.helpers import ensure_gcp_auth, print_event, console

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = "gemini-2.5-flash"
APP_NAME = "fsi_operations_center"
USER_ID = "ops_desk_user_01"
SESSION_ID = "session_ops_center_001"


# =========================================================================
# Tool Functions -- Market Analyst
# =========================================================================

def get_current_price(ticker: str) -> dict:
    """Fetch the current price for a stock ticker.

    Args:
        ticker: The stock ticker symbol (e.g. "AAPL").

    Returns:
        A dict with current price, change percentage, and timestamp.
    """
    return get_stock_price(ticker)


def get_historical_prices(ticker: str, days: int = 30) -> dict:
    """Fetch historical daily prices for a stock ticker.

    Args:
        ticker: The stock ticker symbol.
        days: Number of historical trading days to retrieve (default 30).

    Returns:
        A dict containing the ticker and a list of daily price records.
    """
    history = get_price_history(ticker, days)
    # Summarise for LLM context window efficiency
    if len(history) > 5:
        summary = {
            "ticker": ticker.upper(),
            "period_days": days,
            "first_close": history[0]["close"],
            "last_close": history[-1]["close"],
            "min_close": min(h["close"] for h in history),
            "max_close": max(h["close"] for h in history),
            "avg_volume": round(sum(h["volume"] for h in history) / len(history)),
            "price_change_pct": round(
                (history[-1]["close"] - history[0]["close"]) / history[0]["close"] * 100, 2
            ),
        }
        return summary
    return {"ticker": ticker.upper(), "history": history}


def get_market_summary() -> dict:
    """Return a summary of key market indices and sector leaders.

    Returns:
        A dict with index levels and notable sector movers.
    """
    indices = {
        name: get_stock_price(ticker)
        for name, ticker in [("S&P 500", "SPY"), ("Nasdaq 100", "QQQ"), ("Russell 2000", "IWM")]
    }
    return {
        "indices": {name: {"price": d["price"], "change_pct": d["change_pct"]} for name, d in indices.items()},
        "notable_movers": [
            get_stock_price("NVDA"),
            get_stock_price("META"),
            get_stock_price("XOM"),
        ],
    }


# =========================================================================
# Tool Functions -- Compliance Officer
# =========================================================================

def check_transaction_compliance(transaction_id: str) -> dict:
    """Run compliance checks on a specific transaction.

    Simulates AML, sanctions, and concentration-limit screening.

    Args:
        transaction_id: The transaction ID to review (e.g. "TX-001").

    Returns:
        A dict with compliance status, flags, and recommended actions.
    """
    # Look up the transaction
    tx = next((t for t in SAMPLE_TRANSACTIONS if t["tx_id"] == transaction_id), None)
    if tx is None:
        return {"error": f"Transaction {transaction_id} not found"}

    flags: list[str] = []
    risk_level = "LOW"

    # --- AML structuring detection ---
    # Multiple transactions just under $10,000 from the same account
    same_account_txs = [
        t for t in SAMPLE_TRANSACTIONS
        if t["account"] == tx["account"]
        and t["amount"] < 10_000
        and t["type"] == "wire_transfer"
    ]
    if len(same_account_txs) >= 3:
        flags.append(
            f"STRUCTURING ALERT: {len(same_account_txs)} wire transfers under $10,000 "
            f"from account {tx['account']} -- possible smurfing"
        )
        risk_level = "HIGH"

    # --- Sanctions / high-risk jurisdiction ---
    high_risk_countries = {"KY", "PA", "VG", "BS"}  # Simplified list
    if tx["country"] in high_risk_countries:
        flags.append(
            f"HIGH-RISK JURISDICTION: Transaction involves {tx['country']} "
            f"(counterparty: {tx['counterparty']})"
        )
        risk_level = "HIGH" if risk_level != "HIGH" else "CRITICAL"

    # --- Large transaction threshold ---
    if tx["amount"] >= 1_000_000:
        flags.append(
            f"LARGE TRANSACTION: ${tx['amount']:,.2f} requires enhanced due diligence"
        )
        if risk_level == "LOW":
            risk_level = "MODERATE"

    # --- Determine recommended actions ---
    actions: list[str] = []
    if risk_level == "CRITICAL":
        actions = [
            "File Suspicious Activity Report (SAR) immediately",
            "Freeze account pending investigation",
            "Escalate to BSA/AML compliance team",
        ]
    elif risk_level == "HIGH":
        actions = [
            "Flag for enhanced due diligence review",
            "Request source-of-funds documentation",
            "Schedule compliance officer review within 24 hours",
        ]
    elif risk_level == "MODERATE":
        actions = [
            "Log for periodic review",
            "Verify counterparty KYC documentation is current",
        ]
    else:
        actions = ["No action required -- transaction within normal parameters"]

    return {
        "transaction_id": tx["tx_id"],
        "account": tx["account"],
        "amount": tx["amount"],
        "type": tx["type"],
        "counterparty": tx["counterparty"],
        "country": tx["country"],
        "compliance_risk_level": risk_level,
        "flags": flags,
        "recommended_actions": actions,
    }


def review_trade_for_compliance(
    ticker: str,
    side: str,
    quantity: int,
    notional_value: float,
) -> dict:
    """Review a proposed trade for compliance with internal policies.

    Checks position limits, concentration limits, and restricted lists.

    Args:
        ticker: Stock ticker symbol.
        side: "buy" or "sell".
        quantity: Number of shares.
        notional_value: Dollar value of the trade.

    Returns:
        A dict with compliance verdict and any policy violations.
    """
    violations: list[str] = []

    # --- Single-trade size limit ---
    SINGLE_TRADE_LIMIT = 5_000_000
    if notional_value > SINGLE_TRADE_LIMIT:
        violations.append(
            f"Trade notional (${notional_value:,.0f}) exceeds single-trade limit "
            f"(${SINGLE_TRADE_LIMIT:,.0f}). Requires senior approval."
        )

    # --- Restricted list check ---
    RESTRICTED_LIST = {"GME", "AMC", "BBBY", "DWAC"}
    if ticker.upper() in RESTRICTED_LIST:
        violations.append(
            f"{ticker.upper()} is on the restricted trading list. Trade prohibited."
        )

    # --- Concentration check against portfolio ---
    current_holding = next(
        (h for h in SAMPLE_PORTFOLIO["holdings"] if h["ticker"] == ticker.upper()), None
    )
    if current_holding and side.lower() == "buy":
        metrics = calculate_portfolio_metrics(SAMPLE_PORTFOLIO["holdings"])
        current_value = get_stock_price(ticker.upper())["price"] * current_holding["shares"]
        new_value = current_value + notional_value
        new_weight = new_value / (metrics["total_market_value"] + notional_value) * 100
        if new_weight > 25:
            violations.append(
                f"Post-trade weight for {ticker.upper()} would be {new_weight:.1f}%, "
                f"exceeding the 25% single-name concentration limit."
            )

    verdict = "APPROVED" if len(violations) == 0 else "REQUIRES_REVIEW"
    return {
        "ticker": ticker.upper(),
        "side": side,
        "quantity": quantity,
        "notional_value": notional_value,
        "compliance_verdict": verdict,
        "violations": violations,
    }


# =========================================================================
# Tool Functions -- Portfolio Manager
# =========================================================================

def get_portfolio_overview() -> dict:
    """Return the current portfolio holdings and aggregate metrics.

    Returns:
        A dict with holdings list and calculated portfolio metrics.
    """
    metrics = calculate_portfolio_metrics(SAMPLE_PORTFOLIO["holdings"])
    return {
        "portfolio_id": SAMPLE_PORTFOLIO["portfolio_id"],
        "owner": SAMPLE_PORTFOLIO["owner"],
        "as_of_date": SAMPLE_PORTFOLIO["as_of_date"],
        "num_holdings": len(SAMPLE_PORTFOLIO["holdings"]),
        "holdings": [
            {
                "ticker": h["ticker"],
                "name": h["name"],
                "shares": h["shares"],
                "sector": h["sector"],
                "current_price": get_stock_price(h["ticker"])["price"],
            }
            for h in SAMPLE_PORTFOLIO["holdings"]
        ],
        "metrics": metrics,
    }


def propose_rebalance(target_allocation: str) -> dict:
    """Propose trades to rebalance the portfolio toward a target allocation.

    Args:
        target_allocation: A JSON string describing target sector weights,
            e.g. '{"Technology": 30, "Financials": 25, "Healthcare": 15,
            "Energy": 10, "Consumer Staples": 20}'.

    Returns:
        A dict with current vs. target allocations and proposed trades.
    """
    try:
        targets = json.loads(target_allocation)
    except json.JSONDecodeError:
        return {"error": "Invalid JSON for target_allocation. Please provide a valid JSON object."}

    metrics = calculate_portfolio_metrics(SAMPLE_PORTFOLIO["holdings"])
    current_alloc = metrics["sector_allocation_pct"]
    total_value = metrics["total_market_value"]

    proposed_trades: list[dict] = []
    for sector, target_pct in targets.items():
        current_pct = current_alloc.get(sector, 0.0)
        diff_pct = target_pct - current_pct
        diff_value = round(total_value * diff_pct / 100, 2)

        if abs(diff_pct) > 1.0:  # Only propose trades for meaningful differences
            # Find a representative ticker for the sector
            sector_holdings = [
                h for h in SAMPLE_PORTFOLIO["holdings"] if h["sector"] == sector
            ]
            representative = sector_holdings[0]["ticker"] if sector_holdings else f"{sector}_ETF"

            proposed_trades.append({
                "sector": sector,
                "representative_ticker": representative,
                "current_weight_pct": current_pct,
                "target_weight_pct": target_pct,
                "change_pct": round(diff_pct, 2),
                "estimated_trade_value": abs(diff_value),
                "direction": "BUY" if diff_pct > 0 else "SELL",
            })

    return {
        "portfolio_id": SAMPLE_PORTFOLIO["portfolio_id"],
        "total_market_value": total_value,
        "current_allocation": current_alloc,
        "target_allocation": targets,
        "proposed_trades": proposed_trades,
        "note": "All proposed trades are subject to compliance review before execution.",
    }


# =========================================================================
# Tool Functions -- Risk Analyst
# =========================================================================

def calculate_portfolio_risk() -> dict:
    """Calculate portfolio-level risk metrics.

    Returns:
        A dict with concentration risk, sector exposure, and risk flags.
    """
    metrics = calculate_portfolio_metrics(SAMPLE_PORTFOLIO["holdings"])
    alloc = metrics["sector_allocation_pct"]

    risk_flags: list[str] = []

    # --- Concentration risk ---
    for sector, weight in alloc.items():
        if weight > 30:
            risk_flags.append(
                f"Sector concentration: {sector} at {weight}% (limit: 30%)"
            )

    # --- Single-name concentration ---
    total_value = metrics["total_market_value"]
    for h in SAMPLE_PORTFOLIO["holdings"]:
        price = get_stock_price(h["ticker"])["price"]
        weight = (price * h["shares"]) / total_value * 100
        if weight > 20:
            risk_flags.append(
                f"Single-name concentration: {h['ticker']} at {weight:.1f}% (limit: 20%)"
            )

    # --- Liquidity risk (simplified -- flag small-cap / low-volume) ---
    # In production you'd check actual ADV (average daily volume)
    illiquid_threshold_price = 50
    for h in SAMPLE_PORTFOLIO["holdings"]:
        price = get_stock_price(h["ticker"])["price"]
        if price < illiquid_threshold_price:
            risk_flags.append(f"Potential liquidity concern: {h['ticker']} (price ${price})")

    # --- Overall risk rating ---
    if len(risk_flags) == 0:
        overall = "LOW"
    elif len(risk_flags) <= 2:
        overall = "MODERATE"
    else:
        overall = "ELEVATED"

    return {
        "portfolio_id": SAMPLE_PORTFOLIO["portfolio_id"],
        "total_market_value": metrics["total_market_value"],
        "total_return_pct": metrics["total_return_pct"],
        "sector_allocation_pct": alloc,
        "overall_risk_rating": overall,
        "risk_flags": risk_flags,
        "num_holdings": len(SAMPLE_PORTFOLIO["holdings"]),
    }


def run_stress_scenario(scenario_name: str) -> dict:
    """Run a stress test scenario on the portfolio.

    Supported scenarios: "market_crash", "rate_hike", "sector_rotation",
    "recession".

    Args:
        scenario_name: Name of the stress scenario to run.

    Returns:
        A dict with estimated impact by holding and total portfolio impact.
    """
    # Scenario shock factors by sector (percentage change)
    scenarios = {
        "market_crash": {
            "description": "Broad market selloff (-20% equities)",
            "shocks": {
                "Technology": -25, "Financials": -22, "Healthcare": -15,
                "Energy": -18, "Consumer Staples": -10, "default": -20,
            },
        },
        "rate_hike": {
            "description": "Aggressive rate hike cycle (+200 bps)",
            "shocks": {
                "Technology": -15, "Financials": 5, "Healthcare": -8,
                "Energy": -5, "Consumer Staples": -3, "default": -10,
            },
        },
        "sector_rotation": {
            "description": "Growth-to-value rotation",
            "shocks": {
                "Technology": -18, "Financials": 10, "Healthcare": 5,
                "Energy": 12, "Consumer Staples": 8, "default": 0,
            },
        },
        "recession": {
            "description": "Economic recession with credit tightening",
            "shocks": {
                "Technology": -20, "Financials": -30, "Healthcare": -5,
                "Energy": -25, "Consumer Staples": -8, "default": -15,
            },
        },
    }

    scenario = scenarios.get(scenario_name.lower())
    if scenario is None:
        return {
            "error": f"Unknown scenario '{scenario_name}'.",
            "available_scenarios": list(scenarios.keys()),
        }

    impacts: list[dict] = []
    total_current = 0.0
    total_stressed = 0.0

    for h in SAMPLE_PORTFOLIO["holdings"]:
        price = get_stock_price(h["ticker"])["price"]
        current_value = price * h["shares"]
        shock_pct = scenario["shocks"].get(h["sector"], scenario["shocks"]["default"])
        stressed_value = current_value * (1 + shock_pct / 100)

        total_current += current_value
        total_stressed += stressed_value

        impacts.append({
            "ticker": h["ticker"],
            "sector": h["sector"],
            "current_value": round(current_value, 2),
            "shock_pct": shock_pct,
            "stressed_value": round(stressed_value, 2),
            "impact": round(stressed_value - current_value, 2),
        })

    return {
        "scenario": scenario_name,
        "description": scenario["description"],
        "portfolio_current_value": round(total_current, 2),
        "portfolio_stressed_value": round(total_stressed, 2),
        "total_impact": round(total_stressed - total_current, 2),
        "total_impact_pct": round((total_stressed - total_current) / total_current * 100, 2),
        "impacts_by_holding": impacts,
    }


# =========================================================================
# Sub-Agent Definitions
# =========================================================================

market_analyst = Agent(
    name="market_analyst",
    model=MODEL_ID,
    instruction="""You are a Senior Market Analyst at a financial services firm.

You provide market intelligence, price analysis, and trend commentary.
Use your tools to fetch current and historical market data, then give clear,
actionable analysis.

When presenting data:
  - Always cite specific numbers (prices, percentages, volumes).
  - Put moves in context (52-week range, sector performance, macro backdrop).
  - Highlight anything unusual that traders or portfolio managers should know.

If the query is outside your expertise (compliance, portfolio construction,
risk management), say so clearly and suggest which specialist would be better
suited.""",
    tools=[get_current_price, get_historical_prices, get_market_summary],
)

compliance_officer = Agent(
    name="compliance_officer",
    model=MODEL_ID,
    instruction="""You are the Chief Compliance Officer at a financial services firm.

You ensure all trading activity and transactions comply with internal policies
and external regulations (BSA/AML, KYC, FINRA, SEC rules).

When reviewing a transaction or trade:
  1. Identify the specific rule or policy being checked.
  2. State whether it passes or fails.
  3. Provide clear recommended actions with urgency levels.

You take compliance seriously -- when in doubt, escalate.  Never approve
something that could expose the firm to regulatory risk.

If the query is not compliance-related, say so and suggest the right
specialist.""",
    tools=[check_transaction_compliance, review_trade_for_compliance],
)

portfolio_manager = Agent(
    name="portfolio_manager",
    model=MODEL_ID,
    instruction="""You are a Senior Portfolio Manager at a financial services firm.

You manage the firm's investment portfolio, including position sizing, sector
allocation, and rebalancing decisions.

When discussing the portfolio:
  - Reference specific holdings, weights, and performance metrics.
  - Explain the rationale behind any proposed changes.
  - Always note that proposed trades require compliance review.

When proposing a rebalance, provide target sector allocations as a JSON
object to the ``propose_rebalance`` tool.

If the query is about market data, compliance, or risk analysis, say so and
suggest the right specialist.""",
    tools=[get_portfolio_overview, propose_rebalance],
)

risk_analyst = Agent(
    name="risk_analyst",
    model=MODEL_ID,
    instruction="""You are a Senior Risk Analyst at a financial services firm.

You identify, measure, and monitor risk exposures across the portfolio.
Your toolkit includes portfolio risk calculation and stress scenario analysis.

When presenting risk findings:
  - Quantify exposures with specific numbers and percentages.
  - Compare against risk limits and flag any breaches.
  - For stress tests, explain the scenario assumptions and their real-world
    parallels.
  - Recommend specific risk-mitigation actions where appropriate.

Available stress scenarios: market_crash, rate_hike, sector_rotation, recession.

If the query is not risk-related, say so and suggest the right specialist.""",
    tools=[calculate_portfolio_risk, run_stress_scenario],
)

# =========================================================================
# Coordinator Agent
# =========================================================================
# The coordinator is a parent ``Agent`` with ``sub_agents``.  ADK
# automatically makes ``transfer_to_<agent_name>`` functions available to
# the coordinator's LLM so it can route to the appropriate specialist.
#
# The coordinator does NOT have tools of its own -- its job is to understand
# the user's intent and delegate.
# =========================================================================

coordinator = Agent(
    name="fsi_ops_coordinator",
    model=MODEL_ID,
    instruction="""You are the Head of the FSI Operations Center.  Your role is to
understand incoming queries and route them to the most appropriate specialist.

You have four specialist agents available:

  1. **market_analyst** -- market data, stock prices, trend analysis, market
     commentary.  Delegate with ``transfer_to_market_analyst``.

  2. **compliance_officer** -- transaction compliance checks, trade approvals,
     AML/KYC screening, regulatory policy.  Delegate with
     ``transfer_to_compliance_officer``.

  3. **portfolio_manager** -- portfolio overview, holdings analysis, sector
     allocation, rebalancing proposals.  Delegate with
     ``transfer_to_portfolio_manager``.

  4. **risk_analyst** -- portfolio risk metrics, concentration analysis, stress
     testing, risk limit monitoring.  Delegate with
     ``transfer_to_risk_analyst``.

When you receive a query:
  1. Determine which specialist(s) are best suited.
  2. For single-domain queries, transfer to the appropriate specialist.
  3. For complex multi-domain queries, transfer to the most relevant
     specialist first. They will handle their portion, and if additional
     specialist input is needed, explain that to the user.

Always be professional and concise in your routing decisions.  Briefly explain
why you are routing to a particular specialist.""",
    sub_agents=[market_analyst, compliance_officer, portfolio_manager, risk_analyst],
)


# =========================================================================
# Runner
# =========================================================================
async def handle_query(runner: InMemoryRunner, query: str, query_num: int) -> None:
    """Send a query to the coordinator and display the response.

    Args:
        runner: The ADK InMemoryRunner instance.
        query: The user query string.
        query_num: Sequential number for display purposes.
    """
    console.rule(f"[bold blue]Query {query_num}[/bold blue]")
    console.print(f"[bold]User:[/bold] {query}\n")

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=query)],
    )

    session_id = f"{SESSION_ID}_q{query_num}"

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        print_event(event)

    console.print()


async def main() -> None:
    """Demonstrate the coordinator pattern with several FSI queries."""
    ensure_gcp_auth()

    console.print(
        "\n[bold]Module 4 -- Coordinator Pattern: FSI Operations Center[/bold]\n"
        "The coordinator agent will route each query to the appropriate\n"
        "specialist: market_analyst, compliance_officer, portfolio_manager,\n"
        "or risk_analyst.\n"
    )

    # Create the runner with the coordinator as the top-level agent.
    runner = InMemoryRunner(
        agent=coordinator,
        app_name=APP_NAME,
    )

    # ---- Sample queries that exercise different specialists ----

    queries = [
        # 1. Market analysis query -> should route to market_analyst
        (
            "What is the current price of NVDA and how has it performed over "
            "the last 30 days?  Give me a quick market overview as well."
        ),

        # 2. Compliance query -> should route to compliance_officer
        (
            "Review transaction TX-001 for compliance.  This wire transfer to "
            "Overseas Trading LLC in the Cayman Islands looks suspicious -- "
            "check for structuring and sanctions issues."
        ),

        # 3. Portfolio management query -> should route to portfolio_manager
        (
            "Show me our current portfolio and propose a rebalance targeting: "
            "Technology 30%, Financials 25%, Healthcare 15%, Energy 15%, "
            "Consumer Staples 15%."
        ),

        # 4. Risk analysis query -> should route to risk_analyst
        (
            "Assess our portfolio risk and run a recession stress test.  "
            "What is our estimated loss exposure?"
        ),

        # 5. Compliance trade review -> should route to compliance_officer
        (
            "We want to buy 50,000 shares of AAPL with a notional value of "
            "approximately $12,000,000.  Review this large trade for compliance "
            "before execution."
        ),
    ]

    for i, query in enumerate(queries, start=1):
        await handle_query(runner, query, i)

    console.rule("[bold green]All Queries Processed[/bold green]")


if __name__ == "__main__":
    asyncio.run(main())
