"""
Module 3 -- Exercise 01: Your First ADK Agent -- Financial Research Assistant
=============================================================================

This script builds a complete ADK agent that acts as a **senior financial
research analyst**.  It demonstrates:

  * Defining an Agent with a model, instruction, description, and tools.
  * Writing tool functions as plain Python -- ADK infers the schema from the
    function signature and docstring automatically.
  * Using an InMemoryRunner to execute the agent in a local ReAct loop.
  * Streaming events so you can observe the agent's chain of reasoning.

The agent has access to three tools:
  1. get_stock_price  -- fetch the latest price for a ticker
  2. get_company_info -- retrieve fundamental company data
  3. get_market_news  -- pull recent market headlines and sentiment

When asked a complex question such as "Should I be concerned about my
technology holdings given recent market trends?", the agent will autonomously
decide which tools to call, in what order, and how to synthesize the results
into a coherent research note.

Usage:
    python 03-adk-agents/01_first_agent.py
"""

from __future__ import annotations

import asyncio
import sys
import os
from datetime import datetime

# ---------------------------------------------------------------------------
# ADK imports
# ---------------------------------------------------------------------------
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types

# ---------------------------------------------------------------------------
# Local utility imports -- pretty-printing helpers and mock data
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.helpers import print_event, console  # noqa: E402
from utils.fsi_data import SAMPLE_PORTFOLIO      # noqa: E402


# ============================================================================
# TOOL DEFINITIONS
# ============================================================================
# ADK tools are plain Python functions.  The agent reads the function name,
# docstring, and type hints to understand *when* and *how* to call each tool.
# Good docstrings are essential -- they serve as the tool's "instruction
# manual" for the LLM.
# ============================================================================


def get_stock_price(ticker: str) -> dict:
    """Retrieve the current stock price and daily change for a given ticker.

    Use this tool when you need the latest market price for a specific stock.

    Args:
        ticker: The stock ticker symbol (e.g. "AAPL", "MSFT", "JPM").

    Returns:
        A dict with keys: ticker, price, change_pct, currency, timestamp.
    """
    # In production this would call a real market-data API (e.g. Bloomberg,
    # Refinitiv, or Yahoo Finance).  Here we use our mock data module.
    from utils.fsi_data import get_stock_price as _get_price
    return _get_price(ticker)


def get_company_info(ticker: str) -> dict:
    """Retrieve fundamental company information for the given ticker.

    Use this tool when you need background on a company -- its sector,
    description, key financial metrics, or recent earnings data.

    Args:
        ticker: The stock ticker symbol (e.g. "AAPL", "MSFT").

    Returns:
        A dict with company name, sector, market_cap, pe_ratio, description,
        and recent_earnings summary.
    """
    # Simulated company information for educational purposes.
    companies = {
        "AAPL": {
            "ticker": "AAPL",
            "name": "Apple Inc.",
            "sector": "Technology",
            "industry": "Consumer Electronics",
            "market_cap": "3.7T",
            "pe_ratio": 32.5,
            "dividend_yield": 0.44,
            "description": (
                "Apple designs, manufactures, and markets smartphones, "
                "personal computers, tablets, wearables, and accessories. "
                "Key products include iPhone, Mac, iPad, and Apple Watch."
            ),
            "recent_earnings": "Beat EPS estimates by 4.2% in last quarter. "
                               "Revenue grew 6% YoY driven by Services segment.",
            "analyst_consensus": "Overweight",
        },
        "MSFT": {
            "ticker": "MSFT",
            "name": "Microsoft Corp.",
            "sector": "Technology",
            "industry": "Software - Infrastructure",
            "market_cap": "3.3T",
            "pe_ratio": 36.1,
            "dividend_yield": 0.71,
            "description": (
                "Microsoft develops and licenses software, cloud services, "
                "and hardware. Azure cloud platform is the fastest-growing "
                "segment, alongside Office 365 and LinkedIn."
            ),
            "recent_earnings": "Exceeded revenue estimates. Azure revenue "
                               "grew 29% YoY. AI services adoption accelerating.",
            "analyst_consensus": "Strong Buy",
        },
        "NVDA": {
            "ticker": "NVDA",
            "name": "NVIDIA Corp.",
            "sector": "Technology",
            "industry": "Semiconductors",
            "market_cap": "3.5T",
            "pe_ratio": 58.3,
            "dividend_yield": 0.03,
            "description": (
                "NVIDIA designs GPU-accelerated computing platforms for "
                "gaming, data centers, AI training and inference, autonomous "
                "vehicles, and professional visualization."
            ),
            "recent_earnings": "Data center revenue surged 154% YoY. "
                               "AI chip demand continues to outpace supply.",
            "analyst_consensus": "Strong Buy",
        },
        "JPM": {
            "ticker": "JPM",
            "name": "JPMorgan Chase & Co.",
            "sector": "Financials",
            "industry": "Diversified Banks",
            "market_cap": "680B",
            "pe_ratio": 12.8,
            "dividend_yield": 2.05,
            "description": (
                "JPMorgan Chase is the largest U.S. bank by assets, offering "
                "investment banking, financial services, asset management, "
                "and commercial banking."
            ),
            "recent_earnings": "Record annual profit. Net interest income "
                               "remained strong amid higher-for-longer rates.",
            "analyst_consensus": "Buy",
        },
    }

    info = companies.get(ticker.upper())
    if info:
        return info

    # Fallback for unknown tickers
    return {
        "ticker": ticker.upper(),
        "name": f"{ticker.upper()} Corp.",
        "sector": "Unknown",
        "industry": "Unknown",
        "market_cap": "N/A",
        "pe_ratio": None,
        "dividend_yield": None,
        "description": f"No detailed information available for {ticker.upper()}.",
        "recent_earnings": "No data available.",
        "analyst_consensus": "Not Covered",
    }


def get_market_news(topic: str) -> list[dict]:
    """Retrieve recent market news headlines and sentiment for a topic.

    Use this tool when you need to understand current market conditions,
    recent events, or sentiment around a sector, asset class, or company.

    Args:
        topic: The topic to search for (e.g. "technology sector", "interest
               rates", "AAPL earnings", "semiconductor supply chain").

    Returns:
        A list of dicts, each with keys: headline, source, date, sentiment,
        and summary.
    """
    # Simulated news feed -- in production this would hit a news API
    # (e.g. Bloomberg, Reuters, or Google News).
    news_db = {
        "technology": [
            {
                "headline": "Tech Sector Faces Valuation Reset as Fed Signals Caution",
                "source": "Financial Times",
                "date": "2026-02-07",
                "sentiment": "bearish",
                "summary": (
                    "Elevated valuations in the technology sector are under "
                    "scrutiny as the Federal Reserve hints at maintaining "
                    "higher interest rates for longer. Analysts warn that "
                    "high-multiple growth stocks could see further pressure."
                ),
            },
            {
                "headline": "AI Infrastructure Spending Surges Across Major Cloud Providers",
                "source": "Wall Street Journal",
                "date": "2026-02-06",
                "sentiment": "bullish",
                "summary": (
                    "Microsoft, Google, and Amazon have collectively committed "
                    "over $200B to AI infrastructure in 2026. GPU demand "
                    "continues to outstrip supply, benefiting NVIDIA and AMD."
                ),
            },
            {
                "headline": "Semiconductor Export Controls Tightened, Impacting Chip Stocks",
                "source": "Reuters",
                "date": "2026-02-05",
                "sentiment": "bearish",
                "summary": (
                    "New export restrictions on advanced semiconductor "
                    "equipment to certain countries have rattled chip makers. "
                    "Stocks across the sector fell 3-5% on the news."
                ),
            },
        ],
        "interest rates": [
            {
                "headline": "Fed Holds Rates Steady, Signals Data-Dependent Path Forward",
                "source": "Bloomberg",
                "date": "2026-02-07",
                "sentiment": "neutral",
                "summary": (
                    "The Federal Reserve left its benchmark rate unchanged at "
                    "4.25%-4.50%. Chair Powell emphasized a data-dependent "
                    "approach, noting persistent inflation in services."
                ),
            },
        ],
        "market outlook": [
            {
                "headline": "S&P 500 Hits Record High Amid Strong Earnings Season",
                "source": "CNBC",
                "date": "2026-02-08",
                "sentiment": "bullish",
                "summary": (
                    "The S&P 500 closed at a new all-time high of 6,120, "
                    "driven by better-than-expected earnings from mega-cap "
                    "tech and financials. However, market breadth remains "
                    "narrow with the top 10 stocks driving most of the gains."
                ),
            },
            {
                "headline": "Bond Market Signals Caution Despite Equity Rally",
                "source": "Financial Times",
                "date": "2026-02-07",
                "sentiment": "bearish",
                "summary": (
                    "The yield curve remains inverted as the 10-year Treasury "
                    "yield rises to 4.65%. Fixed-income strategists warn that "
                    "the disconnect between equity optimism and bond-market "
                    "caution may resolve in favor of the bond signal."
                ),
            },
        ],
    }

    # Search by matching topic keywords to our news categories
    topic_lower = topic.lower()
    results = []

    for category, articles in news_db.items():
        if category in topic_lower or topic_lower in category:
            results.extend(articles)

    # If no exact match, return general market outlook
    if not results:
        results = news_db.get("market outlook", [])
        results.append({
            "headline": f"No specific news found for '{topic}'",
            "source": "System",
            "date": datetime.utcnow().strftime("%Y-%m-%d"),
            "sentiment": "neutral",
            "summary": f"No recent articles matched the topic '{topic}'. "
                       "Consider broadening your search.",
        })

    return results


# ============================================================================
# AGENT DEFINITION
# ============================================================================
# This is the core ADK object.  We give it:
#   - name:        a unique identifier (used in logs and multi-agent routing)
#   - model:       the Gemini model to use for reasoning
#   - instruction: the system prompt -- shapes the agent's persona and rules
#   - description: a short blurb used by parent agents for delegation
#   - tools:       the list of Python functions the agent may call
# ============================================================================

AGENT_INSTRUCTION = """\
You are a **senior financial research analyst** at a top-tier investment bank.
Your job is to provide thorough, data-driven research and analysis to
portfolio managers and institutional investors.

## Your Working Style
- Always start by gathering concrete data before forming opinions.
- When asked about a sector or theme, check prices for representative stocks
  AND look up recent news to understand the narrative.
- When asked about a specific stock, get both the price data AND company
  fundamentals before responding.
- Synthesize quantitative data (prices, P/E ratios, earnings) with qualitative
  context (news, sentiment, macro trends).
- Present your analysis in a structured format with clear sections.

## Rules
- Always cite the data sources your analysis is based on (tool results).
- Include specific numbers -- prices, percentage changes, P/E ratios.
- Provide a balanced view: cover both bull and bear cases.
- End with a clear, actionable summary.
- Add a disclaimer that this is for informational purposes only and does not
  constitute investment advice.

## Portfolio Context
The client's portfolio (Acme Capital Management) holds these positions:
{portfolio_summary}
"""

# Build a concise portfolio summary to embed in the instruction
_portfolio_lines = []
for h in SAMPLE_PORTFOLIO["holdings"]:
    _portfolio_lines.append(
        f"  - {h['ticker']} ({h['name']}): {h['shares']} shares, "
        f"avg cost ${h['avg_cost']:.2f}, sector: {h['sector']}"
    )
PORTFOLIO_SUMMARY = "\n".join(_portfolio_lines)

# Create the agent
financial_research_agent = Agent(
    name="financial_research_assistant",
    model="gemini-2.5-flash",
    instruction=AGENT_INSTRUCTION.format(portfolio_summary=PORTFOLIO_SUMMARY),
    description=(
        "A senior financial research analyst that provides data-driven "
        "market analysis, stock research, and portfolio insights using "
        "real-time price data, company fundamentals, and news sentiment."
    ),
    tools=[get_stock_price, get_company_info, get_market_news],
)


# ============================================================================
# RUNNER & EXECUTION
# ============================================================================
# The Runner is the execution engine.  InMemoryRunner is the simplest option:
# it creates an in-memory session service automatically and handles the full
# ReAct loop for you.
#
# We use an async function because ADK's run_async() returns an async
# generator of events (tool calls, intermediate thoughts, final responses).
# ============================================================================

async def run_research_session() -> None:
    """Execute a sample research session with the financial agent."""

    # InMemoryRunner wraps the agent with a built-in session store.
    # It assigns a default user and session automatically.
    runner = InMemoryRunner(agent=financial_research_agent)

    # Create a new session.  The app_name must match the agent's name.
    session = await runner.session_service.create_session(
        app_name="financial_research_assistant",
        user_id="analyst_01",
    )

    console.rule("[bold blue]Module 3 -- Financial Research Agent[/bold blue]")
    console.print()
    console.print(
        "[dim]This agent uses the ReAct loop to autonomously gather data\n"
        "from multiple tools and synthesize a research note.[/dim]\n"
    )

    # ------------------------------------------------------------------
    # Query 1: A broad, multi-step question that requires the agent to
    # call multiple tools and reason about the results.
    # ------------------------------------------------------------------
    query = (
        "Should I be concerned about my technology holdings given recent "
        "market trends? My portfolio has significant positions in AAPL, "
        "MSFT, and other tech names."
    )

    console.print(f"[bold green]Analyst:[/bold green] {query}\n")

    # Build the user message in ADK's Content format
    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=query)],
    )

    # Run the agent and stream every event.
    # The agent will autonomously:
    #   1. Check stock prices for AAPL, MSFT (and possibly others)
    #   2. Look up company info for fundamentals
    #   3. Fetch market news about the technology sector
    #   4. Synthesize everything into a research note
    final_text = ""
    console.rule("[dim]Agent Reasoning Trace[/dim]")

    async for event in runner.run_async(
        user_id="analyst_01",
        session_id=session.id,
        new_message=user_message,
    ):
        # Print each event so we can observe the ReAct loop in action.
        # Events include tool calls, tool responses, and the final answer.
        print_event(event)

        # Capture the final response text
        if event.is_final_response() and event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    final_text += part.text

    console.rule("[dim]End of Reasoning Trace[/dim]")
    console.print()

    # ------------------------------------------------------------------
    # Query 2: A follow-up question that benefits from session memory.
    # The agent remembers the previous analysis and can build on it.
    # ------------------------------------------------------------------
    follow_up = (
        "Given your analysis, what specific actions would you recommend "
        "for the technology portion of the portfolio?"
    )

    console.print(f"\n[bold green]Analyst:[/bold green] {follow_up}\n")

    follow_up_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=follow_up)],
    )

    console.rule("[dim]Follow-Up -- Agent Reasoning Trace[/dim]")

    async for event in runner.run_async(
        user_id="analyst_01",
        session_id=session.id,        # same session -- agent has memory
        new_message=follow_up_message,
    ):
        print_event(event)

    console.rule("[dim]End of Follow-Up Trace[/dim]")

    # ------------------------------------------------------------------
    # Educational summary
    # ------------------------------------------------------------------
    console.print("\n[bold cyan]== What Just Happened ==[/bold cyan]\n")
    console.print(
        "1. We defined three tool functions: get_stock_price, get_company_info,\n"
        "   and get_market_news.  ADK inferred their schemas from type hints\n"
        "   and docstrings.\n"
        "\n"
        "2. We created an Agent with a detailed instruction that shapes its\n"
        "   persona as a senior research analyst.\n"
        "\n"
        "3. InMemoryRunner handled the full ReAct loop:\n"
        "     User Query -> Reason -> Tool Call -> Observe -> Reason -> ... -> Final Answer\n"
        "\n"
        "4. The agent autonomously decided WHICH tools to call and in WHAT\n"
        "   ORDER -- we did not hard-code any tool-call sequence.\n"
        "\n"
        "5. The follow-up question used the SAME session, so the agent had\n"
        "   full memory of its prior analysis -- no need to re-fetch data.\n"
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    asyncio.run(run_research_session())
