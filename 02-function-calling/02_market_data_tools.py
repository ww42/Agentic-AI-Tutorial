"""
Module 2 - Script 2: Market Data Tools -- Multi-Tool Function Calling
======================================================================

This script builds on 01_basic_function_calling.py by introducing a
richer set of FSI tools and showing how Gemini orchestrates **multiple
tool calls** to answer complex financial questions.

Tools provided
--------------
* ``get_stock_price``        -- current quote for a single ticker
* ``get_price_history``      -- daily closing prices over N days
* ``get_exchange_rate``      -- FX conversion rate between two currencies
* ``calculate_portfolio_value`` -- total market value of a set of holdings

All mock data is imported from the shared ``utils.fsi_data`` module so
that every script in the tutorial operates on the same sample universe.

Example queries
---------------
* "What is my portfolio worth in EUR?"
  -> Gemini calls calculate_portfolio_value, then get_exchange_rate.

* "Compare AAPL vs MSFT performance over the last 30 days."
  -> Gemini calls get_price_history for both tickers and summarizes.

* "Which holding has gained the most today?"
  -> Gemini calls get_stock_price for each ticker in the portfolio.

Prerequisites
-------------
* ``google-genai`` >= 1.10.0
* A GCP project with the Vertex AI API enabled.
* GOOGLE_CLOUD_PROJECT environment variable set.

Usage
-----
    python 02-function-calling/02_market_data_tools.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Import mock data and helpers from the shared utils package.
# We run from the repository root, so `utils` should be importable directly.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.fsi_data import (
    SAMPLE_PORTFOLIO,
    get_exchange_rate as _fsi_get_exchange_rate,
    get_price_history as _fsi_get_price_history,
    get_stock_price as _fsi_get_stock_price,
)

# ---------------------------------------------------------------------------
# 1. CONFIGURE THE CLIENT
# ---------------------------------------------------------------------------

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL_ID = "gemini-2.0-flash"

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)


# ---------------------------------------------------------------------------
# 2. TOOL IMPLEMENTATIONS
# ---------------------------------------------------------------------------
# Each tool wraps the corresponding function from utils.fsi_data and adds
# light input validation.  In production you would add logging, caching,
# and authorization checks here.

def get_stock_price(ticker: str) -> dict:
    """Get the current price for a stock ticker.

    Args:
        ticker: Stock ticker symbol (e.g. "AAPL").

    Returns:
        Dict with ticker, price, change_pct, and currency.
    """
    return _fsi_get_stock_price(ticker)


def get_price_history(ticker: str, days: int = 30) -> dict:
    """Get daily closing prices for a stock over a given number of days.

    Args:
        ticker: Stock ticker symbol (e.g. "MSFT").
        days:   Number of historical trading days to retrieve (default 30).

    Returns:
        Dict with ticker, the number of days, and a list of
        {date, close, volume} records.
    """
    # Clamp days to a reasonable range for the tutorial.
    days = max(1, min(days, 90))
    history = _fsi_get_price_history(ticker, days=days)
    return {
        "ticker": ticker.upper(),
        "days": days,
        "history": history,
    }


def get_exchange_rate(currency_from: str, currency_to: str) -> dict:
    """Get the exchange rate between two currencies.

    Args:
        currency_from: Source currency code (e.g. "USD").
        currency_to:   Target currency code (e.g. "EUR").

    Returns:
        Dict with the currency pair and the exchange rate.
    """
    return _fsi_get_exchange_rate(currency_from, currency_to)


def calculate_portfolio_value(portfolio_id: str) -> dict:
    """Calculate the total market value of a portfolio.

    Looks up the sample portfolio by ID, fetches the latest price for
    every holding, and computes the aggregate market value, cost basis,
    and gain/loss.

    Args:
        portfolio_id: The unique identifier for the portfolio
                      (e.g. "PF-2024-001").

    Returns:
        Dict with total_market_value, total_cost_basis, gain_loss,
        return_pct, currency, and a per-holding breakdown.
    """
    # In this tutorial we only have one sample portfolio.
    if portfolio_id != SAMPLE_PORTFOLIO["portfolio_id"]:
        return {"error": f"Portfolio {portfolio_id} not found."}

    holdings_detail: list[dict] = []
    total_market_value = 0.0
    total_cost_basis = 0.0

    for h in SAMPLE_PORTFOLIO["holdings"]:
        price_info = _fsi_get_stock_price(h["ticker"])
        market_value = round(price_info["price"] * h["shares"], 2)
        cost_basis = round(h["avg_cost"] * h["shares"], 2)
        gain_loss = round(market_value - cost_basis, 2)

        holdings_detail.append({
            "ticker": h["ticker"],
            "name": h["name"],
            "shares": h["shares"],
            "current_price": price_info["price"],
            "market_value": market_value,
            "cost_basis": cost_basis,
            "gain_loss": gain_loss,
            "sector": h["sector"],
        })

        total_market_value += market_value
        total_cost_basis += cost_basis

    total_gain_loss = round(total_market_value - total_cost_basis, 2)
    return_pct = round(total_gain_loss / total_cost_basis * 100, 2) if total_cost_basis else 0.0

    return {
        "portfolio_id": portfolio_id,
        "owner": SAMPLE_PORTFOLIO["owner"],
        "total_market_value": round(total_market_value, 2),
        "total_cost_basis": round(total_cost_basis, 2),
        "total_gain_loss": total_gain_loss,
        "total_return_pct": return_pct,
        "currency": "USD",
        "holdings": holdings_detail,
    }


# ---------------------------------------------------------------------------
# 3. TOOL DECLARATIONS
# ---------------------------------------------------------------------------
# Each FunctionDeclaration describes a tool's interface so that Gemini can
# decide when to call it and how to populate its arguments.

stock_price_decl = types.FunctionDeclaration(
    name="get_stock_price",
    description=(
        "Get the current stock price for a given ticker symbol. "
        "Returns the price, daily percentage change, and currency."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "ticker": types.Schema(
                type=types.Type.STRING,
                description="Stock ticker symbol, e.g. AAPL, JPM, MSFT.",
            ),
        },
        required=["ticker"],
    ),
)

price_history_decl = types.FunctionDeclaration(
    name="get_price_history",
    description=(
        "Get daily closing prices for a stock over a specified number of "
        "past trading days. Useful for trend analysis and comparisons."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "ticker": types.Schema(
                type=types.Type.STRING,
                description="Stock ticker symbol, e.g. AAPL.",
            ),
            "days": types.Schema(
                type=types.Type.INTEGER,
                description="Number of historical days (1-90, default 30).",
            ),
        },
        required=["ticker"],
    ),
)

exchange_rate_decl = types.FunctionDeclaration(
    name="get_exchange_rate",
    description=(
        "Get the current exchange rate between two currencies. "
        "Use this to convert values from one currency to another."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "currency_from": types.Schema(
                type=types.Type.STRING,
                description="Source currency code, e.g. USD.",
            ),
            "currency_to": types.Schema(
                type=types.Type.STRING,
                description="Target currency code, e.g. EUR.",
            ),
        },
        required=["currency_from", "currency_to"],
    ),
)

portfolio_value_decl = types.FunctionDeclaration(
    name="calculate_portfolio_value",
    description=(
        "Calculate the total market value of a portfolio given its ID. "
        "Returns per-holding breakdown, total value, cost basis, and gain/loss. "
        "The sample portfolio ID is PF-2024-001."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "portfolio_id": types.Schema(
                type=types.Type.STRING,
                description="The portfolio identifier, e.g. PF-2024-001.",
            ),
        },
        required=["portfolio_id"],
    ),
)

# Bundle all four declarations into a single Tool.
market_data_tools = types.Tool(
    function_declarations=[
        stock_price_decl,
        price_history_decl,
        exchange_rate_decl,
        portfolio_value_decl,
    ],
)


# ---------------------------------------------------------------------------
# 4. DISPATCH TABLE
# ---------------------------------------------------------------------------

TOOL_DISPATCH: dict[str, Any] = {
    "get_stock_price": get_stock_price,
    "get_price_history": get_price_history,
    "get_exchange_rate": get_exchange_rate,
    "calculate_portfolio_value": calculate_portfolio_value,
}


# ---------------------------------------------------------------------------
# 5. FUNCTION-CALLING LOOP (multi-turn)
# ---------------------------------------------------------------------------

def run_query(user_query: str, system_instruction: str | None = None) -> str:
    """Send a user query to Gemini and handle multiple rounds of tool calls.

    The loop continues until Gemini produces a plain-text response (no more
    function calls) or a safety limit on turns is reached.

    Args:
        user_query:         Natural-language question from the user.
        system_instruction: Optional system prompt to guide Gemini's behavior.

    Returns:
        Gemini's final natural-language answer.
    """
    print(f"\n{'='*70}")
    print(f"USER QUERY: {user_query}")
    print(f"{'='*70}")

    # Build the initial conversation.
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)],
        ),
    ]

    # Optional system instruction for persona / guardrails.
    config_kwargs: dict[str, Any] = {
        "tools": [market_data_tools],
        "temperature": 0.0,
    }
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction

    max_turns = 15  # Safety limit.
    for turn in range(max_turns):
        print(f"\n--- Turn {turn + 1} ---")

        response = client.models.generate_content(
            model=MODEL_ID,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )

        candidate = response.candidates[0]

        # Collect any function calls from this response.
        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call is not None
        ]

        if not function_calls:
            # No function calls -- this is the final text response.
            final_text = candidate.content.parts[0].text
            print(f"\nGEMINI FINAL RESPONSE:\n{final_text}")
            return final_text

        # Append Gemini's response (with function_call parts) to history.
        contents.append(candidate.content)

        # Execute each requested function.
        function_response_parts: list[types.Part] = []
        for fc in function_calls:
            func_name = fc.name
            func_args = dict(fc.args) if fc.args else {}

            # Convert any float args that should be int (e.g. days).
            if "days" in func_args and isinstance(func_args["days"], float):
                func_args["days"] = int(func_args["days"])

            print(f"  >> Tool call: {func_name}({json.dumps(func_args)})")

            func = TOOL_DISPATCH.get(func_name)
            if func is None:
                result = {"error": f"Unknown function: {func_name}"}
            else:
                result = func(**func_args)

            # For readability, truncate long history lists in the log.
            log_result = json.dumps(result)
            if len(log_result) > 500:
                log_result = log_result[:500] + "... (truncated)"
            print(f"  << Result: {log_result}")

            function_response_parts.append(
                types.Part.from_function_response(
                    name=func_name,
                    response=result,
                )
            )

        # Send all function results back to Gemini in a single turn.
        contents.append(
            types.Content(
                role="tool",
                parts=function_response_parts,
            )
        )

    return "Error: maximum function-calling turns exceeded."


# ---------------------------------------------------------------------------
# 6. DEMO SCENARIOS
# ---------------------------------------------------------------------------

def demo_portfolio_in_eur() -> None:
    """Scenario: 'What is my portfolio worth in EUR?'

    Expected Gemini behavior:
    1. Call calculate_portfolio_value("PF-2024-001") to get USD total.
    2. Call get_exchange_rate("USD", "EUR") to get the conversion rate.
    3. Multiply and present the result in a coherent response.
    """
    run_query(
        user_query=(
            "I have portfolio PF-2024-001. What is its total market value "
            "in Euros? Show me the USD value, the exchange rate, and the "
            "converted EUR value."
        ),
        system_instruction=(
            "You are a financial assistant for Acme Capital Management. "
            "Use the available tools to look up real-time data. Always "
            "show your calculations clearly and cite the data sources "
            "(tool calls) you used."
        ),
    )


def demo_compare_stocks() -> None:
    """Scenario: 'Compare AAPL vs MSFT performance over the last 30 days.'

    Expected Gemini behavior:
    1. Call get_price_history("AAPL", 30).
    2. Call get_price_history("MSFT", 30).
       (These may happen in parallel -- Gemini can emit both calls in one turn.)
    3. Summarize the trends and compare.
    """
    run_query(
        user_query=(
            "Compare AAPL vs MSFT stock performance over the last 30 days. "
            "Which one had better returns?"
        ),
    )


def demo_best_performer() -> None:
    """Scenario: 'Which stock in my portfolio gained the most today?'

    Expected Gemini behavior:
    Gemini should call get_stock_price for each holding in the portfolio
    (or call calculate_portfolio_value first to learn the tickers, then
    call get_stock_price for each) and compare the daily change_pct values.
    """
    run_query(
        user_query=(
            "Looking at portfolio PF-2024-001, which holding has the "
            "highest daily percentage gain today?"
        ),
    )


def demo_fx_conversion() -> None:
    """Scenario: 'Convert 10,000 USD to Japanese Yen.'

    Expected Gemini behavior:
    1. Call get_exchange_rate("USD", "JPY").
    2. Multiply 10,000 by the rate and present the result.
    """
    run_query(
        user_query="How much is 10,000 USD in Japanese Yen right now?",
    )


def demo_no_tool_needed() -> None:
    """Scenario: General financial knowledge question.

    Expected Gemini behavior:
    Gemini should answer from its training data without calling any tools,
    since no real-time data lookup is required.
    """
    run_query(
        user_query=(
            "Explain the difference between a market order and a limit "
            "order in stock trading."
        ),
    )


# ---------------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Module 2 - Market Data Tools: Multi-Tool Function Calling")
    print("=" * 70)
    print(f"Project:   {PROJECT_ID}")
    print(f"Location:  {LOCATION}")
    print(f"Model:     {MODEL_ID}")
    print(f"Portfolio: {SAMPLE_PORTFOLIO['portfolio_id']} "
          f"({SAMPLE_PORTFOLIO['owner']})")
    print(f"Holdings:  {len(SAMPLE_PORTFOLIO['holdings'])} positions")
    print("=" * 70)

    # Run each demo scenario.  Comment out any you want to skip.
    print("\n\n>>> DEMO 1: Portfolio value in EUR")
    demo_portfolio_in_eur()

    print("\n\n>>> DEMO 2: Compare AAPL vs MSFT")
    demo_compare_stocks()

    print("\n\n>>> DEMO 3: Best daily performer in portfolio")
    demo_best_performer()

    print("\n\n>>> DEMO 4: FX conversion (USD -> JPY)")
    demo_fx_conversion()

    print("\n\n>>> DEMO 5: General question (no tool call expected)")
    demo_no_tool_needed()

    print("\n" + "=" * 70)
    print("All demo scenarios complete.")
    print("=" * 70)
