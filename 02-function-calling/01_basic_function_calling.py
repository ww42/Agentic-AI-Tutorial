"""
Module 2 - Script 1: Basic Function Calling with Gemini
========================================================

This script demonstrates the core function-calling pattern using the
google-genai SDK and Vertex AI.  We declare two simple financial tools
-- get_stock_price and get_exchange_rate -- and let Gemini decide when
to call them in response to natural-language user queries.

Learning objectives
-------------------
1. How to declare tools using ``types.FunctionDeclaration``.
2. How to send a user prompt along with tool declarations.
3. How to detect a function-call response, execute the function locally,
   and feed the result back to Gemini.
4. How to handle **sequential** multi-turn tool calls (Gemini asks for
   one function, gets the result, then asks for another).

Prerequisites
-------------
* ``google-genai`` >= 1.10.0
* A GCP project with the Vertex AI API enabled.
* The GOOGLE_CLOUD_PROJECT environment variable set to your project ID.

Usage
-----
    python 02-function-calling/01_basic_function_calling.py
"""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. CONFIGURE THE CLIENT
# ---------------------------------------------------------------------------
# We use the Vertex AI backend so that all traffic stays within GCP.
# Adjust `project` and `location` to match your environment, or set
# GOOGLE_CLOUD_PROJECT in your shell.

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL_ID = "gemini-2.0-flash"

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)


# ---------------------------------------------------------------------------
# 2. DEFINE THE TOOL FUNCTIONS (mock implementations)
# ---------------------------------------------------------------------------
# In production these would call a real market-data API (e.g. Bloomberg,
# Refinitiv, or a Cloud Run microservice).  For this tutorial we return
# hard-coded data so the example runs without external dependencies.

def get_stock_price(ticker: str) -> dict:
    """Get the current stock price for a given ticker symbol.

    Args:
        ticker: The stock ticker symbol (e.g. "AAPL", "JPM").

    Returns:
        A dictionary containing the price, daily change, and currency.
    """
    mock_prices = {
        "AAPL": {"price": 242.50, "change_pct": 1.2},
        "JPM":  {"price": 210.30, "change_pct": -0.4},
        "MSFT": {"price": 445.60, "change_pct": 0.8},
        "GOOGL": {"price": 192.40, "change_pct": -0.2},
    }
    data = mock_prices.get(ticker.upper(), {"price": 100.00, "change_pct": 0.0})
    return {
        "ticker": ticker.upper(),
        "price": data["price"],
        "change_pct": data["change_pct"],
        "currency": "USD",
    }


def get_exchange_rate(currency_from: str, currency_to: str) -> dict:
    """Get the current exchange rate between two currencies.

    Args:
        currency_from: Source currency code (e.g. "USD").
        currency_to:   Target currency code (e.g. "EUR").

    Returns:
        A dictionary containing the exchange rate and currency pair.
    """
    mock_rates = {
        ("USD", "EUR"): 0.92,
        ("USD", "GBP"): 0.79,
        ("USD", "JPY"): 149.50,
        ("EUR", "USD"): 1.09,
        ("GBP", "USD"): 1.27,
    }
    pair = (currency_from.upper(), currency_to.upper())
    rate = mock_rates.get(pair, 1.0)
    return {
        "from": currency_from.upper(),
        "to": currency_to.upper(),
        "rate": rate,
    }


# ---------------------------------------------------------------------------
# 3. BUILD THE TOOL DECLARATIONS
# ---------------------------------------------------------------------------
# We create a types.Tool containing FunctionDeclaration objects.  Each
# declaration describes the function's name, purpose, and parameter schema
# so that Gemini knows when and how to call it.

stock_price_declaration = types.FunctionDeclaration(
    name="get_stock_price",
    description="Get the current stock price for a given ticker symbol.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "ticker": types.Schema(
                type=types.Type.STRING,
                description="The stock ticker symbol, e.g. AAPL, JPM, MSFT.",
            ),
        },
        required=["ticker"],
    ),
)

exchange_rate_declaration = types.FunctionDeclaration(
    name="get_exchange_rate",
    description="Get the current exchange rate between two currencies.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "currency_from": types.Schema(
                type=types.Type.STRING,
                description="The source currency code, e.g. USD.",
            ),
            "currency_to": types.Schema(
                type=types.Type.STRING,
                description="The target currency code, e.g. EUR.",
            ),
        },
        required=["currency_from", "currency_to"],
    ),
)

# Bundle declarations into a single Tool object.
financial_tools = types.Tool(
    function_declarations=[stock_price_declaration, exchange_rate_declaration],
)


# ---------------------------------------------------------------------------
# 4. MAP FUNCTION NAMES TO IMPLEMENTATIONS
# ---------------------------------------------------------------------------
# This dispatch table lets us look up and execute the right function when
# Gemini returns a function-call request.

TOOL_DISPATCH: dict[str, Any] = {
    "get_stock_price": get_stock_price,
    "get_exchange_rate": get_exchange_rate,
}


# ---------------------------------------------------------------------------
# 5. THE CORE FUNCTION-CALLING LOOP
# ---------------------------------------------------------------------------

def run_function_calling_loop(user_query: str) -> str:
    """Send a user query to Gemini and handle any function calls.

    This function implements the full Declare -> Call -> Respond cycle:

    1. Send the user query together with our tool declarations.
    2. If Gemini responds with one or more function calls, execute them
       locally and send the results back.
    3. Repeat step 2 until Gemini produces a final text response (it may
       chain multiple calls across turns).
    4. Return the final natural-language answer.

    Args:
        user_query: The natural-language question from the user.

    Returns:
        Gemini's final text response incorporating the tool results.
    """
    print(f"\n{'='*70}")
    print(f"USER QUERY: {user_query}")
    print(f"{'='*70}")

    # -- Initial request ------------------------------------------------
    # We pass the tools list so Gemini can decide whether to use them.
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)],
        )
    ]

    # Keep looping as long as Gemini requests function calls.
    max_turns = 10  # Safety limit to prevent infinite loops.
    for turn in range(max_turns):
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=[financial_tools],
                temperature=0.0,  # Low temperature for factual tool use.
            ),
        )

        # -- Check if the response contains function calls ---------------
        candidate = response.candidates[0]
        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call is not None
        ]

        if not function_calls:
            # No function calls -- Gemini produced a final text answer.
            final_text = candidate.content.parts[0].text
            print(f"\nGEMINI RESPONSE:\n{final_text}")
            return final_text

        # -- Execute each function call locally --------------------------
        # Append Gemini's response (which contains the function_call parts)
        # to the conversation so the model sees its own request.
        contents.append(candidate.content)

        function_response_parts: list[types.Part] = []
        for fc in function_calls:
            func_name = fc.name
            func_args = dict(fc.args) if fc.args else {}

            print(f"\n  >> Gemini requested: {func_name}({json.dumps(func_args)})")

            # Look up and execute the function.
            func = TOOL_DISPATCH.get(func_name)
            if func is None:
                result = {"error": f"Unknown function: {func_name}"}
            else:
                result = func(**func_args)

            print(f"  << Result: {json.dumps(result)}")

            # Wrap the result in a FunctionResponse Part.
            function_response_parts.append(
                types.Part.from_function_response(
                    name=func_name,
                    response=result,
                )
            )

        # -- Send the function results back to Gemini --------------------
        # We add a new Content with role="tool" (or "function") containing
        # all function responses for this turn.
        contents.append(
            types.Content(
                role="tool",
                parts=function_response_parts,
            )
        )

    # If we exhaust the turn limit, return what we have.
    return "Error: maximum function-calling turns exceeded."


# ---------------------------------------------------------------------------
# 6. DEMO QUERIES
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Module 2 - Basic Function Calling with Gemini")
    print("=" * 70)
    print(f"Project:  {PROJECT_ID}")
    print(f"Location: {LOCATION}")
    print(f"Model:    {MODEL_ID}")

    # --- Example 1: Simple single-tool call ---
    # Gemini should call get_stock_price("AAPL") and then summarize.
    run_function_calling_loop("What is the current stock price of Apple?")

    # --- Example 2: Single-tool call with different ticker ---
    # Gemini should call get_stock_price("JPM").
    run_function_calling_loop("How is JPMorgan stock doing today?")

    # --- Example 3: Different tool ---
    # Gemini should call get_exchange_rate("USD", "EUR").
    run_function_calling_loop("What is the USD to EUR exchange rate?")

    # --- Example 4: Multi-tool sequential calls ---
    # Gemini needs to (a) get the AAPL price in USD, then (b) convert it
    # to GBP.  This requires two sequential function calls.
    run_function_calling_loop(
        "What is Apple's stock price in British Pounds?"
    )

    # --- Example 5: Query that does NOT need a tool ---
    # Gemini should answer from general knowledge without calling any tool.
    run_function_calling_loop(
        "What does a P/E ratio tell an investor?"
    )

    print("\n" + "=" * 70)
    print("All examples complete.")
    print("=" * 70)
