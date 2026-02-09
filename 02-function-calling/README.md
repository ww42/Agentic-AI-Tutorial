# Module 2: Function Calling with Gemini

## Overview

Function calling is the foundational mechanism that transforms a large language model
from a text generator into an **agent** that can take actions in the real world. Instead
of asking Gemini to *describe* how to look up a stock price, you give it a declared
function and let it *decide* when to invoke that function on your behalf.

This module teaches you how Gemini's function-calling capability works, why it matters
for the Financial Services Industry (FSI), and how to build reliable tool-augmented
workflows on Google Cloud using the `google-genai` SDK.

---

## Why Function Calling Matters for FSI

Financial services firms operate under strict regulatory, auditability, and accuracy
requirements. Hallucinated numbers in a portfolio valuation or a compliance report can
have legal and financial consequences. Function calling addresses this by keeping the
LLM out of the data path:

| Challenge | How Function Calling Helps |
|---|---|
| **Data accuracy** | Gemini never fabricates market data -- it calls a verified function that queries an authoritative source. |
| **Auditability** | Every tool invocation is a discrete, loggable event with structured inputs and outputs. |
| **Access control** | Functions run in *your* environment, behind *your* IAM policies and network perimeter. |
| **Determinism** | Business logic (risk formulas, regulatory checks) lives in code you control, not in a probabilistic model. |
| **Separation of concerns** | The model handles natural-language understanding and orchestration; your code handles data retrieval and computation. |

---

## How Gemini Function Calling Works

The Gemini function-calling cycle has three distinct phases:

```
                +------------------+
                |   User Prompt    |
                +--------+---------+
                         |
                         v
           +-------------+-------------+
           |         Gemini Model       |
           |  (receives prompt + tool   |
           |   declarations)            |
           +-------------+-------------+
                         |
              (1) DECLARE: Gemini inspects
                  the tool schemas and decides
                  whether a function call is
                  needed to answer the query.
                         |
                         v
              +----------+----------+
              |   Function Call(s)   |  <-- structured JSON returned by Gemini
              |   e.g. get_stock_   |      with function name + arguments
              |   price(ticker=     |
              |   "AAPL")           |
              +----------+----------+
                         |
              (2) CALL: Your application
                  executes the function locally
                  (or via API) and collects the
                  result.
                         |
                         v
              +----------+----------+
              |   Function Result    |  <-- you send the result back to Gemini
              |   {"price": 242.50,  |
              |    "change": +1.2%}  |
              +----------+----------+
                         |
              (3) RESPOND: Gemini synthesises
                  the function result into a
                  natural-language answer.
                         |
                         v
                +--------+---------+
                |  Final Response   |
                |  "Apple is        |
                |   currently       |
                |   trading at..."  |
                +------------------+
```

### Key points

1. **Gemini never executes code.** It returns a *structured request* to call a function.
   Your application is responsible for actually running the function.
2. **Multiple calls in one turn.** Gemini can request several function calls in a single
   response (parallel calls) or across multiple conversational turns (sequential calls).
3. **Schema-driven.** You declare functions using JSON Schema or Python type annotations.
   Gemini uses these schemas to decide which function to call and how to populate the
   arguments.

---

## Scripts in This Module

| File | Description |
|---|---|
| `01_basic_function_calling.py` | Minimal end-to-end example with two financial tools (`get_stock_price`, `get_exchange_rate`). Shows how to declare tools, send a prompt, handle the function-call response, and feed results back to Gemini. |
| `02_market_data_tools.py` | A richer scenario with four tools and a simulated portfolio. Demonstrates Gemini orchestrating **multiple sequential tool calls** to answer complex questions like *"What is my portfolio worth in EUR?"* and *"Compare AAPL vs MSFT performance over the last 30 days."* |

### Running the scripts

```bash
# Make sure you are authenticated and have a project set
export GOOGLE_CLOUD_PROJECT="your-project-id"

# Run from the repository root so that `utils` is on the Python path
python 02-function-calling/01_basic_function_calling.py
python 02-function-calling/02_market_data_tools.py
```

---

## Best Practices for Tool Design in Regulated Industries

### 1. Keep tool schemas narrow and explicit

Each function should do **one thing well**. A `get_stock_price` tool should not also
place trades. Narrow schemas make it easier to audit what the model can and cannot do.

### 2. Validate inputs before execution

Never trust the model's arguments blindly. Validate ticker symbols against an allowlist,
clamp date ranges, and reject nonsensical parameters before hitting a downstream API.

```python
ALLOWED_TICKERS = {"AAPL", "MSFT", "JPM", ...}

def get_stock_price(ticker: str) -> dict:
    if ticker.upper() not in ALLOWED_TICKERS:
        return {"error": f"Ticker {ticker} is not in the approved universe."}
    ...
```

### 3. Return structured data, not prose

Functions should return dictionaries or JSON objects, not pre-formatted sentences.
Let Gemini handle the natural-language formatting. Structured returns are easier to
log, validate, and test.

### 4. Log every tool invocation

In FSI, auditability is non-negotiable. Log the function name, arguments, raw result,
and timestamp for every invocation. This creates a compliance-friendly trail.

### 5. Enforce human-in-the-loop for write operations

Read-only tools (fetching prices, running calculations) can often be automated. But any
tool that **modifies state** (placing an order, updating a record) should require explicit
human approval before execution.

### 6. Use deterministic implementations

Avoid randomness or non-reproducible behavior in production tools. Mock data is fine for
tutorials (as we do here), but production tools should return deterministic results from
trusted data sources.

### 7. Handle errors gracefully

If an API call fails, return a structured error rather than raising an exception. This
lets Gemini report the issue to the user conversationally rather than crashing the
application.

```python
def get_stock_price(ticker: str) -> dict:
    try:
        result = market_data_api.get_quote(ticker)
        return {"ticker": ticker, "price": result.price, ...}
    except MarketDataError as e:
        return {"error": str(e), "ticker": ticker}
```

---

## Next Steps

Once you are comfortable with function calling, continue to
**Module 3** where we introduce the **Agent Development Kit (ADK)** and build
multi-tool agents that can plan, reason, and maintain state across conversations.
