"""
Module 1 -- Script 1: Gemini Basics for Financial Services
==========================================================

This script demonstrates the foundational patterns for calling Google's Gemini
models via the ``google-genai`` SDK on Vertex AI.  Every example uses a
Financial Services Industry (FSI) scenario so you can see how these building
blocks apply to real-world banking, asset management, and insurance workflows.

Topics covered
--------------
1. Connecting to Gemini through the google-genai client.
2. Basic text generation -- summarising an earnings report.
3. Market-sentiment analysis with system instructions ("Financial Analyst" persona).
4. Structured output with Pydantic models -- extracting financial data as JSON.
5. Temperature control -- deterministic analysis vs. creative brainstorming.

Prerequisites
-------------
* A GCP project with the Vertex AI API enabled.
* Authentication configured (see README.md in this folder).
* Python dependencies installed::

    pip install -r requirements.txt

Usage::

    python 01-foundations/01_gemini_basics.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

# ---------------------------------------------------------------------------
# 0. Configuration
# ---------------------------------------------------------------------------
# Load environment variables from a .env file if present (see .env.example).
load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL_ID = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

console = Console()

# ---------------------------------------------------------------------------
# Import the google-genai SDK
# ---------------------------------------------------------------------------
# The `google.genai` package provides a unified Client that works with both
# the Vertex AI backend (vertexai=True) and the Generative AI Developer API.
# We use the Vertex AI backend throughout this tutorial because it integrates
# with GCP IAM, VPC-SC, CMEK, and other enterprise controls required in FSI.
from google import genai  # noqa: E402
from google.genai import types  # noqa: E402


def get_client() -> genai.Client:
    """Create and return a configured genai Client pointing at Vertex AI.

    The client handles authentication via Application Default Credentials
    (ADC).  Make sure you have run ``gcloud auth application-default login``
    or set ``GOOGLE_APPLICATION_CREDENTIALS`` before calling this function.
    """
    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
    )
    return client


# ===================================================================
# Example 1 -- Basic Text Generation: Earnings Report Summarisation
# ===================================================================

# A short excerpt modelled after a real earnings press release.
SAMPLE_EARNINGS_REPORT = """\
Meridian Bancorp, Inc. (NASDAQ: MRDN) -- Q4 2025 Earnings Release

Meridian Bancorp today reported fourth-quarter net income of $142 million, or
$1.87 per diluted share, compared with $128 million, or $1.68 per diluted
share, in Q3 2025 and $119 million, or $1.56 per diluted share, in Q4 2024.

Total revenue for Q4 2025 was $610 million, up 8% year-over-year. Net interest
income rose to $415 million driven by higher average loan balances and a 12 bps
expansion in net interest margin to 3.45%.  Non-interest income of $195 million
included strong gains from wealth management fees and capital markets activity.

Provision for credit losses was $38 million, reflecting a modest increase in
commercial real estate reserves.  Net charge-offs remained low at 0.22% of
average loans.  Total non-performing assets stood at 0.45% of total assets.

The efficiency ratio improved to 54.2% from 56.8% in the prior quarter. Total
deposits grew 5% quarter-over-quarter to $48.3 billion, with non-interest-
bearing deposits comprising 28% of total deposits.

For fiscal year 2026, management guides for mid-single-digit loan growth,
stable net interest margin in the 3.40%--3.50% range, and an efficiency ratio
target below 55%.  The Board declared a quarterly dividend of $0.52 per share
and authorized a new $300 million share repurchase program.
"""


def example_1_basic_generation(client: genai.Client) -> None:
    """Summarise an earnings report using a single Gemini call.

    This is the simplest possible invocation: pass a prompt string and
    receive a text response.  No system instruction, no schema, default
    temperature.
    """
    console.rule("[bold blue]Example 1: Basic Text Generation -- Earnings Summary")

    prompt = f"""\
You are reading the quarterly earnings press release below.  Provide a concise
executive summary (3-5 bullet points) highlighting:
- Revenue and earnings performance vs. prior periods
- Key profitability metrics (NIM, efficiency ratio)
- Credit quality trends
- Forward guidance and capital return plans

EARNINGS REPORT:
{SAMPLE_EARNINGS_REPORT}
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
    )

    console.print(Panel(
        Markdown(response.text),
        title="[bold]Earnings Summary (Default Settings)[/bold]",
        border_style="green",
    ))

    # ---- Inspecting usage metadata ----
    # Every response includes token counts which are important for cost
    # management and staying within context-window limits.
    if response.usage_metadata:
        meta = response.usage_metadata
        console.print(
            f"\n[dim]Token usage -- "
            f"prompt: {meta.prompt_token_count}, "
            f"response: {meta.candidates_token_count}, "
            f"total: {meta.total_token_count}[/dim]"
        )


# ===================================================================
# Example 2 -- System Instructions: Financial Analyst Persona
# ===================================================================

MARKET_NEWS_SNIPPET = """\
Federal Reserve holds rates steady at 4.25%-4.50% citing persistent inflation
above its 2% target.  Chair's statement highlights "ongoing uncertainty" in the
economic outlook.  Treasury yields rose sharply, with the 10-year hitting 4.65%.
Bank stocks slid 1.8% on the day as investors reassessed the rate path.
Regional bank index (KBW) dropped 2.3%.  Meanwhile, gold surged to $2,380/oz
as real yields compressed.  CPI data due next week is expected to show a slight
cooling in core inflation.  Several large-cap tech names rallied on AI-driven
revenue beats, creating a divergence between growth and value sectors.
"""


def example_2_system_instructions(client: genai.Client) -> None:
    """Use a system instruction to make Gemini respond as a Financial Analyst.

    System instructions are persistent directives that shape the model's
    persona, tone, and constraints across the entire conversation.  In FSI
    applications they are used to:

    - Enforce a professional, regulatory-aware tone.
    - Instruct the model to cite data sources.
    - Prevent the model from giving personal investment advice.
    - Establish compliance guardrails (e.g. "never recommend specific trades").
    """
    console.rule("[bold blue]Example 2: System Instructions -- Financial Analyst Persona")

    # The system instruction is passed via GenerateContentConfig, separate
    # from the user content.  It is prepended to every turn and is not
    # visible to the end user in a chat UI.
    system_instruction = """\
You are a Senior Financial Analyst at a top-tier investment bank.  Follow
these rules in every response:

1. Use precise financial terminology.
2. Reference specific data points (numbers, dates, percentages) when available.
3. Clearly separate FACTS from your ANALYSIS / OPINION.
4. Always note material risks and uncertainties.
5. Never provide personalised investment advice or recommend specific trades.
6. End with a brief "Outlook" section summarising your view.
"""

    prompt = f"""\
Analyse the following market news and provide:
1. A summary of macro conditions.
2. Impact assessment for the banking sector.
3. Key data points to watch over the next week.

NEWS:
{MARKET_NEWS_SNIPPET}
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,            # Low temperature for analytical precision
            max_output_tokens=1024,
        ),
    )

    console.print(Panel(
        Markdown(response.text),
        title="[bold]Market Analysis (Financial Analyst Persona)[/bold]",
        border_style="cyan",
    ))


# ===================================================================
# Example 3 -- Structured Output with Pydantic Models
# ===================================================================

# --- Define Pydantic schemas for the data we want to extract ---

class FinancialMetric(BaseModel):
    """A single financial metric extracted from a report."""
    metric_name: str = Field(description="Name of the metric, e.g. 'Net Income'")
    value: float = Field(description="Numeric value of the metric")
    unit: str = Field(description="Unit or denomination, e.g. 'USD millions', '%', 'bps'")
    period: str = Field(description="Reporting period, e.g. 'Q4 2025'")


class EarningsExtraction(BaseModel):
    """Structured extraction of key data from an earnings press release."""
    company_name: str = Field(description="Full legal name of the company")
    ticker: str = Field(description="Stock ticker symbol")
    report_period: str = Field(description="Fiscal period of the report, e.g. 'Q4 2025'")
    metrics: list[FinancialMetric] = Field(
        description="List of key financial metrics extracted from the report"
    )
    guidance_summary: str = Field(
        description="One-paragraph summary of forward-looking guidance"
    )
    sentiment: str = Field(
        description="Overall sentiment of the report: 'positive', 'negative', or 'neutral'"
    )
    key_risks: list[str] = Field(
        description="List of risk factors mentioned or implied in the report"
    )


def example_3_structured_output(client: genai.Client) -> None:
    """Extract structured financial data from an earnings report.

    Instead of free-form text, we ask Gemini to return a JSON object that
    conforms to our Pydantic ``EarningsExtraction`` schema.  This is done
    by passing ``response_mime_type`` and ``response_schema`` in the config.

    Why this matters in FSI:
    - Extracted data can feed directly into dashboards, risk engines, or
      data warehouses without manual parsing.
    - The Pydantic model serves as a contract between the LLM output and
      downstream systems.
    - Schema validation catches malformed outputs before they enter
      production pipelines.
    """
    console.rule("[bold blue]Example 3: Structured Output -- Financial Data Extraction")

    prompt = f"""\
Extract the key financial data from the earnings report below.  Return the
data as a structured JSON object.  Include all material metrics you can find
(revenue, net income, EPS, NIM, efficiency ratio, credit metrics, deposits,
dividends, etc.).

EARNINGS REPORT:
{SAMPLE_EARNINGS_REPORT}
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EarningsExtraction,
            temperature=0.0,            # Fully deterministic for data extraction
            max_output_tokens=2048,
        ),
    )

    # The response text is guaranteed to be valid JSON matching our schema.
    # We can parse it back into a Pydantic model for type-safe access.
    raw_json = response.text
    extraction = EarningsExtraction.model_validate_json(raw_json)

    # Pretty-print the structured result
    console.print(Panel(
        json.dumps(extraction.model_dump(), indent=2),
        title="[bold]Extracted Financial Data (Pydantic-validated JSON)[/bold]",
        border_style="magenta",
    ))

    # Demonstrate programmatic access to extracted fields
    console.print(f"\n[bold]Company:[/bold] {extraction.company_name} ({extraction.ticker})")
    console.print(f"[bold]Period:[/bold]  {extraction.report_period}")
    console.print(f"[bold]Sentiment:[/bold] {extraction.sentiment}")
    console.print(f"[bold]Metrics extracted:[/bold] {len(extraction.metrics)}")
    for m in extraction.metrics:
        console.print(f"  - {m.metric_name}: {m.value} {m.unit} ({m.period})")
    console.print(f"\n[bold]Key Risks:[/bold]")
    for risk in extraction.key_risks:
        console.print(f"  - {risk}")


# ===================================================================
# Example 4 -- Additional Structured Output: Transaction Risk Scoring
# ===================================================================

class TransactionRiskScore(BaseModel):
    """Risk assessment for a single financial transaction."""
    transaction_id: str = Field(description="Unique transaction identifier")
    risk_score: float = Field(
        description="Risk score from 0.0 (no risk) to 1.0 (highest risk)"
    )
    risk_level: str = Field(
        description="Categorical risk level: 'low', 'medium', 'high', or 'critical'"
    )
    red_flags: list[str] = Field(
        description="List of specific red flags or suspicious indicators identified"
    )
    recommendation: str = Field(
        description="Recommended action: 'approve', 'review', 'escalate', or 'block'"
    )


class TransactionBatchRiskReport(BaseModel):
    """Risk assessment for a batch of transactions."""
    batch_summary: str = Field(
        description="Executive summary of the overall batch risk profile"
    )
    total_transactions: int = Field(description="Number of transactions analysed")
    high_risk_count: int = Field(description="Number of transactions rated high or critical")
    transactions: list[TransactionRiskScore] = Field(
        description="Individual risk assessments for each transaction"
    )


# Sample transactions for AML screening (imported from utils if available,
# otherwise defined inline for self-contained execution).
SAMPLE_TRANSACTIONS_FOR_SCREENING = [
    {"tx_id": "TX-001", "date": "2025-12-01", "account": "ACC-1001",
     "type": "wire_transfer", "amount": 9_950.00, "currency": "USD",
     "counterparty": "Overseas Trading LLC", "country": "KY"},
    {"tx_id": "TX-002", "date": "2025-12-01", "account": "ACC-1001",
     "type": "wire_transfer", "amount": 9_900.00, "currency": "USD",
     "counterparty": "Overseas Trading LLC", "country": "KY"},
    {"tx_id": "TX-003", "date": "2025-12-02", "account": "ACC-1001",
     "type": "wire_transfer", "amount": 9_800.00, "currency": "USD",
     "counterparty": "Global Imports Co.", "country": "KY"},
    {"tx_id": "TX-004", "date": "2025-12-03", "account": "ACC-2002",
     "type": "ach_transfer", "amount": 150_000.00, "currency": "USD",
     "counterparty": "Smith Holdings", "country": "US"},
    {"tx_id": "TX-005", "date": "2025-12-05", "account": "ACC-3003",
     "type": "wire_transfer", "amount": 500_000.00, "currency": "USD",
     "counterparty": "Pharma Research AG", "country": "CH"},
]


def example_4_transaction_risk_scoring(client: genai.Client) -> None:
    """Score a batch of transactions for AML / fraud risk using structured output.

    This example shows how Gemini can be used as a first-pass risk scorer in
    an anti-money-laundering (AML) pipeline.  The model analyses transaction
    patterns and returns structured risk assessments that can feed into a
    case-management system.

    Important: In production, LLM-based risk scores would supplement -- not
    replace -- deterministic rules engines and human investigators.
    """
    console.rule("[bold blue]Example 4: Structured Output -- Transaction Risk Scoring")

    tx_text = json.dumps(SAMPLE_TRANSACTIONS_FOR_SCREENING, indent=2)

    prompt = f"""\
You are an AML (Anti-Money Laundering) compliance analyst.  Review the
following batch of transactions and assess each one for potential
suspicious activity.

Consider these common AML red flags:
- Structuring (splitting transactions to stay below reporting thresholds,
  e.g. multiple transactions just under $10,000)
- Unusual counterparty jurisdictions (high-risk countries)
- Rapid movement of funds with the same counterparty
- Round-dollar or near-round-dollar amounts
- Transactions inconsistent with account history

For each transaction, provide a risk score (0.0-1.0), risk level, specific
red flags identified, and a recommended action.

TRANSACTIONS:
{tx_text}
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TransactionBatchRiskReport,
            temperature=0.0,
            max_output_tokens=3000,
        ),
    )

    report = TransactionBatchRiskReport.model_validate_json(response.text)

    console.print(Panel(
        f"[bold]Batch Summary:[/bold] {report.batch_summary}\n"
        f"[bold]Total Transactions:[/bold] {report.total_transactions}\n"
        f"[bold]High/Critical Risk:[/bold] {report.high_risk_count}",
        title="[bold]AML Transaction Risk Report[/bold]",
        border_style="red",
    ))

    for tx in report.transactions:
        # Colour-code by risk level
        colour = {"low": "green", "medium": "yellow", "high": "red", "critical": "bold red"}.get(
            tx.risk_level, "white"
        )
        console.print(f"\n  [{colour}]{tx.transaction_id}[/{colour}] "
                       f"-- Score: {tx.risk_score:.2f} ({tx.risk_level.upper()}) "
                       f"-- Action: {tx.recommendation}")
        if tx.red_flags:
            for flag in tx.red_flags:
                console.print(f"    [dim]> {flag}[/dim]")


# ===================================================================
# Example 5 -- Temperature Control: Deterministic vs. Creative
# ===================================================================

def example_5_temperature_control(client: genai.Client) -> None:
    """Demonstrate how temperature affects output for the same FSI prompt.

    We send the *identical* prompt at three different temperature settings
    to illustrate the spectrum from deterministic analysis to creative
    brainstorming.

    FSI context:
    - Temperature 0.0 is ideal for compliance checks, data extraction, and
      regulatory reporting where consistency and accuracy are paramount.
    - Temperature 0.5 works well for balanced analytical narratives like
      research notes or client-facing summaries.
    - Temperature 1.0 is useful for brainstorming sessions, scenario
      generation, or creative strategy ideation -- tasks where diversity
      of ideas matters more than precision.
    """
    console.rule("[bold blue]Example 5: Temperature Control -- Analysis vs. Brainstorming")

    prompt = """\
A mid-size regional bank (total assets ~$15B) is considering entering the
embedded-finance space by offering Banking-as-a-Service (BaaS) APIs to
fintech partners.  What strategic considerations should the board evaluate?
"""

    temperature_configs = [
        (0.0, "Deterministic Analysis",  "green",  "Factual, consistent, repeatable"),
        (0.5, "Balanced Narrative",      "yellow", "Analytical with some variation"),
        (1.0, "Creative Brainstorming",  "red",    "Diverse ideas, exploratory"),
    ]

    for temp, label, colour, description in temperature_configs:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temp,
                max_output_tokens=512,     # Keep responses concise for comparison
            ),
        )

        console.print(Panel(
            Markdown(response.text),
            title=f"[bold {colour}]Temperature {temp} -- {label}[/bold {colour}]",
            subtitle=f"[dim]{description}[/dim]",
            border_style=colour,
        ))


# ===================================================================
# Main entry point
# ===================================================================

def main() -> None:
    """Run all examples sequentially.

    Each example is self-contained and demonstrates a specific Gemini
    capability applied to an FSI use case.  You can also import and call
    individual example functions from a notebook or another script.
    """
    console.print(Panel(
        "[bold]Module 1 -- Gemini Basics for Financial Services[/bold]\n\n"
        f"Project:  {PROJECT_ID}\n"
        f"Location: {LOCATION}\n"
        f"Model:    {MODEL_ID}",
        title="[bold cyan]Agentic AI Tutorial[/bold cyan]",
        border_style="cyan",
    ))

    # --- Validate configuration ---
    if PROJECT_ID == "your-project-id":
        console.print(
            "\n[bold yellow]WARNING:[/bold yellow] GOOGLE_CLOUD_PROJECT is not set.\n"
            "Please set it in your environment or .env file:\n"
            "  export GOOGLE_CLOUD_PROJECT=my-gcp-project-id\n"
            "\nSee the README.md in this folder for setup instructions.\n"
        )
        sys.exit(1)

    # --- Create the Gemini client ---
    client = get_client()
    console.print("[green]Client created successfully.[/green]\n")

    # --- Run each example ---
    # Example 1: Basic text generation -- earnings summarisation
    example_1_basic_generation(client)
    console.print()

    # Example 2: System instructions -- financial analyst persona
    example_2_system_instructions(client)
    console.print()

    # Example 3: Structured output -- financial data extraction
    example_3_structured_output(client)
    console.print()

    # Example 4: Structured output -- transaction risk scoring
    example_4_transaction_risk_scoring(client)
    console.print()

    # Example 5: Temperature control -- deterministic vs. creative
    example_5_temperature_control(client)
    console.print()

    # --- Done ---
    console.rule("[bold green]All examples completed successfully")
    console.print(
        "\n[bold]Next steps:[/bold]\n"
        "  1. Experiment with different temperature values and observe the changes.\n"
        "  2. Modify the Pydantic schemas to extract additional fields.\n"
        "  3. Try replacing 'gemini-2.5-flash' with 'gemini-2.5-pro' for comparison.\n"
        "  4. Move on to 02_prompt_engineering.py for advanced prompting techniques.\n"
    )


if __name__ == "__main__":
    main()
