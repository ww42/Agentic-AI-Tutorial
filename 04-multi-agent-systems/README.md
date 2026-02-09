# Module 4 -- Multi-Agent Systems with Google ADK

## Overview

Real-world financial services workflows rarely fit inside a single prompt.  A
loan application must be verified, scored, risk-assessed, **and** decided.  A
trade must be priced, checked for compliance, allocated, **and** settled.  Each
step requires different data, different rules, and often different regulatory
sign-off.

**Multi-agent systems** let you decompose these complex processes into
*specialised, single-responsibility agents* that collaborate through
well-defined orchestration patterns.  Google's Agent Development Kit (ADK)
provides first-class primitives for building these systems on top of Gemini
models running on Vertex AI.

---

## Why Multi-Agent Systems Matter for FSI

| Challenge in FSI | How Multi-Agent Systems Help |
|---|---|
| **Separation of concerns** | Each agent encapsulates one domain (credit, compliance, risk, etc.) so changes to one policy do not ripple across the whole system. |
| **Specialised expertise** | Agents can carry dedicated system prompts, tools, and retrieval sources tuned to their domain. A compliance agent can reference the latest FINRA rules; a credit agent can call bureau APIs. |
| **Auditability** | Because each agent produces its own output, you get a clear decision trail -- critical for regulators who want to see *why* a loan was approved or a trade was flagged. |
| **Parallel execution** | Independent analyses (e.g., market risk vs. credit risk) can run concurrently, cutting end-to-end latency. |
| **Graceful scaling** | Adding a new specialist (say, an ESG scoring agent) requires wiring in one more sub-agent rather than rewriting a monolithic prompt. |

---

## ADK Agent Orchestration Patterns

ADK offers several building blocks for composing agents.

### 1. Sequential Pattern (`SequentialAgent`)

Sub-agents execute **one after another**, each receiving the accumulated state
from all previous agents.  Use this when later steps depend on earlier
outputs -- e.g., you cannot assess risk until you have a credit score.

```python
from google.adk.agents import Agent, SequentialAgent

pipeline = SequentialAgent(
    name="loan_pipeline",
    sub_agents=[doc_agent, credit_agent, risk_agent, decision_agent],
)
```

### 2. Parallel Pattern (`ParallelAgent`)

Sub-agents execute **concurrently** and their results are merged.  Use this
when analyses are independent -- e.g., running market-risk and compliance
checks at the same time.

```python
from google.adk.agents import Agent, ParallelAgent

parallel_review = ParallelAgent(
    name="parallel_review",
    sub_agents=[market_risk_agent, compliance_agent, liquidity_agent],
)
```

### 3. Hierarchical / Coordinator Pattern (Parent `Agent` with `sub_agents`)

A parent **coordinator agent** uses an LLM to decide *which* sub-agents to
invoke and in what order.  The coordinator reads the user's request, reasons
about which specialists are needed, delegates work via transfer-of-control, and
synthesises a final answer.

```python
coordinator = Agent(
    name="fsi_ops_coordinator",
    model="gemini-2.5-flash",
    instruction="You coordinate FSI operations. Delegate to the appropriate specialist.",
    sub_agents=[market_analyst, compliance_officer, portfolio_manager],
)
```

---

## Architecture: Loan Processing Pipeline

The following diagram shows a sequential multi-agent pipeline for processing a
commercial loan application -- the exact system built in
`01_sequential_pipeline.py`.

```mermaid
flowchart LR
    A["Loan Application\n(from utils.fsi_data)"] --> B

    subgraph pipeline["SequentialAgent: loan_pipeline"]
        direction LR
        B["1. Document Verification\nAgent"]
        C["2. Credit Analysis\nAgent"]
        D["3. Risk Assessment\nAgent"]
        E["4. Decision\nAgent"]
        B -->|"verified\napplication"| C
        C -->|"credit\nreport"| D
        D -->|"risk\ncategory"| E
    end

    E --> F["Final Decision\n(approve / deny / refer)"]

    style pipeline fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    style B fill:#34a853,color:#fff
    style C fill:#fbbc04,color:#000
    style D fill:#ea4335,color:#fff
    style E fill:#4285f4,color:#fff
```

## Architecture: Coordinator Operations Center

The coordinator pattern used in `02_coordinator_pattern.py` looks like this:

```mermaid
flowchart TB
    U["User Query"] --> COORD

    subgraph center["FSI Operations Center"]
        COORD["Coordinator Agent\n(routes & synthesises)"]
        MA["Market Analyst\nAgent"]
        CO["Compliance Officer\nAgent"]
        PM["Portfolio Manager\nAgent"]
        RA["Risk Analyst\nAgent"]

        COORD -->|"market questions"| MA
        COORD -->|"regulatory checks"| CO
        COORD -->|"portfolio actions"| PM
        COORD -->|"risk evaluation"| RA
    end

    MA --> COORD
    CO --> COORD
    PM --> COORD
    RA --> COORD
    COORD --> R["Synthesised Response"]

    style center fill:#e8f0fe,stroke:#4285f4,stroke-width:2px
    style COORD fill:#4285f4,color:#fff
    style MA fill:#34a853,color:#fff
    style CO fill:#ea4335,color:#fff
    style PM fill:#fbbc04,color:#000
    style RA fill:#ff6d01,color:#fff
```

---

## Best Practices for Agent Communication and Shared State

### 1. Use Session State as the Shared Blackboard

ADK runners maintain a **session** object whose `state` dictionary is visible
to every agent in a pipeline.  Agents write structured results into state keys
so downstream agents can consume them deterministically.

```python
# Inside a tool used by the credit_agent
def evaluate_credit(ctx: ToolContext, applicant_data: str) -> dict:
    result = {"credit_score": 742, "grade": "A-"}
    ctx.state["credit_report"] = result   # downstream agents read this
    return result
```

### 2. Keep Agent Instructions Focused

Each agent should have a narrow, well-defined instruction.  Avoid "do
everything" prompts.  A good rule of thumb: if the instruction exceeds one
short paragraph, the agent is probably doing too much.

### 3. Define Clear Data Contracts

Document what keys each agent reads from and writes to session state.  Treat
these keys like an API contract between microservices.

| Agent | Reads | Writes |
|---|---|---|
| Document Verifier | `loan_application` | `doc_verification` |
| Credit Analyst | `loan_application`, `doc_verification` | `credit_report` |
| Risk Assessor | `loan_application`, `credit_report` | `risk_assessment` |
| Decision Maker | `credit_report`, `risk_assessment` | `final_decision` |

### 4. Prefer Structured Tool Outputs

Have tools return dictionaries (not free-form text) so that downstream agents
and tools can parse results reliably.

### 5. Limit Agent Autonomy in High-Stakes Domains

In regulated FSI workflows, prefer **sequential** pipelines with deterministic
hand-offs over fully autonomous coordinator patterns.  Reserve the coordinator
pattern for advisory or exploratory tasks where the LLM's routing judgment adds
value without regulatory risk.

### 6. Log Everything

Every agent's output becomes part of the audit trail.  Use the helper
`print_event` from `utils.helpers` during development, and persist session
transcripts in production for regulatory compliance.

---

## Files in This Module

| File | Description |
|---|---|
| `01_sequential_pipeline.py` | Sequential loan processing pipeline using `SequentialAgent` |
| `02_coordinator_pattern.py` | Coordinator-based FSI operations center using hierarchical `Agent` with `sub_agents` |

---

## Prerequisites

```bash
pip install -r requirements.txt
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"  # optional, defaults to us-central1
```

Make sure you have Vertex AI API enabled and appropriate credentials configured.

---

## Running the Examples

```bash
# Sequential loan pipeline
python 04-multi-agent-systems/01_sequential_pipeline.py

# Coordinator operations center
python 04-multi-agent-systems/02_coordinator_pattern.py
```
