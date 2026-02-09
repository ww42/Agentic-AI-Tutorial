# Agentic AI on Google Cloud — Financial Services Tutorial

A hands-on, production-oriented tutorial for building **agentic AI systems** on
**Google Cloud Platform** using **Gemini**, **Vertex AI**, and the
**Agent Development Kit (ADK)** — with every example grounded in
**Financial Services Industry (FSI)** use cases.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Google Cloud Platform                        │
│                                                                     │
│  ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐  │
│  │  Gemini API   │   │  Vertex AI Agent  │   │  Vertex AI Agent   │  │
│  │  (GenAI SDK)  │   │  Development Kit  │   │  Engine (Runtime)  │  │
│  │              │   │     (ADK)         │   │                    │  │
│  │ • Text Gen   │   │ • Agent class     │   │ • Sessions         │  │
│  │ • Embeddings │   │ • Runner          │   │ • Memory Bank      │  │
│  │ • Function   │   │ • Tools           │   │ • Code Execution   │  │
│  │   Calling    │   │ • Multi-Agent     │   │ • Managed Deploy   │  │
│  └──────┬───────┘   └────────┬─────────┘   └─────────┬──────────┘  │
│         │                    │                        │             │
│         └────────────────────┼────────────────────────┘             │
│                              │                                      │
│                    ┌─────────▼──────────┐                           │
│                    │   FSI Applications  │                           │
│                    │                     │                           │
│                    │ • Portfolio Mgmt    │                           │
│                    │ • AML / Compliance  │                           │
│                    │ • Loan Processing   │                           │
│                    │ • Document Q&A      │                           │
│                    │ • Risk Assessment   │                           │
│                    └─────────────────────┘                           │
└─────────────────────────────────────────────────────────────────────┘
```

## What You Will Build

```mermaid
graph LR
    subgraph "Module 1 – Foundations"
        A[Gemini API Basics] --> B[Structured Output]
    end
    subgraph "Module 2 – Function Calling"
        C[Tool Declaration] --> D[Market Data Tools]
    end
    subgraph "Module 3 – ADK Agents"
        E[Research Agent] --> F[Compliance Agent]
    end
    subgraph "Module 4 – Multi-Agent"
        G[Loan Pipeline] --> H[Ops Coordinator]
    end
    subgraph "Module 5 – RAG"
        I[Doc Indexing] --> J[Financial Q&A]
    end
    subgraph "Module 6 – Production"
        K[Agent Engine] --> L[Monitoring]
    end

    B --> C
    D --> E
    F --> G
    H --> I
    J --> K
```

## Agentic AI — How It Works

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent (ADK)
    participant L as Gemini LLM
    participant T as Tools

    U->>A: "Analyze my portfolio risk"
    A->>L: Prompt + Tools Schema
    L->>A: FunctionCall: get_portfolio()
    A->>T: Execute get_portfolio()
    T->>A: Portfolio data
    A->>L: Tool result + context
    L->>A: FunctionCall: get_market_data()
    A->>T: Execute get_market_data()
    T->>A: Market data
    A->>L: Tool result + context
    L->>A: Final analysis text
    A->>U: Risk report with recommendations
```

## Repository Structure

```
Agentic-AI-Tutorial/
│
├── README.md                         ← You are here
├── requirements.txt                  ← Python dependencies
├── pyproject.toml                    ← Project metadata
│
├── 01-foundations/                    ← Module 1: Gemini API Basics
│   ├── README.md                     ← Concepts & setup guide
│   └── 01_gemini_basics.py           ← Text gen, structured output, FSI prompts
│
├── 02-function-calling/              ← Module 2: Tool Use & Function Calling
│   ├── README.md                     ← Function calling concepts
│   ├── 01_basic_function_calling.py  ← Simple tool declaration & invocation
│   └── 02_market_data_tools.py       ← Multi-tool FSI orchestration
│
├── 03-adk-agents/                    ← Module 3: Agent Development Kit
│   ├── README.md                     ← ADK concepts (Agent, Runner, Session)
│   ├── 01_first_agent.py             ← Financial Research Assistant
│   └── 02_compliance_agent.py        ← AML / Compliance Monitoring Agent
│
├── 04-multi-agent-systems/           ← Module 4: Multi-Agent Orchestration
│   ├── README.md                     ← Orchestration patterns
│   ├── 01_sequential_pipeline.py     ← Loan Processing Pipeline
│   └── 02_coordinator_pattern.py     ← FSI Operations Coordinator
│
├── 05-rag-agent/                     ← Module 5: RAG for Financial Docs
│   ├── README.md                     ← RAG architecture for FSI
│   ├── 01_document_indexing.py       ← Embedding & indexing pipeline
│   └── 02_financial_qa_agent.py      ← Document Q&A Agent
│
├── 06-production/                    ← Module 6: Production on Vertex AI
│   ├── README.md                     ← Deployment & operations guide
│   ├── 01_agent_engine_deploy.py     ← Deploy to Agent Engine
│   └── 02_monitoring_eval.py         ← Monitoring & evaluation framework
│
└── utils/                            ← Shared utilities
    ├── __init__.py
    ├── fsi_data.py                   ← Mock FSI data (portfolios, transactions, loans)
    └── helpers.py                    ← Agent runner helpers & pretty printing
```

## Prerequisites

| Requirement | Details |
|---|---|
| **Python** | 3.10 or later |
| **GCP Project** | With billing enabled |
| **APIs Enabled** | Vertex AI API, Cloud AI Platform API |
| **Authentication** | `gcloud auth application-default login` or a service account key |
| **IAM Roles** | `roles/aiplatform.user` at minimum |

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/ww42/Agentic-AI-Tutorial.git
cd Agentic-AI-Tutorial

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure GCP credentials
export GOOGLE_CLOUD_PROJECT="your-project-id"
gcloud auth application-default login

# 5. Run your first example
python 01-foundations/01_gemini_basics.py
```

## Module Guide

### Module 1 — Foundations

**Goal:** Connect to Gemini, generate text, and extract structured financial data.

Key concepts: models, tokens, temperature, system instructions, Pydantic schemas.

**FSI examples:** Earnings report summarization, market sentiment analysis, financial data extraction.

### Module 2 — Function Calling

**Goal:** Declare tools and let Gemini decide when and how to call them.

Key concepts: function declarations, automatic tool dispatch, multi-step tool chains.

**FSI examples:** Real-time stock price lookup, currency conversion, portfolio valuation.

### Module 3 — ADK Agents

**Goal:** Build autonomous agents using Google's Agent Development Kit.

Key concepts: Agent, Runner, Session, ReAct loop, tool-augmented reasoning.

**FSI examples:** Financial research assistant, AML compliance monitoring agent.

### Module 4 — Multi-Agent Systems

**Goal:** Orchestrate multiple specialized agents for complex FSI workflows.

Key concepts: SequentialAgent, hierarchical orchestration, coordinator pattern, shared state.

**FSI examples:** End-to-end loan processing pipeline, FSI operations coordinator.

### Module 5 — RAG Agent

**Goal:** Build a retrieval-augmented agent for financial document Q&A.

Key concepts: embeddings, vector stores, chunking, citation, hallucination prevention.

**FSI examples:** Annual report Q&A, regulatory document search, risk disclosure analysis.

### Module 6 — Production Deployment

**Goal:** Deploy agents to Vertex AI Agent Engine and monitor them in production.

Key concepts: Agent Engine, managed runtime, sessions, memory bank, evaluation.

**FSI examples:** Production advisory agent, compliance evaluation framework.

## Key Concepts

### What is Agentic AI?

Agentic AI refers to AI systems that can **autonomously reason, plan, and take actions**
to achieve goals — going beyond simple prompt-response interactions. An agent:

1. **Perceives** — Receives a task or query from the user
2. **Reasons** — Uses an LLM to plan what steps to take
3. **Acts** — Calls tools, retrieves data, or delegates to sub-agents
4. **Observes** — Evaluates tool results and decides next steps
5. **Responds** — Synthesizes a final answer once the goal is met

### Why FSI?

Financial services is one of the highest-impact domains for agentic AI:

- **Data-rich environment** — Market data, transaction records, regulatory filings
- **Complex workflows** — Loan processing, compliance reviews, risk assessment
- **High accuracy requirements** — Financial calculations must be precise
- **Regulatory constraints** — Auditability, explainability, and compliance are mandatory
- **Multi-stakeholder** — Multiple specialized roles (analyst, compliance, risk, trading)

### Google Cloud AI Stack

```
┌────────────────────────────────────────────────┐
│              Applications & Agents              │
├────────────────────────────────────────────────┤
│         Agent Development Kit (ADK)             │
│    Agent, Runner, Session, Tools, Multi-Agent   │
├────────────────────────────────────────────────┤
│         Vertex AI Agent Engine                  │
│    Managed Runtime, Sessions, Memory Bank       │
├────────────────────────────────────────────────┤
│              Gemini Models                      │
│    Gemini 2.5 Flash / Pro, Embeddings           │
├────────────────────────────────────────────────┤
│           Google Cloud Platform                 │
│    IAM, VPC-SC, Cloud Logging, Monitoring       │
└────────────────────────────────────────────────┘
```

## FSI Use Cases Covered

| Use Case | Module | Agent Pattern |
|---|---|---|
| Earnings Report Summarization | 1 | Single LLM call |
| Market Sentiment Analysis | 1 | Structured output |
| Stock Price & FX Lookup | 2 | Function calling |
| Portfolio Valuation | 2 | Multi-tool orchestration |
| Financial Research | 3 | ReAct agent |
| AML / Compliance Monitoring | 3 | Reasoning agent with tools |
| Loan Processing Pipeline | 4 | Sequential multi-agent |
| Operations Center | 4 | Coordinator pattern |
| Regulatory Document Q&A | 5 | RAG agent |
| Production Advisory Agent | 6 | Deployed agent |

## References & Further Reading

### Official Documentation

- [Vertex AI Agent Builder Overview](https://docs.cloud.google.com/agent-builder/overview)
- [Agent Development Kit (ADK) Docs](https://google.github.io/adk-docs/)
- [ADK Python SDK — GitHub](https://github.com/google/adk-python)
- [Vertex AI Agent Engine](https://docs.cloud.google.com/agent-builder/agent-engine/overview)
- [Gemini API Reference](https://ai.google.dev/gemini-api/docs)
- [Function Calling Guide](https://ai.google.dev/gemini-api/docs/function-calling)

### Tutorials & Codelabs

- [Building AI Agents with Vertex AI Agent Builder — Google Codelab](https://codelabs.developers.google.com/devsite/codelabs/building-ai-agents-vertexai)
- [Multi-Agent AI Systems with Google Vertex AI, ADK, A2A, and MCP](https://www.tietoevry.com/en/blog/2025/07/building-multi-agents-google-ai-services/)
- [Building Scalable AI Agents: Design Patterns with Agent Engine](https://cloud.google.com/blog/topics/partners/building-scalable-ai-agents-design-patterns-with-agent-engine-on-google-cloud)
- [Building Agentic AI Systems for Financial Services](https://medium.com/@bijit211987/building-agentic-ai-systems-for-financial-services-4b15e84ad62d)

### FSI & Agentic AI

- [Google Cloud — The AI Agent Toolkit for FSI](https://cloud.google.com/resources/content/agentspace-fsi-ebook)
- [Agentic AI in Financial Services — Moody's](https://www.moodys.com/web/en/us/creditview/blog/agentic-ai-in-financial-services.html)
- [What is Agentic AI? — Google Cloud](https://cloud.google.com/discover/what-is-agentic-ai)

## License

This tutorial is provided under the [Apache 2.0 License](LICENSE).

> **Disclaimer:** This tutorial is for educational purposes only. The financial examples
> use simulated data and should not be used for actual investment decisions. Always consult
> qualified financial professionals for real financial advice.
