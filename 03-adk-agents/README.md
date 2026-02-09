# Module 3 -- ADK Agents: Building Intelligent Financial Services Agents

## Overview

This module introduces **Google's Agent Development Kit (ADK)**, a Python
framework for building, orchestrating, and deploying AI agents on Google Cloud.
While previous modules covered calling Gemini directly and using function
calling for structured tool use, this module shows how ADK elevates those
primitives into *autonomous agents* that **reason**, **plan**, and **act** in
multi-step loops.

Every example in this module uses **Financial Services Industry (FSI)**
scenarios -- portfolio analysis, compliance monitoring, and AML transaction
review -- so you can see how agentic patterns apply to real regulated-industry
workflows.

---

## What Is ADK?

The Agent Development Kit (ADK) is an open-source, code-first Python framework
from Google that provides:

| Concept | What It Does |
|---------|-------------|
| **Agent** | The core reasoning unit. Wraps a Gemini model together with an instruction (system prompt), a description, and a set of tools it can invoke. |
| **Runner** | The execution engine. Sends messages to an agent, orchestrates the ReAct loop, manages sessions, and streams events back to your code. |
| **Session** | A conversation thread. Holds the message history and any state the agent accumulates across turns. `InMemorySessionService` is the simplest backend; production deployments can persist sessions to Firestore, Cloud SQL, etc. |
| **Tools** | Plain Python functions (or more advanced `Tool` subclasses) that the agent can call during its reasoning. ADK inspects the function signature and docstring to build the tool schema automatically. |

### Key Imports

```python
from google.adk.agents import Agent          # also available as LlmAgent
from google.adk.runners import Runner, InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.genai import types               # Content, Part, etc.
```

---

## Agents vs. Simple Function Calling

In Module 2 you saw *function calling*, where the model proposes a single tool
invocation and your code decides what to do with the result. That is a
**one-shot** pattern -- the model gets one chance to pick a tool per turn.

An ADK **Agent** goes far beyond that:

1. **Multi-step reasoning** -- The agent can call a tool, inspect the result,
   decide it needs more information, call another tool, and repeat until it has
   enough evidence to answer.
2. **Autonomous planning** -- The instruction tells the agent *what* it should
   accomplish and *how* it should think, but the agent chooses the specific
   sequence of tool calls at runtime.
3. **State and memory** -- The session preserves conversation history across
   turns, so the agent can refer back to earlier findings without re-fetching.
4. **Composability** -- Agents can delegate to sub-agents, enabling
   sophisticated multi-agent architectures (covered in later modules).

---

## The ReAct Loop (Reason + Act)

ADK agents follow the **ReAct** pattern
([Yao et al., 2022](https://arxiv.org/abs/2210.03629)):

1. **Observe** -- receive the user query plus any prior context.
2. **Reason** -- the LLM produces an internal chain-of-thought about what
   information it needs.
3. **Act** -- the LLM emits a *function call* (tool invocation).
4. **Observe** -- the tool result is fed back into the context.
5. **Repeat** steps 2-4 until the LLM decides it has a complete answer.
6. **Respond** -- the LLM produces a final natural-language answer.

This loop runs automatically inside the Runner. Your code simply sends a
message and iterates over the streamed events.

```
User Query
    |
    v
+-------------------------------------------+
|              ADK  Runner                  |
|                                           |
|   +-------+    +-------+    +---------+   |
|   | Agent |<-->|  LLM  |<-->|  Tools  |   |
|   +-------+    +-------+    +---------+   |
|       ^                          |        |
|       |     Session / State      |        |
|       +--------------------------+        |
+-------------------------------------------+
    |
    v
Agent Response
```

### Mermaid Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant R as Runner
    participant A as Agent (Gemini LLM)
    participant T as Tools

    U->>R: send query
    R->>A: forward query + session history

    loop ReAct Loop (until final answer)
        A->>A: Reason (chain-of-thought)
        A->>T: function_call(tool_name, args)
        T-->>A: function_response(result)
    end

    A->>R: final text response
    R->>U: stream response events
```

---

## Agent State Management and Memory

Each agent conversation lives inside a **Session**. ADK provides pluggable
session backends:

| Backend | Use Case |
|---------|----------|
| `InMemorySessionService` | Tutorials, prototyping, unit tests. State is lost when the process exits. |
| `DatabaseSessionService` | Production. Backed by Cloud SQL or AlloyDB for durable, multi-instance state. |
| `VertexAiSessionService` | Managed sessions on Vertex AI Agent Engine. |

Within a session, you can also store **agent state** -- a dict of key/value
pairs that persists across turns. This is useful for tracking things like:

- A compliance case number being investigated
- Portfolio context the user has already provided
- Running totals or intermediate calculations

State is read and written via `session.state` and is available to the agent's
instruction template through the `{state}` placeholder.

---

## Files in This Module

| File | Description |
|------|-------------|
| `01_first_agent.py` | **Financial Research Assistant** -- your first ADK agent. Demonstrates Agent, Runner, tools, and the ReAct loop with stock-price and market-news tools. |
| `02_compliance_agent.py` | **Compliance / AML Monitoring Agent** -- reviews transactions for suspicious patterns, checks sanctions lists, profiles customers, and files SAR reports. Shows multi-step tool chaining for a regulated workflow. |

---

## Prerequisites

```bash
# From the repository root
pip install -r requirements.txt

# Make sure your GCP project is configured
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"     # or your preferred region
```

Run any script directly:

```bash
python 03-adk-agents/01_first_agent.py
python 03-adk-agents/02_compliance_agent.py
```

---

## Key Takeaways

1. **Agents are autonomous loops**, not one-shot calls. ADK's Runner manages
   the observe-reason-act cycle for you.
2. **Tools are just Python functions.** ADK reads the signature and docstring
   to build the schema -- no manual JSON schema required.
3. **Sessions give agents memory.** Conversation history and custom state
   persist across turns, enabling multi-turn investigations.
4. **Instructions shape behavior.** A well-crafted system instruction is the
   primary lever for controlling how an agent reasons and which tools it
   reaches for.
5. **FSI demands guardrails.** Even autonomous agents must operate within
   compliance boundaries -- always include disclaimers, audit trails, and
   human-in-the-loop checkpoints for production financial workflows.
