# Module 6: Deploying Agents to Production on Vertex AI

## Overview

Moving an agentic AI application from a local prototype to a production service
requires much more than a `docker push`.  This module covers the **Vertex AI
Agent Engine**, Google Cloud's managed runtime for hosting, scaling, and
operating ADK-based agents.  Every example uses Financial Services Industry
(FSI) scenarios so the security, compliance, and auditability requirements feel
real rather than theoretical.

---

## What Is Vertex AI Agent Engine?

Agent Engine (formerly "Reasoning Engine") is a fully-managed service that lets
you deploy an ADK agent with a single API call.  Google Cloud handles:

| Capability | What It Provides |
|---|---|
| **Managed Runtime** | Auto-scaling containers, health checks, rollback |
| **Sessions Service** | Per-user, multi-turn conversation state |
| **Memory Bank** | Long-term memory that persists across sessions |
| **Code Execution** | Sandboxed Python execution inside the agent |
| **Integrated Auth** | IAM-based access control, VPC Service Controls |

For FSI workloads this means you do **not** need to build your own session
store, worry about container orchestration, or implement request routing --
Agent Engine handles it all inside Google's compliance boundary.

---

## Deployment Architecture

A robust FSI deployment moves through three stages: **local development**,
**staging**, and **production**.  Each stage adds progressively more controls.

```mermaid
flowchart LR
    subgraph DEV ["Local Development"]
        A[ADK Agent Code] --> B[InMemoryRunner]
        B --> C[Local Testing<br/>pytest / manual]
    end

    subgraph STAGING ["Staging Environment"]
        D[agent_engines.create] --> E[Agent Engine<br/>Staging Project]
        E --> F[Integration Tests<br/>& Eval Suite]
        F --> G{Pass?}
        G -- Yes --> H[Promote to Prod]
        G -- No --> I[Fix & Redeploy]
    end

    subgraph PROD ["Production Environment"]
        J[Agent Engine<br/>Prod Project] --> K[VPC-SC Perimeter]
        K --> L[Cloud Logging /<br/>Cloud Monitoring]
        K --> M[CMEK Encryption]
        J --> N[Session Service]
        J --> O[Memory Bank]
    end

    DEV -->|"Deploy via<br/>Vertex AI SDK"| STAGING
    STAGING -->|"Promote<br/>after eval"| PROD

    style DEV fill:#e8f5e9,stroke:#388e3c
    style STAGING fill:#fff3e0,stroke:#f57c00
    style PROD fill:#e3f2fd,stroke:#1565c0
```

### Stage-by-Stage Breakdown

**1. Local Development**

- Use `InMemoryRunner` (from `google.adk.runners`) for fast iteration.
- Mock external services with the helpers in `utils/fsi_data.py`.
- Run unit tests via `pytest`; no GCP credentials required for mock paths.

**2. Staging**

- Deploy to a dedicated *staging* GCP project using `agent_engines.create()`.
- Run the evaluation suite (`02_monitoring_eval.py`) against the live endpoint.
- Validate that financial calculations, compliance language, and tool calls
  match expected outputs.

**3. Production**

- Promote the same agent artifact to the *production* GCP project.
- Enable VPC Service Controls, CMEK, and audit logging (see Security section).
- Route traffic through Cloud Load Balancing if you expose a public API.

---

## Agent Engine Core Services

### Sessions

The Sessions service maintains per-user conversation history so the agent can
recall what was said earlier in a multi-turn interaction.

```
session = remote_agent.create_session(user_id="client-7742")
# ... multiple stream_query calls share the same session ...
```

In FSI this is critical: a wealth advisor agent must remember that the client
mentioned a risk-averse preference three turns ago.

### Memory Bank

Memory Bank stores facts that persist **across** sessions.  Example: a client's
investment policy statement, KYC status, or preferred communication language.

### Code Execution

Agent Engine can run Python code in a secure sandbox.  Financial agents use
this to perform portfolio calculations, run Monte Carlo simulations, or
generate charts -- all without you standing up a separate compute service.

---

## Monitoring, Logging, and Observability

Production agents **must** be observable.  Agent Engine integrates with the
standard Google Cloud operations suite:

| Signal | Tool | FSI Use Case |
|---|---|---|
| **Structured Logs** | Cloud Logging | Audit trail of every agent interaction |
| **Metrics** | Cloud Monitoring | Latency p50/p95, error rate, token usage |
| **Traces** | Cloud Trace | End-to-end latency breakdown per tool call |
| **Alerts** | Cloud Alerting | Page on-call when error rate > 1 % |

### Key Metrics to Track

- **Response latency** -- Financial advisors expect sub-3-second answers.
- **Tool call success rate** -- A failing market-data tool degrades the whole
  agent experience.
- **Token consumption** -- Directly impacts cost; budget alerts are essential.
- **Session length** -- Unusually long sessions may indicate the agent is stuck
  in a loop.

---

## Security Considerations for FSI

Financial services workloads require defense-in-depth.  The table below maps
common FSI security requirements to GCP controls.

| Requirement | GCP Control | Notes |
|---|---|---|
| **Network isolation** | VPC Service Controls (VPC-SC) | Create a perimeter around the Vertex AI project to prevent data exfiltration. |
| **Encryption at rest** | Customer-Managed Encryption Keys (CMEK) | Use Cloud KMS keys you control for all agent artifacts and session data. |
| **Audit logging** | Cloud Audit Logs (Data Access logs) | Enable DATA_READ and DATA_WRITE logs on the Vertex AI API. |
| **Access control** | IAM + Workload Identity | Grant least-privilege roles; never use owner/editor for service accounts. |
| **Data residency** | Regional endpoints | Deploy Agent Engine in a region that satisfies your data-residency obligations (e.g., `us-central1`). |
| **Secret management** | Secret Manager | Store API keys and credentials in Secret Manager, not environment variables. |
| **Model governance** | Vertex AI Model Registry | Version-control every model and agent deployment; maintain an approval workflow. |

### VPC Service Controls Example

```
# gcloud CLI -- create a VPC-SC perimeter (run once by a platform admin)
gcloud access-context-manager perimeters create fsi-agent-perimeter \
    --title="FSI Agent Perimeter" \
    --resources=projects/123456789 \
    --restricted-services=aiplatform.googleapis.com \
    --policy=POLICY_ID
```

---

## Cost Optimization Tips

Running LLM-based agents at scale can be expensive.  Here are practical levers:

1. **Choose the right model tier.**  Use `gemini-2.5-flash` for most agent
   interactions and reserve `gemini-2.5-pro` for complex reasoning tasks.
   Flash is significantly cheaper per token.

2. **Cache tool results.**  Market data that refreshes every 15 minutes does
   not need a fresh API call for every user question.  Implement a TTL cache
   in your tool functions.

3. **Limit context window.**  Prune old conversation turns from the session
   when they are no longer relevant.  Fewer input tokens = lower cost.

4. **Set token budgets.**  Use `max_output_tokens` and monitor consumption
   with Cloud Monitoring alerts tied to billing budgets.

5. **Use batch mode for evaluations.**  When running your eval suite, use
   Vertex AI batch prediction to process test cases at a lower per-token
   price.

6. **Right-size concurrency.**  Agent Engine auto-scales, but you can set
   `min_replica_count` and `max_replica_count` to avoid over-provisioning
   during off-peak hours (e.g., nights and weekends for a US-focused
   advisory service).

7. **Monitor and alert.**  Set up billing alerts at 50 %, 80 %, and 100 % of
   your monthly budget.  Review the Cloud Billing dashboard weekly.

---

## Module Files

| File | Description |
|---|---|
| [`01_agent_engine_deploy.py`](01_agent_engine_deploy.py) | End-to-end example: build an FSI advisory agent, deploy it to Agent Engine, query it, and update it. |
| [`02_monitoring_eval.py`](02_monitoring_eval.py) | Monitoring setup, evaluation framework, and FSI-specific test cases for production agents. |

---

## Prerequisites

```bash
# Install dependencies (from the repo root)
pip install -r requirements.txt

# Authenticate with GCP
gcloud auth application-default login

# Set your project
export GOOGLE_CLOUD_PROJECT="your-project-id"
```

You also need the following APIs enabled on your GCP project:

- Vertex AI API (`aiplatform.googleapis.com`)
- Cloud Logging API (`logging.googleapis.com`)
- Cloud Monitoring API (`monitoring.googleapis.com`)
- Secret Manager API (optional, for production secrets)

---

## Further Reading

- [Vertex AI Agent Engine documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/overview)
- [ADK (Agent Development Kit) documentation](https://google.github.io/adk-docs/)
- [VPC Service Controls overview](https://cloud.google.com/vpc-service-controls/docs/overview)
- [CMEK for Vertex AI](https://cloud.google.com/vertex-ai/docs/general/cmek)
- [Cloud Monitoring alerting policies](https://cloud.google.com/monitoring/alerts)
