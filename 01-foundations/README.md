# Module 1 -- Foundations: Gemini Models on Google Cloud

## Overview

This module introduces the **Gemini** family of large language models (LLMs)
running on **Google Cloud Platform (GCP)** via **Vertex AI**.  Every example
in this tutorial targets the **Financial Services Industry (FSI)** -- you will
summarize earnings reports, extract structured financial data, score loan
applications, and more.

By the end of this module you will be able to:

1. Authenticate to GCP and call Gemini from Python.
2. Control generation behaviour with temperature, top-p, and token limits.
3. Use system instructions to shape the model persona (e.g. "Financial Analyst").
4. Return structured JSON output validated by Pydantic models.
5. Understand how these primitives compose into the agentic patterns explored
   in later modules.

---

## 1. What Are Gemini Models?

**Gemini** is Google's family of multimodal foundation models.  The variants
most relevant to this tutorial are:

| Model               | Best For                                           |
|----------------------|----------------------------------------------------|
| `gemini-2.5-flash`   | Fast, cost-effective tasks -- summarisation, extraction, classification |
| `gemini-2.5-pro`     | Complex reasoning, multi-step analysis, long-context tasks |

### Where Gemini Fits in the GCP AI Stack

```
 ┌──────────────────────────────────────────────────────────────┐
 │                      Your Application                       │
 ├──────────────────────────────────────────────────────────────┤
 │           Google Agent Development Kit  (ADK)               │
 │       Orchestrates agents, tools, sessions, memory          │
 ├──────────────────────────────────────────────────────────────┤
 │              google-genai  Python SDK                       │
 │    client.models.generate_content(...)                      │
 ├──────────────────────────────────────────────────────────────┤
 │              Vertex AI  (GCP Managed Service)               │
 │    Model hosting, fine-tuning, evaluation, monitoring       │
 ├──────────────────────────────────────────────────────────────┤
 │              Gemini Foundation Models                       │
 │    gemini-2.5-flash  |  gemini-2.5-pro  |  ...             │
 └──────────────────────────────────────────────────────────────┘
```

* **Vertex AI** is the GCP managed-ML platform that hosts Gemini endpoints,
  handles autoscaling, provides model evaluation tools, and integrates with IAM
  for access control.
* **google-genai** is the modern Python SDK that provides a unified
  `genai.Client` for calling Gemini on Vertex AI (or the Generative AI
  Developer API).
* **Google ADK** (Agent Development Kit) builds on top of `google-genai` to add
  agent orchestration, tool use, memory, and multi-agent patterns.  We will
  start using ADK in Module 2.

---

## 2. Setting Up Authentication

Before running any script you need valid GCP credentials.  There are three
common approaches -- pick the one that fits your environment.

### Option A -- gcloud CLI (Recommended for Local Development)

```bash
# 1. Install the gcloud CLI (https://cloud.google.com/sdk/docs/install)
# 2. Login and set your project:
gcloud auth login
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID

# 3. Enable the Vertex AI API:
gcloud services enable aiplatform.googleapis.com
```

When you run `gcloud auth application-default login`, the SDK writes a
credential file that client libraries discover automatically via
**Application Default Credentials (ADC)**.

### Option B -- Service Account Key

For production workloads or CI/CD, create a service account with the
`Vertex AI User` role and download a JSON key:

```bash
gcloud iam service-accounts create gemini-tutorial \
    --display-name="Gemini Tutorial SA"

gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
    --member="serviceAccount:gemini-tutorial@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/aiplatform.user"

gcloud iam service-accounts keys create sa-key.json \
    --iam-account=gemini-tutorial@YOUR_PROJECT_ID.iam.gserviceaccount.com

export GOOGLE_APPLICATION_CREDENTIALS=sa-key.json
```

> **Security note:** Never commit service-account keys to version control.
> The `.gitignore` in this repository already excludes common key file
> patterns.

### Option C -- Environment Variables (`.env` File)

This tutorial uses `python-dotenv` to load configuration.  Copy the
example file and fill in your values:

```bash
cp .env.example .env
```

Required variables:

| Variable                 | Description                              | Example               |
|--------------------------|------------------------------------------|-----------------------|
| `GOOGLE_CLOUD_PROJECT`   | Your GCP project ID                      | `my-fsi-project-123`  |
| `GOOGLE_CLOUD_LOCATION`  | Vertex AI region                         | `us-central1`         |
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to SA key (if using Option B) | `./sa-key.json`      |

All scripts in this tutorial fall back to sensible defaults so you can start
experimenting quickly.

---

## 3. Scripts in This Module

| # | File                        | What It Covers                                                                |
|---|-----------------------------|-------------------------------------------------------------------------------|
| 1 | `01_gemini_basics.py`       | Client setup, text generation, system instructions, structured output, temperature control |
Run the script from the repository root:

```bash
python 01-foundations/01_gemini_basics.py
```

---

## 4. Key Concepts

### 4.1 Models

A **model** is the Gemini variant you want to call.  You select it by passing
a model ID string such as `"gemini-2.5-flash"` or `"gemini-2.5-pro"`.

```python
from google import genai

client = genai.Client(
    vertexai=True,
    project="my-project",
    location="us-central1",
)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Summarize the key risks in this 10-K filing.",
)
```

The `genai.Client` handles authentication, retries, and streaming
transparently.

### 4.2 Tokens

LLMs process text as **tokens** -- sub-word units typically 3-4 characters
long.  Token counts matter for two reasons:

1. **Cost** -- you are billed per input + output token.
2. **Context window** -- each model has a maximum number of tokens it can
   consider at once (Gemini 2.5 Flash supports up to 1 million input tokens).

FSI implication: a full 10-K filing is roughly 80,000-120,000 tokens.  Gemini's
large context window means you can often pass the entire document in a single
call instead of chunking.

### 4.3 Temperature

**Temperature** (0.0 - 2.0) controls the randomness of the output:

| Temperature | Behaviour                          | FSI Use Case                                      |
|-------------|------------------------------------|----------------------------------------------------|
| 0.0         | Deterministic, most-likely tokens  | Regulatory data extraction, compliance checks       |
| 0.3 - 0.5   | Balanced                           | Earnings-call summarisation, risk analysis          |
| 0.8 - 1.0   | Creative, more varied output      | Brainstorming investment theses, marketing copy     |

For financial analysis where accuracy matters, **lower temperatures (0.0-0.3)**
are almost always preferred.

```python
from google.genai import types

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="List the top 3 risks from this earnings call.",
    config=types.GenerateContentConfig(
        temperature=0.1,          # Near-deterministic for financial analysis
        max_output_tokens=1024,
    ),
)
```

### 4.4 Structured Output

For downstream processing, you often need the model to return data in a
predictable schema -- not free-form prose.  Gemini supports
**structured output** via the `response_schema` parameter.

This tutorial uses **Pydantic** models to define the expected shape:

```python
from pydantic import BaseModel, Field

class EarningsHighlight(BaseModel):
    """Structured extraction from an earnings report."""
    company: str = Field(description="Company ticker symbol")
    revenue_millions: float = Field(description="Quarterly revenue in USD millions")
    eps: float = Field(description="Earnings per share")
    guidance: str = Field(description="Forward guidance summary")
    sentiment: str = Field(description="Overall sentiment: bullish / bearish / neutral")

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=earnings_text,
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=EarningsHighlight,
    ),
)
```

The model is constrained to produce valid JSON matching your Pydantic schema.
This is critical in FSI pipelines where extracted data feeds directly into
risk engines, dashboards, or regulatory reports.

---

## 5. How This Connects to Agentic AI

The skills in this module -- calling a model, shaping its persona, controlling
output format -- are the **atoms** from which agents are built.  Starting in
Module 2, you will use the **Google Agent Development Kit (ADK)** to:

* Wrap a Gemini call inside an `Agent` with tools it can invoke autonomously.
* Give agents access to live market data, portfolio databases, and compliance
  rule engines.
* Orchestrate multiple specialist agents (research, risk, compliance) into a
  collaborative workflow.

Everything begins here.  Make sure you can run `01_gemini_basics.py`
successfully before moving on.

---

## Quick Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Set credentials
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"

# Run the first script
python 01-foundations/01_gemini_basics.py
```

---

*Next module: [02-function-calling](../02-function-calling/README.md)*
