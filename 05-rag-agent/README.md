# Module 5: RAG Agent for Financial Document Q&A

## Overview

This module builds a **Retrieval-Augmented Generation (RAG)** agent purpose-built
for Financial Services Industry (FSI) document analysis. RAG combines the
strengths of information retrieval with large language model generation so that
answers are always **grounded in actual source documents** rather than relying
solely on the model's parametric knowledge.

In regulated industries such as banking, insurance, and capital markets, every
claim an AI system makes must be traceable to an authoritative source. RAG is
the architecture that makes that possible.

---

## Why RAG Matters in Financial Services

| Challenge | How RAG Helps |
|---|---|
| **Regulatory accuracy** | Answers are grounded in the actual text of SEC filings, Basel III guidelines, or internal policy docs -- not model memorization. |
| **Hallucination prevention** | The model is instructed to answer *only* from retrieved passages. If no passage is relevant, it says "I don't know." |
| **Auditability & citations** | Every answer includes the source document ID and passage, creating an auditable trail for compliance teams. |
| **Living document sets** | When a new 10-K or risk disclosure is filed, you re-index it. The agent immediately has access -- no fine-tuning required. |
| **Confidentiality** | Documents stay in *your* vector store (Vertex AI Search, ChromaDB, AlloyDB, etc.). They are never sent to a public index. |

### Typical FSI document types handled by a RAG agent

- Annual reports and 10-K / 10-Q filings
- Earnings call transcripts and summaries
- Risk disclosure statements
- Regulatory guidance (OCC bulletins, Fed SR letters, Basel frameworks)
- Fund prospectuses and offering memoranda
- Internal credit policy and procedure manuals
- Anti-money-laundering (AML) compliance documentation

---

## RAG Architecture: Embed, Index, Retrieve, Generate

The RAG pipeline has four core stages:

```
 Documents           Embeddings            Vector Store          LLM + Context
 ─────────  ──────>  ──────────  ──────>  ────────────  ──────>  ─────────────
  Chunk &             Vertex AI            ChromaDB /             Gemini generates
  preprocess          text-embedding-004   Vertex AI Search       answer with citations
```

### Detailed flow

```mermaid
flowchart LR
    subgraph Indexing Pipeline
        A[Financial Documents<br/>10-K, Prospectus, Risk Disclosures] --> B[Chunking<br/>Split by section / paragraphs]
        B --> C[Embedding<br/>text-embedding-004 via Vertex AI]
        C --> D[(Vector Store<br/>ChromaDB / Vertex AI Search)]
    end

    subgraph Query Pipeline
        E[User Question] --> F[Embed Query<br/>text-embedding-004]
        F --> G[Similarity Search<br/>Top-k retrieval]
        G --> H[Retrieved Passages<br/>with metadata]
        H --> I[Gemini LLM<br/>Generate grounded answer]
        I --> J[Answer with Citations]
    end

    D --- G
```

### Stage-by-stage explanation

1. **Chunking** -- Financial documents are split into semantically meaningful
   chunks. For structured documents (10-K filings, for example) we chunk by
   *section headings* (Risk Factors, MD&A, Financial Statements). For
   unstructured text we use overlapping fixed-size windows (e.g., 512 tokens
   with 64-token overlap).

2. **Embedding** -- Each chunk is converted to a dense vector using
   `text-embedding-004` on Vertex AI. This model produces 768-dimensional
   embeddings optimized for retrieval tasks.

3. **Indexing** -- Embeddings are stored in a vector database alongside their
   original text and metadata (document ID, section name, filing date, etc.).

4. **Retrieval** -- At query time the user's question is embedded with the same
   model and a similarity search (cosine or dot-product) returns the top-k
   most relevant chunks.

5. **Generation** -- The retrieved passages are injected into the LLM prompt as
   context. The model synthesizes a natural-language answer and is instructed
   to cite specific passages.

---

## Vertex AI Options for RAG

| Approach | When to Use | Pros | Cons |
|---|---|---|---|
| **Vertex AI Search** (managed) | Production workloads, large doc collections | Fully managed, handles chunking & indexing, supports ACLs | Less customization, tied to GCP |
| **Custom RAG with Embeddings + ChromaDB** | Prototyping, tutorials, full control | Complete flexibility, runs locally, easy to debug | You manage the infra |
| **Custom RAG with AlloyDB / pgvector** | Production with existing PostgreSQL | Familiar SQL interface, ACID transactions | Requires AlloyDB instance |
| **Vertex AI RAG Engine** | Managed RAG with Gemini integration | Native ADK support, grounding built in | Newer service, evolving API |

This module uses **Custom RAG with ChromaDB** so everything runs locally and
you can inspect every step. The patterns transfer directly to Vertex AI Search
or AlloyDB for production deployments.

---

## Module Files

| File | Description |
|---|---|
| `01_document_indexing.py` | Builds the indexing pipeline: chunk financial documents, generate embeddings with `text-embedding-004`, store in ChromaDB, and run sample queries. |
| `02_financial_qa_agent.py` | A complete RAG-powered Q&A agent built with Google ADK. Uses tools to search the vector store, retrieve metadata, and summarize sections -- all with citation support. |

---

## FSI Design Considerations

### Accuracy and Grounding

- **Instruction tuning**: The agent system prompt explicitly tells the model to
  answer *only* from retrieved context and to say "I don't have enough
  information" when passages are insufficient.
- **Chunk attribution**: Every retrieved chunk carries a document ID and section
  label so the agent can produce citations like
  *"(Source: ACME 2025 10-K, Risk Factors, p. 23)"*.

### Hallucination Prevention

- **Temperature = 0**: For factual financial Q&A, we use low or zero temperature
  to minimize creative generation.
- **Retrieval threshold**: Chunks below a similarity score threshold are
  discarded before they reach the LLM.
- **Grounding check**: In production, Vertex AI Grounding can automatically
  verify that the generated answer is supported by the provided context.

### Regulatory Compliance

- **Data residency**: Vector stores can be deployed in specific GCP regions to
  satisfy data-sovereignty requirements.
- **Access control**: Vertex AI Search supports document-level ACLs so that
  only authorized users can retrieve certain filings.
- **Audit logging**: All queries and retrieved documents should be logged for
  regulatory examination readiness.

### Chunking Strategy for Financial Documents

Financial documents have a natural hierarchical structure that we exploit:

```
10-K Filing
  Part I
    Item 1  -- Business Description
    Item 1A -- Risk Factors          <-- chunk per risk factor paragraph
    Item 1B -- Unresolved Staff Comments
  Part II
    Item 7  -- MD&A                  <-- chunk per subsection
    Item 8  -- Financial Statements  <-- chunk per note
```

Using section-aware chunking preserves context boundaries and prevents a single
chunk from spanning unrelated topics (e.g., mixing a risk factor with an
accounting footnote).

---

## Prerequisites

```bash
pip install google-genai google-adk chromadb rich
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
```

---

## Quick Start

```bash
# Step 1 -- Index sample financial documents into ChromaDB
python 01_document_indexing.py

# Step 2 -- Run the RAG-powered financial Q&A agent
python 02_financial_qa_agent.py
```

---

## Next Steps

- Swap ChromaDB for **Vertex AI Search** to handle millions of documents.
- Add **PDF parsing** with `PyMuPDF` or `Unstructured` to ingest real 10-K
  filings.
- Integrate **Vertex AI Grounding** for automated hallucination detection.
- Combine with the Multi-Agent system in Module 4 to build a team of
  specialist agents (one for earnings, one for risk, one for compliance).
