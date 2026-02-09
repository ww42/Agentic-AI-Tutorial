"""
Module 5 - Part 1: Financial Document Indexing Pipeline
=======================================================

This script demonstrates how to build a RAG (Retrieval-Augmented Generation)
indexing pipeline for financial documents using:

    - Gemini text-embedding-004 via the google-genai SDK (Vertex AI)
    - ChromaDB as a local vector store

The pipeline follows these steps:
    1. Define sample financial documents (inline text strings)
    2. Chunk documents using a section-aware strategy
    3. Generate embeddings with Vertex AI (text-embedding-004)
    4. Store embeddings + metadata in ChromaDB
    5. Run sample similarity-search queries

Usage:
    export GOOGLE_CLOUD_PROJECT="your-project-id"
    python 01_document_indexing.py
"""

from __future__ import annotations

import os
import textwrap
from typing import Any

import chromadb
from google import genai
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# ---------------------------------------------------------------------------
# 1. SAMPLE FINANCIAL DOCUMENTS
# ---------------------------------------------------------------------------
# In a real system these would be parsed from PDFs (10-K, prospectus, etc.).
# Here we define them inline so the tutorial is self-contained.

FINANCIAL_DOCUMENTS: list[dict[str, Any]] = [
    {
        "doc_id": "ACME-10K-2025",
        "title": "Acme Corp 2025 Annual Report (10-K)",
        "doc_type": "10-K Filing",
        "filing_date": "2025-03-15",
        "sections": [
            {
                "section_name": "Risk Factors",
                "text": textwrap.dedent("""\
                    Risk Factor 1 -- Market Volatility: The company's investment
                    portfolio is subject to market risk arising from changes in
                    interest rates, equity prices, and foreign exchange rates.
                    A sustained downturn in global equity markets could reduce
                    the fair value of our available-for-sale securities by 15-20%
                    and materially impact reported earnings. We utilize
                    Value-at-Risk (VaR) models with a 99% confidence interval
                    to monitor daily trading exposures, which averaged $42 million
                    during fiscal year 2025.

                    Risk Factor 2 -- Regulatory and Compliance Risk: We operate
                    in a highly regulated environment subject to oversight by
                    the SEC, OCC, Federal Reserve, and state banking authorities.
                    Changes in capital requirements under Basel III endgame rules
                    could require us to hold an additional $1.2 billion in
                    Common Equity Tier 1 (CET1) capital. Non-compliance with
                    the Bank Secrecy Act or anti-money-laundering regulations
                    could result in significant fines and reputational damage.

                    Risk Factor 3 -- Credit Risk: Our commercial loan portfolio
                    totaling $28.5 billion is concentrated in commercial real
                    estate (34%), middle-market lending (28%), and consumer
                    credit (22%). A deterioration in commercial real estate
                    valuations, particularly in the office sector, could lead
                    to increased provisions for credit losses. Our allowance
                    for credit losses stands at $890 million, representing
                    3.12% of total loans.
                """),
            },
            {
                "section_name": "Management Discussion and Analysis",
                "text": textwrap.dedent("""\
                    Revenue for fiscal year 2025 totaled $18.7 billion,
                    representing a 12% increase over the prior year driven by
                    strong growth in net interest income and advisory fees.
                    Net interest income grew 18% to $11.2 billion as the
                    rising rate environment expanded our net interest margin
                    to 3.45%, up 52 basis points year-over-year.

                    Non-interest income contributed $7.5 billion, with wealth
                    management fees up 9% and investment banking revenues
                    recovering 22% from the cyclical trough in 2024. Trading
                    revenues of $2.1 billion reflected solid client activity
                    across fixed income and equities.

                    Operating expenses were $12.4 billion, yielding an
                    efficiency ratio of 66.3%. We continue to invest in
                    technology modernization, allocating $1.8 billion to
                    digital transformation initiatives including AI-powered
                    fraud detection and automated credit underwriting.

                    For fiscal year 2026, management expects revenue in the
                    range of $19.5 to $20.5 billion, assuming a stable rate
                    environment and continued strength in advisory activity.
                    We project the efficiency ratio to improve to 64-65% as
                    technology investments yield operational savings.
                """),
            },
        ],
    },
    {
        "doc_id": "ACME-EARNINGS-Q4-2025",
        "title": "Acme Corp Q4 2025 Earnings Summary",
        "doc_type": "Earnings Report",
        "filing_date": "2026-01-28",
        "sections": [
            {
                "section_name": "Quarterly Highlights",
                "text": textwrap.dedent("""\
                    Acme Corp reported fourth-quarter 2025 net income of
                    $1.65 billion, or $4.12 per diluted share, exceeding
                    analyst consensus of $3.89. Return on equity was 14.2%
                    for the quarter and 13.8% for the full year.

                    Quarterly revenue of $4.95 billion was driven by record
                    net interest income of $3.02 billion and robust capital
                    markets activity. The provision for credit losses was
                    $285 million, up from $210 million in Q3, reflecting
                    a cautious outlook on commercial real estate exposures.

                    The Board of Directors declared a quarterly dividend of
                    $1.25 per share and authorized an additional $3 billion
                    share repurchase program. The CET1 capital ratio stood
                    at 12.8%, well above the regulatory minimum of 10.5%.
                """),
            },
        ],
    },
    {
        "doc_id": "GLOBALFUND-PROSPECTUS-2025",
        "title": "Global Growth Equity Fund -- Prospectus",
        "doc_type": "Fund Prospectus",
        "filing_date": "2025-06-01",
        "sections": [
            {
                "section_name": "Investment Objective and Strategy",
                "text": textwrap.dedent("""\
                    The Global Growth Equity Fund seeks long-term capital
                    appreciation by investing primarily in equity securities
                    of companies with above-average earnings growth potential
                    across developed and emerging markets.

                    The fund typically maintains 60-80 holdings with a bias
                    toward large-cap and mid-cap companies. Sector allocation
                    is benchmark-aware but may deviate by up to +/-10% from
                    the MSCI ACWI index weights. The portfolio managers
                    employ a bottom-up fundamental research process focusing
                    on sustainable competitive advantages, high returns on
                    invested capital, and strong free cash flow generation.

                    The fund's expense ratio is 0.72% for institutional shares
                    and 1.15% for retail shares. Minimum initial investment
                    is $1,000,000 for institutional and $5,000 for retail.
                """),
            },
            {
                "section_name": "Principal Risks",
                "text": textwrap.dedent("""\
                    Equity Market Risk: The fund's net asset value will
                    fluctuate based on changes in the value of its portfolio
                    securities. Equity markets can be volatile and may decline
                    significantly in response to adverse economic, political,
                    or regulatory developments.

                    Foreign Investment Risk: Investments in non-U.S. securities
                    involve risks not typically associated with domestic
                    investments, including currency fluctuation, political
                    instability, and differing accounting standards.

                    Concentration Risk: Although the fund is diversified,
                    significant exposure to the technology sector (currently
                    32% of assets) means that adverse developments in that
                    sector could disproportionately impact the fund.

                    Liquidity Risk: Certain emerging-market and small-cap
                    positions may be less liquid than large-cap domestic
                    equities, potentially making it difficult to sell at
                    favorable prices during market stress.
                """),
            },
        ],
    },
    {
        "doc_id": "OCC-BULLETIN-2025-15",
        "title": "OCC Bulletin 2025-15: Model Risk Management for AI Systems",
        "doc_type": "Regulatory Guidance",
        "filing_date": "2025-09-10",
        "sections": [
            {
                "section_name": "Supervisory Expectations",
                "text": textwrap.dedent("""\
                    The Office of the Comptroller of the Currency (OCC) expects
                    national banks and federal savings associations to maintain
                    robust model risk management frameworks for artificial
                    intelligence and machine learning systems used in credit
                    decisioning, fraud detection, and customer interaction.

                    Key expectations include: (1) comprehensive model inventory
                    that includes all AI/ML models in production, (2) independent
                    model validation with documented challenger models,
                    (3) ongoing monitoring of model performance with predefined
                    thresholds for accuracy, fairness, and stability,
                    (4) clear escalation procedures when models exceed risk
                    tolerance limits, and (5) board-level reporting on aggregate
                    AI model risk exposure.

                    Institutions deploying large language models (LLMs) for
                    customer-facing applications must implement additional
                    safeguards including output monitoring, hallucination
                    detection, and human-in-the-loop review for high-stakes
                    decisions such as credit approvals or account closures.
                """),
            },
        ],
    },
]

# ---------------------------------------------------------------------------
# 2. CHUNKING STRATEGY
# ---------------------------------------------------------------------------
# For financial documents we use *section-aware chunking*: each section of a
# document becomes one chunk.  This preserves the semantic boundary that the
# document author intended (e.g., each risk factor stays in its own chunk).
#
# For very long sections we would further split by paragraph with overlap,
# but our sample documents are short enough that section-level is sufficient.


def chunk_documents(
    documents: list[dict[str, Any]],
    max_chunk_chars: int = 2000,
    overlap_chars: int = 200,
) -> list[dict[str, Any]]:
    """
    Split documents into chunks suitable for embedding.

    Strategy:
        - Each section becomes at least one chunk.
        - If a section exceeds *max_chunk_chars*, it is split into overlapping
          sub-chunks so that no chunk is too large for the embedding model.
        - Metadata (doc_id, section_name, filing_date, etc.) is attached to
          every chunk for downstream citation.

    Args:
        documents: List of document dicts (see FINANCIAL_DOCUMENTS above).
        max_chunk_chars: Maximum characters per chunk.
        overlap_chars: Overlap between consecutive sub-chunks.

    Returns:
        List of chunk dicts with keys: chunk_id, text, and metadata fields.
    """
    chunks: list[dict[str, Any]] = []
    chunk_counter = 0

    for doc in documents:
        doc_id = doc["doc_id"]
        title = doc["title"]
        doc_type = doc["doc_type"]
        filing_date = doc["filing_date"]

        for section in doc["sections"]:
            section_name = section["section_name"]
            full_text = section["text"].strip()

            # If the section fits in one chunk, keep it whole
            if len(full_text) <= max_chunk_chars:
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}::chunk-{chunk_counter:04d}",
                        "text": full_text,
                        "doc_id": doc_id,
                        "title": title,
                        "doc_type": doc_type,
                        "section_name": section_name,
                        "filing_date": filing_date,
                    }
                )
                chunk_counter += 1
            else:
                # Split into overlapping sub-chunks
                start = 0
                while start < len(full_text):
                    end = start + max_chunk_chars
                    chunk_text = full_text[start:end]
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}::chunk-{chunk_counter:04d}",
                            "text": chunk_text,
                            "doc_id": doc_id,
                            "title": title,
                            "doc_type": doc_type,
                            "section_name": section_name,
                            "filing_date": filing_date,
                        }
                    )
                    chunk_counter += 1
                    start = end - overlap_chars  # overlap for context continuity

    return chunks


# ---------------------------------------------------------------------------
# 3. EMBEDDING WITH VERTEX AI
# ---------------------------------------------------------------------------


def create_genai_client() -> genai.Client:
    """
    Create a google-genai Client configured for Vertex AI.

    Requires GOOGLE_CLOUD_PROJECT (and optionally GOOGLE_CLOUD_LOCATION)
    environment variables.
    """
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")

    console.print(f"[dim]Connecting to Vertex AI  project={project}  location={location}[/dim]")

    client = genai.Client(
        vertexai=True,
        project=project,
        location=location,
    )
    return client


def embed_chunks(
    client: genai.Client,
    chunks: list[dict[str, Any]],
    model: str = "text-embedding-004",
    batch_size: int = 5,
) -> list[list[float]]:
    """
    Generate embeddings for a list of text chunks using Vertex AI.

    The text-embedding-004 model produces 768-dimensional vectors and accepts
    up to 2,048 tokens per input.  We batch requests to stay within API limits.

    Args:
        client: An authenticated google-genai Client.
        chunks: List of chunk dicts (must have a "text" key).
        model: Embedding model name on Vertex AI.
        batch_size: Number of texts to embed per API call.

    Returns:
        List of embedding vectors (each a list of floats), one per chunk.
    """
    all_embeddings: list[list[float]] = []
    texts = [c["text"] for c in chunks]

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        console.print(
            f"  Embedding batch {i // batch_size + 1}"
            f" ({len(batch)} chunks) ..."
        )

        # ----- Core Vertex AI embedding call -----
        result = client.models.embed_content(
            model=model,
            contents=batch,
        )
        # result.embeddings is a list of EmbeddingObject; each has .values
        for emb in result.embeddings:
            all_embeddings.append(emb.values)

    console.print(f"[green]Generated {len(all_embeddings)} embeddings "
                  f"(dim={len(all_embeddings[0])})[/green]")
    return all_embeddings


# ---------------------------------------------------------------------------
# 4. STORING IN CHROMADB
# ---------------------------------------------------------------------------


def build_vector_store(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    collection_name: str = "fsi_documents",
    persist_directory: str = "./chroma_fsi_db",
) -> chromadb.Collection:
    """
    Store document chunks and their embeddings in a ChromaDB collection.

    ChromaDB is used here as a lightweight, local vector store.  In production
    you would replace this with Vertex AI Search, AlloyDB with pgvector, or
    another managed solution.

    Args:
        chunks: List of chunk dicts with text and metadata.
        embeddings: Corresponding embedding vectors.
        collection_name: Name of the ChromaDB collection.
        persist_directory: Local directory for ChromaDB persistence.

    Returns:
        The ChromaDB Collection object.
    """
    # Create (or open) a persistent ChromaDB client
    chroma_client = chromadb.PersistentClient(path=persist_directory)

    # Delete collection if it already exists (for idempotent re-runs)
    try:
        chroma_client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # cosine similarity
    )

    # Prepare data for ChromaDB upsert
    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "doc_id": c["doc_id"],
            "title": c["title"],
            "doc_type": c["doc_type"],
            "section_name": c["section_name"],
            "filing_date": c["filing_date"],
        }
        for c in chunks
    ]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    console.print(
        f"[green]Stored {collection.count()} chunks in ChromaDB "
        f"collection '{collection_name}'[/green]"
    )
    return collection


# ---------------------------------------------------------------------------
# 5. QUERYING THE INDEX
# ---------------------------------------------------------------------------


def query_index(
    client: genai.Client,
    collection: chromadb.Collection,
    query: str,
    n_results: int = 3,
    model: str = "text-embedding-004",
) -> list[dict[str, Any]]:
    """
    Embed a query and retrieve the top-k most similar document chunks.

    This is the "retrieval" step of RAG.  The returned chunks will be
    passed as context to the LLM in the generation step.

    Args:
        client: Authenticated google-genai Client.
        collection: ChromaDB collection to search.
        query: Natural-language question.
        n_results: Number of results to return.
        model: Embedding model (must match indexing model).

    Returns:
        List of result dicts with keys: chunk_id, text, metadata, distance.
    """
    # Embed the query using the same model used for indexing
    query_result = client.models.embed_content(
        model=model,
        contents=[query],
    )
    query_embedding = query_result.embeddings[0].values

    # Retrieve top-k from ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    # Flatten the nested lists returned by ChromaDB
    retrieved: list[dict[str, Any]] = []
    for i in range(len(results["ids"][0])):
        retrieved.append(
            {
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )
    return retrieved


def display_results(query: str, results: list[dict[str, Any]]) -> None:
    """Pretty-print retrieval results using Rich."""
    console.print(Panel(f"[bold]{query}[/bold]", title="Query", border_style="blue"))

    table = Table(title="Retrieved Passages", show_lines=True)
    table.add_column("Rank", style="bold", width=5)
    table.add_column("Source", style="cyan", width=30)
    table.add_column("Section", style="green", width=25)
    table.add_column("Distance", style="yellow", width=10)
    table.add_column("Text (preview)", width=60)

    for rank, r in enumerate(results, 1):
        preview = r["text"][:200].replace("\n", " ") + "..."
        table.add_row(
            str(rank),
            r["metadata"]["doc_id"],
            r["metadata"]["section_name"],
            f"{r['distance']:.4f}",
            preview,
        )

    console.print(table)
    console.print()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the full indexing and retrieval pipeline."""

    console.print(Panel(
        "[bold]Module 5 -- Financial Document Indexing Pipeline[/bold]\n"
        "Embed financial documents with Vertex AI, store in ChromaDB, "
        "and run similarity-search queries.",
        border_style="bright_blue",
    ))

    # -- Step 1: Chunk the documents ------------------------------------------
    console.print("\n[bold cyan]Step 1:[/bold cyan] Chunking financial documents ...\n")
    chunks = chunk_documents(FINANCIAL_DOCUMENTS)
    for c in chunks:
        console.print(f"  {c['chunk_id']:40s}  ({len(c['text']):>5,} chars)  "
                      f"[dim]{c['section_name']}[/dim]")
    console.print(f"\n  Total chunks: {len(chunks)}\n")

    # -- Step 2: Generate embeddings ------------------------------------------
    console.print("[bold cyan]Step 2:[/bold cyan] Generating embeddings with text-embedding-004 ...\n")
    genai_client = create_genai_client()
    embeddings = embed_chunks(genai_client, chunks)

    # -- Step 3: Store in ChromaDB --------------------------------------------
    console.print("\n[bold cyan]Step 3:[/bold cyan] Storing in ChromaDB ...\n")
    collection = build_vector_store(chunks, embeddings)

    # -- Step 4: Run sample queries -------------------------------------------
    console.print("\n[bold cyan]Step 4:[/bold cyan] Running sample retrieval queries ...\n")

    sample_queries = [
        "What are the key risk factors mentioned in the annual report?",
        "What is Acme Corp's revenue guidance for next year?",
        "What does the OCC expect for AI model risk management?",
        "What is the fund's expense ratio and minimum investment?",
        "How much did the company earn per share in Q4 2025?",
    ]

    for query in sample_queries:
        results = query_index(genai_client, collection, query, n_results=3)
        display_results(query, results)

    console.print("[bold green]Indexing pipeline complete.[/bold green] "
                  "The ChromaDB collection is persisted at ./chroma_fsi_db "
                  "and ready for the Q&A agent in 02_financial_qa_agent.py.\n")


if __name__ == "__main__":
    main()
