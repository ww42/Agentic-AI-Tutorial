"""
Module 5 - Part 2: RAG-Powered Financial Q&A Agent
===================================================

This script builds a complete Retrieval-Augmented Generation (RAG) agent for
answering questions about financial documents.  It uses:

    - Google ADK (Agent Development Kit) for agent orchestration
    - ChromaDB as the vector store (populated by 01_document_indexing.py)
    - Gemini text-embedding-004 for query embedding
    - Gemini 2.0 Flash as the generation model

The agent has three tools:
    1. search_financial_docs  -- semantic search over the vector store
    2. get_document_metadata  -- look up metadata for a specific document
    3. summarize_section      -- retrieve and return a full section of a document

Key FSI design principles demonstrated:
    - Every answer MUST cite its source (document ID + section)
    - The agent refuses to speculate beyond retrieved context
    - Low temperature for factual accuracy
    - Retrieval-score filtering to discard low-relevance passages

Usage:
    # First, run the indexing pipeline to populate ChromaDB:
    python 01_document_indexing.py

    # Then run this agent:
    python 02_financial_qa_agent.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

import chromadb
from google import genai
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_fsi_db")
COLLECTION_NAME = "fsi_documents"
EMBEDDING_MODEL = "text-embedding-004"
GENERATION_MODEL = "gemini-2.0-flash"
TOP_K = 4  # Number of passages to retrieve per search

# ---------------------------------------------------------------------------
# SAMPLE FINANCIAL DOCUMENTS (inline, same as 01_document_indexing.py)
# ---------------------------------------------------------------------------
# These are duplicated here so that the agent can also be run in a standalone
# mode (with a fallback in-memory index) even if 01_document_indexing.py has
# not been executed first.

SAMPLE_DOCUMENTS_METADATA: dict[str, dict[str, str]] = {
    "ACME-10K-2025": {
        "title": "Acme Corp 2025 Annual Report (10-K)",
        "doc_type": "10-K Filing",
        "filing_date": "2025-03-15",
        "sections": "Risk Factors, Management Discussion and Analysis",
        "issuer": "Acme Corporation",
        "cik": "0001234567",
    },
    "ACME-EARNINGS-Q4-2025": {
        "title": "Acme Corp Q4 2025 Earnings Summary",
        "doc_type": "Earnings Report",
        "filing_date": "2026-01-28",
        "sections": "Quarterly Highlights",
        "issuer": "Acme Corporation",
        "cik": "0001234567",
    },
    "GLOBALFUND-PROSPECTUS-2025": {
        "title": "Global Growth Equity Fund -- Prospectus",
        "doc_type": "Fund Prospectus",
        "filing_date": "2025-06-01",
        "sections": "Investment Objective and Strategy, Principal Risks",
        "issuer": "Global Asset Management Inc.",
        "cik": "0009876543",
    },
    "OCC-BULLETIN-2025-15": {
        "title": "OCC Bulletin 2025-15: Model Risk Management for AI Systems",
        "doc_type": "Regulatory Guidance",
        "filing_date": "2025-09-10",
        "sections": "Supervisory Expectations",
        "issuer": "Office of the Comptroller of the Currency",
        "cik": "N/A",
    },
}

# ---------------------------------------------------------------------------
# GENAI CLIENT & CHROMADB SETUP
# ---------------------------------------------------------------------------


def _get_genai_client() -> genai.Client:
    """Create a Vertex AI genai client."""
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    return genai.Client(vertexai=True, project=project, location=location)


def _get_collection() -> chromadb.Collection:
    """
    Open the ChromaDB collection created by 01_document_indexing.py.

    If the collection does not exist, print a helpful error and exit.
    """
    if not os.path.isdir(CHROMA_PERSIST_DIR):
        console.print(
            "[bold red]Error:[/bold red] ChromaDB directory not found at "
            f"'{CHROMA_PERSIST_DIR}'.\n"
            "Please run [bold]python 01_document_indexing.py[/bold] first "
            "to build the vector index."
        )
        sys.exit(1)

    chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        console.print(
            f"[bold red]Error:[/bold red] Collection '{COLLECTION_NAME}' "
            f"not found in ChromaDB. {exc}\n"
            "Please run [bold]python 01_document_indexing.py[/bold] first."
        )
        sys.exit(1)

    console.print(
        f"[dim]Loaded ChromaDB collection '{COLLECTION_NAME}' "
        f"with {collection.count()} chunks[/dim]"
    )
    return collection


# Module-level singletons (initialized lazily)
_genai_client: genai.Client | None = None
_collection: chromadb.Collection | None = None


def _ensure_initialized() -> tuple[genai.Client, chromadb.Collection]:
    """Lazy-initialize the genai client and ChromaDB collection."""
    global _genai_client, _collection
    if _genai_client is None:
        _genai_client = _get_genai_client()
    if _collection is None:
        _collection = _get_collection()
    return _genai_client, _collection


# ---------------------------------------------------------------------------
# TOOL 1: search_financial_docs
# ---------------------------------------------------------------------------


def search_financial_docs(query: str, num_results: int = TOP_K) -> dict[str, Any]:
    """
    Search the financial document vector store for passages relevant to the query.

    This tool embeds the query with text-embedding-004 and performs a cosine
    similarity search over the indexed financial documents (10-K filings,
    earnings reports, prospectuses, regulatory guidance, etc.).

    Use this tool whenever the user asks a question about financial data,
    risk factors, earnings, regulatory requirements, or any topic that
    may be covered in the indexed documents.

    Args:
        query: The natural-language search query (e.g., "What are the key
               risk factors for Acme Corp?").
        num_results: Number of passages to retrieve (default 4).

    Returns:
        A dict containing:
        - "query": The original query string.
        - "num_results": How many results were found.
        - "results": A list of dicts, each with:
            - "rank": Result rank (1-based).
            - "chunk_id": Unique identifier for the chunk.
            - "doc_id": The source document ID.
            - "title": The document title.
            - "section_name": Which section of the document this chunk is from.
            - "filing_date": When the document was filed.
            - "relevance_score": Cosine similarity (lower distance = more relevant).
            - "text": The full text of the retrieved passage.
    """
    client, collection = _ensure_initialized()

    # Embed the query
    query_emb_result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[query],
    )
    query_embedding = query_emb_result.embeddings[0].values

    # Retrieve from ChromaDB
    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(num_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    results = []
    for i in range(len(raw["ids"][0])):
        distance = raw["distances"][0][i]
        # Filter out low-relevance results (cosine distance > 0.5 means weak match)
        if distance > 0.5:
            continue
        results.append(
            {
                "rank": len(results) + 1,
                "chunk_id": raw["ids"][0][i],
                "doc_id": raw["metadatas"][0][i].get("doc_id", "unknown"),
                "title": raw["metadatas"][0][i].get("title", ""),
                "section_name": raw["metadatas"][0][i].get("section_name", ""),
                "filing_date": raw["metadatas"][0][i].get("filing_date", ""),
                "relevance_score": round(1.0 - distance, 4),  # convert distance to similarity
                "text": raw["documents"][0][i],
            }
        )

    return {
        "query": query,
        "num_results": len(results),
        "results": results,
    }


# ---------------------------------------------------------------------------
# TOOL 2: get_document_metadata
# ---------------------------------------------------------------------------


def get_document_metadata(doc_id: str) -> dict[str, Any]:
    """
    Retrieve metadata for a specific financial document by its document ID.

    Use this tool when the user asks about a specific document or when you
    need to provide additional context about a filing (e.g., filing date,
    issuer, document type, available sections).

    Args:
        doc_id: The document identifier (e.g., "ACME-10K-2025",
                "GLOBALFUND-PROSPECTUS-2025", "OCC-BULLETIN-2025-15").

    Returns:
        A dict with the document metadata, or an error message if the
        document ID is not found.
    """
    metadata = SAMPLE_DOCUMENTS_METADATA.get(doc_id)
    if metadata is None:
        # Try case-insensitive lookup
        for key, val in SAMPLE_DOCUMENTS_METADATA.items():
            if key.lower() == doc_id.lower():
                metadata = val
                doc_id = key
                break

    if metadata is None:
        available = list(SAMPLE_DOCUMENTS_METADATA.keys())
        return {
            "error": f"Document '{doc_id}' not found.",
            "available_documents": available,
        }

    return {
        "doc_id": doc_id,
        **metadata,
    }


# ---------------------------------------------------------------------------
# TOOL 3: summarize_section
# ---------------------------------------------------------------------------


def summarize_section(doc_id: str, section_name: str) -> dict[str, Any]:
    """
    Retrieve all text from a specific section of a financial document.

    Use this tool when the user asks for a summary or detailed view of a
    particular section (e.g., "Show me the Risk Factors from the 10-K" or
    "What does the MD&A section say?").

    This returns the full text of all chunks belonging to the specified
    section so the agent can synthesize a comprehensive summary.

    Args:
        doc_id: The document identifier (e.g., "ACME-10K-2025").
        section_name: The name of the section to retrieve (e.g.,
                      "Risk Factors", "Management Discussion and Analysis").

    Returns:
        A dict containing the combined section text, or an error if the
        section is not found.
    """
    _, collection = _ensure_initialized()

    # Query ChromaDB for all chunks matching this doc_id and section
    all_data = collection.get(
        where={
            "$and": [
                {"doc_id": {"$eq": doc_id}},
                {"section_name": {"$eq": section_name}},
            ]
        },
        include=["documents", "metadatas"],
    )

    if not all_data["ids"]:
        # Try a more flexible search if exact match fails
        all_data = collection.get(
            where={"doc_id": {"$eq": doc_id}},
            include=["documents", "metadatas"],
        )
        if not all_data["ids"]:
            return {
                "error": f"No content found for doc_id='{doc_id}', section='{section_name}'.",
                "suggestion": "Use search_financial_docs to find relevant passages.",
            }

        available_sections = list({m["section_name"] for m in all_data["metadatas"]})
        return {
            "error": f"Section '{section_name}' not found in document '{doc_id}'.",
            "available_sections": available_sections,
        }

    # Combine all chunk texts for the section
    combined_text = "\n\n".join(all_data["documents"])
    metadata = all_data["metadatas"][0] if all_data["metadatas"] else {}

    return {
        "doc_id": doc_id,
        "section_name": section_name,
        "title": metadata.get("title", ""),
        "filing_date": metadata.get("filing_date", ""),
        "num_chunks": len(all_data["ids"]),
        "full_text": combined_text,
    }


# ---------------------------------------------------------------------------
# AGENT DEFINITION
# ---------------------------------------------------------------------------

# The system instruction is carefully crafted for FSI use cases:
# - Mandates citation of sources
# - Prohibits speculation beyond retrieved context
# - Requires disclaimers for financial information

AGENT_INSTRUCTION = """\
You are a Financial Document Research Assistant specializing in analyzing
SEC filings, earnings reports, fund prospectuses, and regulatory guidance.

YOUR PRIMARY RULES:
1. ALWAYS search the document store before answering factual questions.
   Use the search_financial_docs tool with a well-crafted query.
2. ONLY answer based on information found in the retrieved documents.
   If the documents do not contain sufficient information to answer,
   clearly state: "Based on the available documents, I do not have
   enough information to answer this question."
3. NEVER fabricate financial figures, dates, percentages, or regulatory
   requirements. Every number you cite must come from a retrieved passage.
4. ALWAYS cite your sources using this format:
   (Source: [Document Title], [Section Name], filed [Date])
   Example: (Source: Acme Corp 2025 10-K, Risk Factors, filed 2025-03-15)
5. When summarizing, preserve the precision of financial language.
   Do not round numbers or paraphrase regulatory terms loosely.

YOUR TOOLS:
- search_financial_docs: Use this to find relevant passages for any question.
  Craft specific queries for best results.
- get_document_metadata: Use this to look up details about a specific
  document (filing date, issuer, available sections).
- summarize_section: Use this to retrieve the complete text of a document
  section when the user asks for a detailed summary.

RESPONSE STYLE:
- Be precise, professional, and thorough.
- Structure longer answers with bullet points or numbered lists.
- Always end with source citations.
- If the question touches on investment decisions, include the disclaimer:
  "This information is for research purposes only and does not constitute
  investment advice."

EXAMPLE INTERACTION:
User: "What are the main risk factors for Acme Corp?"
You: [Search for risk factors] -> [Read retrieved passages] ->
     [Synthesize answer with specific details from the passages] ->
     [Cite source document and section]
"""


def create_financial_qa_agent() -> Agent:
    """
    Create the RAG-powered Financial Q&A Agent using Google ADK.

    The agent is configured with:
    - Gemini 2.0 Flash as the reasoning model
    - Three retrieval tools (search, metadata, summarize)
    - A detailed system instruction for FSI accuracy and citations
    """
    agent = Agent(
        name="financial_document_qa",
        model=GENERATION_MODEL,
        description=(
            "A financial document research assistant that answers questions "
            "by retrieving information from indexed SEC filings, earnings "
            "reports, prospectuses, and regulatory guidance."
        ),
        instruction=AGENT_INSTRUCTION,
        tools=[
            search_financial_docs,
            get_document_metadata,
            summarize_section,
        ],
    )
    return agent


# ---------------------------------------------------------------------------
# AGENT RUNNER
# ---------------------------------------------------------------------------


async def run_query(runner: InMemoryRunner, user_id: str, session_id: str, query: str) -> str:
    """
    Send a query to the agent and collect the final response.

    This function iterates over all events emitted by the agent (tool calls,
    intermediate reasoning, final answer) and prints them for educational
    visibility.

    Args:
        runner: An ADK InMemoryRunner wrapping the agent.
        user_id: User identifier for session management.
        session_id: Session identifier for conversation continuity.
        query: The user's natural-language question.

    Returns:
        The agent's final text response.
    """
    console.print(Panel(f"[bold]{query}[/bold]", title="User Query", border_style="blue"))

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=query)],
    )

    final_text = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        # Display tool calls for educational transparency
        if hasattr(event, "content") and event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "function_call") and part.function_call:
                    fc = part.function_call
                    console.print(
                        f"  [yellow]Tool call:[/yellow] {fc.name}"
                        f"({_truncate_args(fc.args)})"
                    )
                elif hasattr(part, "function_response") and part.function_response:
                    fr = part.function_response
                    console.print(
                        f"  [green]Tool result:[/green] {fr.name} "
                        f"[dim](response received)[/dim]"
                    )

        # Capture final response
        if event.is_final_response():
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        final_text += part.text

    # Display the final answer
    console.print(Panel(
        Markdown(final_text),
        title="[bold cyan]Financial Document QA Agent[/bold cyan]",
        border_style="cyan",
    ))

    return final_text


def _truncate_args(args: dict | None, max_len: int = 120) -> str:
    """Truncate tool call arguments for display."""
    if not args:
        return ""
    s = str(args)
    return s[:max_len] + "..." if len(s) > max_len else s


# ---------------------------------------------------------------------------
# MAIN -- Interactive demo
# ---------------------------------------------------------------------------


async def main() -> None:
    """
    Run the Financial Document Q&A Agent with sample queries.

    This demonstrates the full RAG loop:
        1. User asks a question
        2. Agent calls search_financial_docs to retrieve relevant passages
        3. Agent synthesizes an answer grounded in the retrieved text
        4. Agent cites sources
    """
    console.print(Panel(
        "[bold]Module 5 -- RAG-Powered Financial Document Q&A Agent[/bold]\n\n"
        "This agent answers questions about financial documents by retrieving\n"
        "relevant passages from a ChromaDB vector store and generating\n"
        "grounded, cited answers using Gemini.",
        border_style="bright_blue",
    ))

    # Initialize the shared resources (genai client + ChromaDB)
    _ensure_initialized()

    # Create the agent and runner
    agent = create_financial_qa_agent()
    runner = InMemoryRunner(agent=agent, app_name="fsi_rag_qa")

    user_id = "analyst_01"
    session_id = "research_session_001"

    # ---- Sample queries that exercise different aspects of the RAG agent ----

    sample_queries = [
        # Query 1: Risk factor analysis (should retrieve from 10-K Risk Factors)
        "What are the key risk factors mentioned in Acme Corp's annual report? "
        "Please be specific about the financial figures cited.",

        # Query 2: Forward-looking guidance (should retrieve from MD&A)
        "What is Acme Corp's revenue guidance for the next fiscal year, and "
        "what assumptions is management making?",

        # Query 3: Earnings specifics (should retrieve from Q4 earnings)
        "How much did Acme Corp earn per share in Q4 2025, and how did that "
        "compare to analyst expectations?",

        # Query 4: Regulatory question (should retrieve from OCC bulletin)
        "What are the OCC's supervisory expectations for banks using AI and "
        "large language models?",

        # Query 5: Fund information (should retrieve from prospectus)
        "What is the investment strategy and expense ratio of the Global "
        "Growth Equity Fund?",
    ]

    for i, query in enumerate(sample_queries, 1):
        console.print(f"\n{'='*80}")
        console.print(f"[bold bright_blue]  Demo Query {i} of {len(sample_queries)}[/bold bright_blue]")
        console.print(f"{'='*80}\n")

        await run_query(runner, user_id, session_id, query)

    # ---- Interactive mode (optional) ----------------------------------------

    console.print(f"\n{'='*80}")
    console.print("[bold bright_green]  Interactive Mode[/bold bright_green]")
    console.print(f"{'='*80}")
    console.print(
        "\nYou can now ask your own questions about the indexed financial documents.\n"
        "Type [bold]quit[/bold] or [bold]exit[/bold] to stop.\n"
    )
    console.print("[dim]Available documents:[/dim]")
    for doc_id, meta in SAMPLE_DOCUMENTS_METADATA.items():
        console.print(f"  - {doc_id}: {meta['title']}")
    console.print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break

        await run_query(runner, user_id, session_id, user_input)


if __name__ == "__main__":
    asyncio.run(main())
