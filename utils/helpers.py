"""
Helper utilities for running ADK agents in scripts and notebooks.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()


def print_agent_response(agent_name: str, text: str) -> None:
    """Pretty-print an agent response using Rich."""
    console.print(Panel(Markdown(text), title=f"[bold cyan]{agent_name}[/bold cyan]", border_style="cyan"))


def print_event(event: Any) -> None:
    """Print an ADK event in a readable format."""
    author = getattr(event, "author", "system")
    if hasattr(event, "content") and event.content:
        for part in event.content.parts:
            if hasattr(part, "text") and part.text:
                print_agent_response(author, part.text)
            elif hasattr(part, "function_call"):
                console.print(f"  [yellow]→ Tool call:[/yellow] {part.function_call.name}({part.function_call.args})")
            elif hasattr(part, "function_response"):
                console.print(f"  [green]← Tool result:[/green] {part.function_response.name}")


async def run_agent_async(runner, user_id: str, session_id: str, query: str) -> str:
    """Run an ADK agent and return the final text response."""
    from google.genai import types

    final_response = ""
    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=query)],
    )
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response():
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    final_response += part.text
        print_event(event)

    return final_response


def run_agent(runner, user_id: str, session_id: str, query: str) -> str:
    """Synchronous wrapper around run_agent_async."""
    return asyncio.run(run_agent_async(runner, user_id, session_id, query))


def ensure_gcp_auth() -> None:
    """Check that GCP credentials are configured."""
    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("CLOUD_ML_PROJECT_ID")
    creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not project:
        console.print(
            "[bold yellow]Warning:[/bold yellow] GOOGLE_CLOUD_PROJECT is not set. "
            "Some examples may not work. Run: export GOOGLE_CLOUD_PROJECT=your-project-id"
        )
    if not creds:
        console.print(
            "[dim]Tip: If not using default credentials, set GOOGLE_APPLICATION_CREDENTIALS "
            "to your service account key path.[/dim]"
        )
