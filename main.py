#!/usr/bin/env python3
import sys

# Patch Reviver default before langgraph imports trigger LC_REVIVER = Reviver()
from langchain_core.load.load import Reviver as _Reviver
_orig_reviver_init = _Reviver.__init__
def _patched_reviver_init(self, allowed_objects="messages", **kwargs):
    _orig_reviver_init(self, allowed_objects=allowed_objects, **kwargs)
_Reviver.__init__ = _patched_reviver_init
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from langchain_core.messages import HumanMessage, AIMessage

from agent.agent import build_agent

console = Console()


def run_interactive():
    console.print(Panel("[bold cyan]Local AI Agent[/bold cyan] — Qwen3 + LangGraph", expand=False))
    console.print("[dim]Type 'exit' or Ctrl+C to quit[/dim]\n")

    app = build_agent()
    history = []

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            console.print("[dim]Goodbye.[/dim]")
            break

        history.append(HumanMessage(content=user_input))

        with console.status("[bold yellow]Thinking...[/bold yellow]"):
            result = app.invoke({"messages": history})

        history = result["messages"]
        last = history[-1]

        if isinstance(last, AIMessage) and last.content:
            console.print("\n[bold blue]Agent:[/bold blue]")
            console.print(Markdown(last.content))
            console.print()


def run_once(prompt: str):
    app = build_agent()
    result = app.invoke({"messages": [HumanMessage(content=prompt)]})
    last = result["messages"][-1]
    if isinstance(last, AIMessage):
        print(last.content)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_once(" ".join(sys.argv[1:]))
    else:
        run_interactive()
