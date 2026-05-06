#!/usr/bin/env python3
"""
MCP server — exposes all local-ai tools to OpenCode / Claude Desktop / any MCP client.
Transport: stdio (default) or SSE with --sse flag.

Usage:
  stdio: python mcp_server.py
  SSE:   python mcp_server.py --sse --port 3000
"""
import sys
import argparse
from pathlib import Path

# Patch Reviver default before langgraph/langchain imports
from langchain_core.load.load import Reviver as _Reviver
_orig_reviver_init = _Reviver.__init__
def _patched_reviver_init(self, allowed_objects="messages", **kwargs):
    _orig_reviver_init(self, allowed_objects=allowed_objects, **kwargs)
_Reviver.__init__ = _patched_reviver_init

from mcp.server.fastmcp import FastMCP
from agent.config import cfg
from agent.tools.code_exec import execute_python, execute_bash
from agent.tools.web_search import web_search
from agent.tools.file_ops import read_file, write_file, list_directory
from agent.memory.vector_store import rag_query, rag_add, rag_list, rag_delete

mcp = FastMCP(
    "local-ai",
    instructions=(
        "Local AI tools running on Apple Silicon. "
        "Use rag_query for semantic search over ingested documents/repos. "
        "Use execute_python/execute_bash for code execution. "
        "Use web_search for live web results."
    ),
)


@mcp.tool()
def python(code: str) -> str:
    """Execute Python code. Returns stdout/stderr."""
    return execute_python.invoke({"code": code})


@mcp.tool()
def bash(command: str) -> str:
    """Execute a bash command. Returns stdout/stderr."""
    return execute_bash.invoke({"command": command})


@mcp.tool()
def search(query: str, max_results: int = 5) -> str:
    """Search the web with DuckDuckGo."""
    return web_search.invoke({"query": query, "max_results": max_results})


@mcp.tool()
def read(path: str) -> str:
    """Read a file from disk."""
    return read_file.invoke({"path": path})


@mcp.tool()
def write(path: str, content: str) -> str:
    """Write content to a file."""
    return write_file.invoke({"path": path, "content": content})


@mcp.tool()
def ls(path: str = ".") -> str:
    """List directory contents."""
    return list_directory.invoke({"path": path})


@mcp.tool()
def rag_search(query: str, n_results: int = 5) -> str:
    """Hybrid semantic + BM25 search over ingested documents and repos."""
    return rag_query.invoke({"query": query, "n_results": n_results})


@mcp.tool()
def rag_insert(text: str, doc_id: str, source: str = "") -> str:
    """Add a text chunk to the RAG vector store."""
    meta = {"source": source} if source else {}
    return rag_add.invoke({"text": text, "doc_id": doc_id, "metadata": meta})


@mcp.tool()
def rag_ls(limit: int = 20) -> str:
    """List documents in the RAG vector store."""
    return rag_list.invoke({"limit": limit})


@mcp.tool()
def rag_rm(doc_id: str) -> str:
    """Delete a document from the RAG vector store."""
    return rag_delete.invoke({"doc_id": doc_id})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sse", action="store_true", help="Use SSE transport instead of stdio")
    parser.add_argument("--port", type=int, default=3000, help="Port for SSE transport")
    parser.add_argument("--host", default="127.0.0.1", help="Host for SSE transport")
    args = parser.parse_args()

    if args.sse:
        print(f"MCP server (SSE) → http://{args.host}:{args.port}/sse", file=sys.stderr)
        mcp.run(transport="sse", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
