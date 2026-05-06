from __future__ import annotations
from typing import Annotated
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from agent.config import cfg
from agent.tools.code_exec import execute_python, execute_bash
from agent.tools.web_search import web_search
from agent.tools.file_ops import read_file, write_file, list_directory
from agent.memory.vector_store import rag_add, rag_query, rag_list, rag_delete

TOOLS = [
    execute_python,
    execute_bash,
    web_search,
    read_file,
    write_file,
    list_directory,
    rag_add,
    rag_query,
    rag_list,
    rag_delete,
]

SYSTEM_PROMPT = """You are a high-performance local AI agent running on Apple Silicon.

You have access to these tools:
- execute_python: run Python code
- execute_bash: run shell commands
- web_search: search the web (DuckDuckGo)
- read_file / write_file / list_directory: file system operations
- rag_add / rag_query: semantic memory (vector store)

Think step by step. Use tools when needed. Be concise and accurate."""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def build_agent():
    llm = ChatOpenAI(
        base_url=cfg.llm_base_url,
        api_key=cfg.api_key,
        model=cfg.model_name,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
    ).bind_tools(TOOLS)

    tool_node = ToolNode(TOOLS)

    def call_model(state: AgentState) -> AgentState:
        msgs = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in msgs):
            msgs = [SystemMessage(content=SYSTEM_PROMPT)] + msgs
        response = llm.invoke(msgs)
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()
