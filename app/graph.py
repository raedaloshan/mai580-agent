from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.memory import InMemoryStore
from app.state import State, Context
from app.tools import TOOLS
from app.nodes import (agent, load_profile, remember, classify, route_after_classify,
                       retrieve, grounded_answer)


def build_graph(checkpointer=None, store=None):
    """Build the agent graph.

    checkpointer: None -> InMemorySaver (Stage 6), a saver such as SqliteSaver, or False for no memory.
    store:        None -> InMemoryStore (Stage 7, long-term memory per user).
    """
    builder = StateGraph(State, context_schema=Context)
    builder.add_node("load_profile", load_profile)
    builder.add_node("classify", classify)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grounded_answer", grounded_answer)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("remember", remember)

    builder.add_edge(START, "load_profile")
    builder.add_edge("load_profile", "classify")
    # Stage 8: policy -> workflow RAG; everything else -> tool agent (agentic RAG via search_policies)
    builder.add_conditional_edges("classify", route_after_classify,
                                  {"retrieve": "retrieve", "agent": "agent"})
    builder.add_edge("retrieve", "grounded_answer")
    builder.add_edge("grounded_answer", "remember")
    # tool call -> "tools"; final answer -> "remember"
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "remember"})
    builder.add_edge("tools", "agent")
    builder.add_edge("remember", END)

    if checkpointer is None:
        checkpointer = InMemorySaver()
    if store is None:
        store = InMemoryStore()
    return builder.compile(checkpointer=checkpointer, store=store)


def run_graph(graph, inputs, config=None, context=None):
    """Invoke with a step budget. config carries the thread_id, context the user_id."""
    config = {**(config or {}), "recursion_limit": 12}
    try:
        return graph.invoke(inputs, config, context=context)
    except GraphRecursionError:
        return {"messages": [AIMessage("I could not finish this request within my step budget.")]}
