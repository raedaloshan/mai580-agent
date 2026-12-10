from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from app.state import State
from app.tools import TOOLS
from app.nodes import agent


def build_graph(checkpointer=None):
    """Build the agent graph.

    checkpointer=None  -> in-memory checkpointer (default, Stage 6)
    checkpointer=saver -> any saver, e.g. SqliteSaver for persistence
    checkpointer=False -> no memory at all (used in the Stage 6 experiment)
    """
    builder = StateGraph(State)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)   # -> "tools" or END
    builder.add_edge("tools", "agent")

    if checkpointer is None:
        checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)


def run_graph(graph, inputs, config=None):
    """Invoke with a step budget. config carries the thread_id."""
    config = {**(config or {}), "recursion_limit": 12}
    try:
        return graph.invoke(inputs, config)
    except GraphRecursionError:
        return {"messages": [AIMessage("I could not finish this request within my step budget.")]}
