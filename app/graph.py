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
from app.planning import planner, make_executor, replanner, should_continue


def build_agent_graph():
    """Stage 5 ReAct agent (agent <-> tools), compiled without a checkpointer."""
    builder = StateGraph(State)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


def build_planning_graph(react_graph):
    """Stage 9: planner -> executor -> replanner, looping until the plan is empty."""
    builder = StateGraph(State)
    builder.add_node("planner", planner)
    builder.add_node("executor", make_executor(react_graph))
    builder.add_node("replanner", replanner)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "replanner")
    builder.add_conditional_edges("replanner", should_continue)   # -> "executor" or END
    return builder.compile()


def make_plan_and_execute(planning_graph):
    """A node that runs the planning graph on the latest request only.

    It starts the sub-flow with a fresh plan/past_steps every time, so results from
    an earlier request in the same thread are not mixed in, and returns only the answer.
    """
    def plan_and_execute(state: State) -> dict:
        inputs = {"messages": [state["messages"][-1]], "profile": state.get("profile", {})}
        try:
            out = planning_graph.invoke(inputs, {"recursion_limit": 30})
        except GraphRecursionError:
            return {"messages": [AIMessage("I could not finish this plan within my step budget.")]}
        return {"messages": [out["messages"][-1]]}
    return plan_and_execute


def build_graph(checkpointer=None, store=None):
    """Build the full agent graph.

    checkpointer: None -> InMemorySaver (Stage 6), a saver such as SqliteSaver, or False for no memory.
    store:        None -> InMemoryStore (Stage 7, long-term memory per user).
    """
    react_graph = build_agent_graph()
    planning_graph = build_planning_graph(react_graph)

    builder = StateGraph(State, context_schema=Context)
    builder.add_node("load_profile", load_profile)
    builder.add_node("classify", classify)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grounded_answer", grounded_answer)
    builder.add_node("plan_and_execute", make_plan_and_execute(planning_graph))
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("remember", remember)

    builder.add_edge(START, "load_profile")
    builder.add_edge("load_profile", "classify")
    # policy -> workflow RAG; planning -> plan-and-execute; everything else -> tool agent
    builder.add_conditional_edges("classify", route_after_classify,
                                  {"retrieve": "retrieve", "plan_and_execute": "plan_and_execute",
                                   "agent": "agent"})
    builder.add_edge("retrieve", "grounded_answer")
    builder.add_edge("grounded_answer", "remember")
    builder.add_edge("plan_and_execute", "remember")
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
