"""Stage 10: each architecture is its own compiled subgraph sharing State.

    START -> load_profile -> classify_complexity -> simple      -> direct_answer -> remember -> END
                                                 -> predictable -> workflow      ->
                                                 -> complex     -> planner       ->

build_graph(architecture=...) also builds the comparison versions:
"direct" (LLM only), "workflow" (workflow only), "agent" (ReAct agent only), "hybrid" (default).
"""
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore
from app.state import State, Context
import app.config as app_config
from app.tools import TOOLS
from app.nodes import (agent, load_profile, remember, retrieve, grounded_answer,
                       classify_complexity, route_by_complexity, route_workflow, lookup, direct_llm,
                       route_after_agent, approval, register,
                       classify, answer_policy, answer_course, answer_gpa, answer_general)
from app.planning import planner, make_executor, replanner, should_continue
from app.reflection import validate, route_after_validate, add_critique, abstain, last_request
from app.guards import (input_guard, route_after_input_guard, refuse, tool_authorization,
                        route_after_authorization, output_guard)


# ---------------- subgraph builders ----------------

# After the model: no tool calls -> END, otherwise tool_authorization (Stage 14), which sends
# denied batches back to the agent, writes to approval (Stage 11) and reads to tools.
AFTER_AGENT = {"tool_authorization": "tool_authorization", "__end__": END}
AFTER_AUTH = {"agent": "agent", "approval": "approval", "tools": "tools"}


def add_tool_gate(builder):
    """Stage 14: the authorization node and its routing, shared by every agent loop."""
    builder.add_node("tool_authorization", tool_authorization)
    builder.add_conditional_edges("tool_authorization", route_after_authorization, AFTER_AUTH)

def build_agent_graph():
    """Stage 5 ReAct agent (agent <-> tools), compiled without a checkpointer."""
    builder = StateGraph(State)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("approval", approval, destinations=("tools", "agent"))   # Stage 11
    add_tool_gate(builder)                                                     # Stage 14
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, AFTER_AGENT)
    builder.add_edge("tools", "agent")
    return builder.compile()


def build_workflow_graph():
    """Predictable requests, fixed pipelines.

    policy -> retrieve -> grounded_answer            (Stage 8 workflow RAG)
    registration -> register (forced register_course) -> approval -> tools -> agent
    other  -> lookup (forced tool call) -> tools -> agent <-> tools   (look up first, then answer)
    Any write tool call goes through approval (interrupt) before tools.
    """
    builder = StateGraph(State)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grounded_answer", grounded_answer)
    builder.add_node("lookup", lookup)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("agent", agent)
    builder.add_node("approval", approval, destinations=("tools", "agent"))   # Stage 11
    builder.add_node("register", register)                                     # Stage 11
    add_tool_gate(builder)                                                     # Stage 14
    builder.add_conditional_edges(START, route_workflow,
                                  {"retrieve": "retrieve", "lookup": "lookup", "register": "register",
                                   "agent": "agent"})                         # Stage 15: retries
    builder.add_conditional_edges("register", route_after_agent, AFTER_AGENT)  # -> approval
    builder.add_edge("retrieve", "grounded_answer")
    builder.add_edge("grounded_answer", END)
    builder.add_conditional_edges("lookup", route_after_agent, AFTER_AGENT)   # writes need approval here too
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges("agent", route_after_agent, AFTER_AGENT)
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


def build_planner_node(planning_graph):
    """The planner subgraph runs on the latest request only, with a fresh plan/past_steps.

    It is wrapped instead of added directly because past_steps uses operator.add:
    added directly, steps from earlier requests in the same thread would pile up.
    """
    def planner_node(state: State) -> dict:
        request = last_request(state)
        if state.get("retry_count"):                       # Stage 15: re-plan with the critique
            request = HumanMessage(f"{request.content}\n\nA reviewer found problems in the "
                                   f"previous answer: {state.get('critique')}")
        inputs = {"messages": [request], "profile": state.get("profile", {})}
        try:
            out = planning_graph.invoke(inputs, {"recursion_limit": 30})
        except GraphRecursionError:
            return {"messages": [AIMessage("I could not finish this plan within my step budget.")]}
        # Stage 15: the step results are the evidence the validator checks the plan against
        return {"messages": [out["messages"][-1]],
                "evidence": [f"{step}: {result}" for step, result in out.get("past_steps", [])]}
    return planner_node


# ---------------- full system ----------------

ARCHITECTURES = ("hybrid", "direct", "workflow", "agent", "router")


def route_by_intent(state: State) -> str:
    """Stage 3 router: one answer node per intent, no tools."""
    return {"policy": "answer_policy", "course_info": "answer_course",
            "gpa": "answer_gpa"}.get(state["intent"], "answer_general")


def build_graph(checkpointer=None, store=None, architecture="hybrid", config=None):
    """Build the system.

    checkpointer: None -> InMemorySaver, a saver such as SqliteSaver, or False for no memory.
    store:        None -> InMemoryStore (long-term memory per user).
    architecture: "hybrid" (default), or a single architecture for comparison.
                  "router" rebuilds the Stage 3 system (intent router, no tools) for Stage 13.
    config:       Stage 16. None -> the active version (config/ACTIVE), a version name such as
                  "v002", or a config dict (the improvement loop's candidate).
    """
    app_config.use(config)
    react_graph = build_agent_graph()

    builder = StateGraph(State, context_schema=Context)
    builder.add_node("load_profile", load_profile)
    builder.add_node("input_guard", input_guard)        # Stage 14
    builder.add_node("refuse", refuse)                  # Stage 14: blocked -> END, nothing remembered
    builder.add_node("output_guard", output_guard)      # Stage 14
    builder.add_node("remember", remember)
    builder.add_edge(START, "load_profile")
    builder.add_edge("load_profile", "input_guard")
    builder.add_edge("refuse", END)
    builder.add_edge("output_guard", "remember")
    builder.add_edge("remember", END)

    # Stage 15: every answer is validated; retries go back to the node that answered.
    builder.add_node("validate", validate)
    builder.add_node("add_critique", add_critique)
    builder.add_node("abstain", abstain)
    builder.add_conditional_edges("validate", route_after_validate,
                                  {"respond": "output_guard", "add_critique": "add_critique",
                                   "abstain": "abstain"})
    builder.add_edge("abstain", "output_guard")

    def retry_goes_to(route_fn, targets):
        builder.add_conditional_edges("add_critique", route_fn, {t: t for t in targets})

    def after_input_guard(first_node):
        builder.add_conditional_edges("input_guard", route_after_input_guard,
                                      {"refuse": "refuse", "continue": first_node})

    if architecture == "hybrid":
        builder.add_node("classify_complexity", classify_complexity)
        # simple: one ReAct pass. A tool-less LLM would invent course facts such as SE 444's credits.
        builder.add_node("direct_answer", react_graph)              # compiled graph used as a node
        builder.add_node("workflow", build_workflow_graph())
        builder.add_node("planner", build_planner_node(build_planning_graph(react_graph)))
        after_input_guard("classify_complexity")
        builder.add_conditional_edges("classify_complexity", route_by_complexity,
                                      {"direct_answer": "direct_answer", "workflow": "workflow",
                                       "planner": "planner"})
        for node in ("direct_answer", "workflow", "planner"):
            builder.add_edge(node, "validate")
        retry_goes_to(route_by_complexity, ("direct_answer", "workflow", "planner"))
    elif architecture == "direct":
        builder.add_node("direct_llm", direct_llm)
        after_input_guard("direct_llm")
        builder.add_edge("direct_llm", "validate")
        retry_goes_to(lambda s: "direct_llm", ("direct_llm",))
    elif architecture == "workflow":
        builder.add_node("classify_complexity", classify_complexity)   # sets the intent
        builder.add_node("workflow", build_workflow_graph())
        after_input_guard("classify_complexity")
        builder.add_edge("classify_complexity", "workflow")
        builder.add_edge("workflow", "validate")
        retry_goes_to(lambda s: "workflow", ("workflow",))
    elif architecture == "agent":
        builder.add_node("agent", react_graph)
        after_input_guard("agent")
        builder.add_edge("agent", "validate")
        retry_goes_to(lambda s: "agent", ("agent",))
    elif architecture == "router":                                  # Stage 3 version
        builder.add_node("classify", classify)
        answers = {"answer_policy": answer_policy, "answer_course": answer_course,
                   "answer_gpa": answer_gpa, "answer_general": answer_general}
        for name, fn in answers.items():
            builder.add_node(name, fn)
            builder.add_edge(name, "validate")
        after_input_guard("classify")
        retry_goes_to(route_by_intent, tuple(answers))
        builder.add_conditional_edges("classify", route_by_intent, {n: n for n in answers})
    else:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}")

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
