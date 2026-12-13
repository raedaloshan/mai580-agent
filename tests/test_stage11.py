from langchain_core.messages import HumanMessage
from langgraph.types import Command
from app.graph import build_graph
from app.state import Context


def test_write_action_pauses_and_resumes():
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "hitl"}}
    ctx = Context(user_id="u1")
    out = graph.invoke({"messages": [HumanMessage("Register me in SE 301 for Fall.")]}, cfg, context=ctx)
    assert "__interrupt__" in out
    graph.invoke(Command(resume={"action": "reject", "reason": "test"}), cfg, context=ctx)
    history = graph.get_state(cfg).values["messages"]
    assert any(m.type == "tool" and m.content.startswith("Rejected") for m in history)
