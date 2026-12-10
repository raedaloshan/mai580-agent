from langchain_core.messages import HumanMessage
from app.graph import build_graph
from app.state import Context


def test_profile_survives_new_thread():
    graph = build_graph()
    ctx = Context(user_id="u1")
    graph.invoke({"messages": [HumanMessage("I completed SE 301 and CS 220.")]},
                 {"configurable": {"thread_id": "x1"}}, context=ctx)
    out = graph.invoke({"messages": [HumanMessage("Which courses have I completed?")]},
                       {"configurable": {"thread_id": "x2"}}, context=ctx)
    assert "SE 301" in out["messages"][-1].content
