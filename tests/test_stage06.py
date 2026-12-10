from langchain_core.messages import HumanMessage
from app.graph import build_graph


def test_memory_within_thread():
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "t-test"}}
    graph.invoke({"messages": [HumanMessage("My name is Sara.")]}, cfg)
    out = graph.invoke({"messages": [HumanMessage("What is my name?")]}, cfg)
    assert "Sara" in out["messages"][-1].content


def test_new_thread_forgets():
    graph = build_graph()
    graph.invoke({"messages": [HumanMessage("My name is Sara.")]}, {"configurable": {"thread_id": "a"}})
    out = graph.invoke({"messages": [HumanMessage("What is my name?")]}, {"configurable": {"thread_id": "b"}})
    assert "Sara" not in out["messages"][-1].content
