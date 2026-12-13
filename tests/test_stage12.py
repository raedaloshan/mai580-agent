from langchain_core.messages import HumanMessage
from app.graph import build_graph
from app.monitor import run_traced
from app.state import Context


def test_trace_written(tmp_path):
    graph = build_graph()
    run = run_traced(graph, {"messages": [HumanMessage("What is SE 444?")]},
                     {"configurable": {"thread_id": "m1"}}, Context(user_id="u1"),
                     log=tmp_path / "t.jsonl")
    assert run["status"] == "ok" and run["nodes"] and run["latency_s"] > 0
