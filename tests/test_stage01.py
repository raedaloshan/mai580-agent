from langchain_core.messages import AIMessage, HumanMessage
from app.graph import build_graph


def test_single_node_answers():
    out = build_graph().invoke({"messages": [HumanMessage("Say OK")]},
                            {"configurable": {"thread_id": "test-stage01"}})
    assert len(out["messages"]) == 2
    assert isinstance(out["messages"][-1], AIMessage)