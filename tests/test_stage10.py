import pytest
from langchain_core.messages import HumanMessage
from app.nodes import classify_complexity


@pytest.mark.parametrize("text,level", [
    ("What is SE 444?", "simple"),
    ("Can I register for SE 444? I completed SE 301 and CS 220.", "predictable"),
    ("Plan my next two semesters with at most 15 credits each.", "complex"),
])
def test_complexity_router(text, level):
    assert classify_complexity({"messages": [HumanMessage(text)]})["complexity"] == level
