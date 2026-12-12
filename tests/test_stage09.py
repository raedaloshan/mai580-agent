from app.planning import should_continue


def test_should_continue():
    assert should_continue({"plan": ["a"]}) == "executor"
    assert should_continue({"plan": []}) == "__end__"
