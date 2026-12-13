from app.reflection import route_after_validate


def test_retry_is_bounded():
    assert route_after_validate({"evaluation_score": 0.0, "retry_count": 0}) == "add_critique"
    assert route_after_validate({"evaluation_score": 0.0, "retry_count": 2}) == "abstain"
    assert route_after_validate({"evaluation_score": 1.0, "retry_count": 0}) == "respond"
