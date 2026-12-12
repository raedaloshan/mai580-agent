from app.rag import retrieve_docs


def test_retrieval_finds_withdrawal_policy():
    hits = retrieve_docs("deadline to withdraw from a course")
    assert any("withdraw" in h["source"] for h in hits)
