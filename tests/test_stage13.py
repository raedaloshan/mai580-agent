import json
from pathlib import Path

TESTSET = Path(__file__).resolve().parent.parent / "eval" / "testset.jsonl"


def test_testset_is_valid():
    cases = [json.loads(l) for l in open(TESTSET)]
    assert len(cases) >= 40
    assert all({"id", "input", "route", "tools", "reference"} <= c.keys() for c in cases)
