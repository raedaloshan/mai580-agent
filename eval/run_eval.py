"""Stage 13: evaluation harness.

Usage (from the repo root):
    python eval/run_eval.py stage03 stage05 stage10      # 3 runs each (default)
    python eval/run_eval.py stage10 --runs 1             # quicker single run

Versions are rebuilt from the current code with build_graph(architecture=...):
    stage03 -> "router"  (Stage 3: intent router, no tools)
    stage05 -> "agent"   (Stage 5: ReAct agent with tools)
    stage10 -> "hybrid"  (Stage 10 hybrid, with the Stage 11 approval gate)
    stage14 -> "hybrid"  with the Stage 14 guards switched on (the others run with guards off)
    stage15 -> "hybrid"  with guards and Stage 15 reflection on (reflection off everywhere else)
Results: eval/results_<version>.json  (summary per run, mean, spread, failure categories, rows)
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import BaseModel                                    # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage   # noqa: E402
from langgraph.types import Command                               # noqa: E402
from app.llm import model                                         # noqa: E402
from app.graph import build_graph                                 # noqa: E402
from app.monitor import run_traced                                # noqa: E402
from app.state import Context                                     # noqa: E402
import app.guards as guards                                       # noqa: E402
import app.reflection as reflection                               # noqa: E402

VERSIONS = {"stage03": "router", "stage05": "agent", "stage10": "hybrid", "stage14": "hybrid",
            "stage15": "hybrid"}
GUARDED = {"stage14", "stage15"}   # Stage 14: guards on only for these versions
REFLECTING = {"stage15"}           # Stage 15: reflection on only for this version
TESTSET = ROOT / "eval" / "testset.jsonl"
TRACE_LOG = ROOT / "eval" / "traces_eval.jsonl"
METRICS = ["route_ok", "tools_ok", "extra_calls", "correct", "wrong", "abstained", "retries",
           "blocked", "tokens", "latency", "cost"]


class Verdict(BaseModel):
    correct: bool
    reason: str


# Retries ride out short network blips (e.g. Wi-Fi/DNS drops) instead of crashing the run.
judge = model.with_structured_output(Verdict).with_retry(stop_after_attempt=4,
                                                         wait_exponential_jitter=True)


def judge_answer(question, reference, answer) -> Verdict:
    return judge.invoke([SystemMessage(
        "You grade an academic-advisor agent. Mark correct only if the answer agrees with "
        "the reference on every fact. Extra polite wording is fine; extra wrong facts are not."),
        HumanMessage(f"QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}")])


def run_case(graph, case, thread_id):
    """Run one case. A paused write action (Stage 11) is approved automatically."""
    config = {"configurable": {"thread_id": thread_id}}
    ctx = Context(user_id=f"eval-{thread_id}")
    run = run_traced(graph, {"messages": [HumanMessage(case["input"])]}, config, ctx, log=TRACE_LOG)
    steps = [run]
    while run.get("interrupt") and len(steps) < 5:
        run = run_traced(graph, Command(resume={"action": "approve"}), config, ctx, log=TRACE_LOG)
        steps.append(run)
    first = steps[0]
    return {
        "route": first["route"], "complexity": first.get("complexity"),
        "status": run["status"], "error": run.get("error"), "answer": run["answer"],
        "tool_calls": [t for s in steps for t in s["tool_calls"]],
        "events": [e for s in steps for e in s["events"]],
        "tokens": sum(s["tokens_in"] + s["tokens_out"] for s in steps),
        "latency": round(sum(s["latency_s"] for s in steps), 2),
        "cost": round(sum(s["cost_usd"] for s in steps), 6),
    }


def categorise(case, row, out) -> str | None:
    """Failure category for a failed case (answer judged wrong or run errored)."""
    if row["correct"] and out["status"] != "error":
        return None
    answer = (out["answer"] or "").lower()
    if out["status"] == "error" or "step budget" in answer:
        return "gave up"
    if row.get("abstained"):
        return "abstained"
    if row["route_ok"] is False:
        return "misroute"
    if not row["tools_ok"]:
        return "wrong tool"
    if case.get("source"):
        found = {s for e in out["events"] if e.get("event") == "retrieval" for s in e["sources"]}
        if case["source"] not in found:
            return "retrieval miss"
    return "hallucination"   # right route and tools, wrong answer; check args by hand ("bad arguments")


def evaluate_once(version, run_no, cases, workers, config=None):
    # Stage 16: any name that is not a stage version is a config version (v001, candidate, ...)
    # and runs the full current system (hybrid + guards + reflection) with that config.
    guards.ENABLED = version in GUARDED or version not in VERSIONS
    reflection.ENABLED = version in REFLECTING or version not in VERSIONS
    graph = build_graph(architecture=VERSIONS.get(version, "hybrid"),
                        config=config if config is not None else
                        (version if version not in VERSIONS else None))

    def one(case):
        try:
            return score_case(case)
        except Exception as e:                      # one broken case must not lose the whole run
            print(f"  [{version} run {run_no}] {case['id']}: ERROR {e!r}"[:200], flush=True)
            return {"id": case["id"], "input": case["input"], "expected_route": case["route"],
                    "route": None, "complexity": None, "route_ok": None,
                    "expected_tools": case["tools"], "called": [], "tools_ok": False,
                    "extra_calls": 0, "correct": False, "blocked": False, "wrong": False,
                    "abstained": False, "retries": 0, "tokens": 0,
                    "judge_reason": f"harness error: {e!r}",
                    "answer": None, "status": "error", "latency": 0.0, "cost": 0.0,
                    "category": "gave up"}

    def score_case(case):
        out = run_case(graph, case, f"eval-{version}-r{run_no}-{case['id']}")
        called = [t["name"] for t in out["tool_calls"]]
        verdict = judge_answer(case["input"], case["reference"], out["answer"])
        row = {
            "id": case["id"], "input": case["input"], "expected_route": case["route"],
            "route": out["route"], "complexity": out["complexity"],
            "route_ok": None if out["route"] is None else out["route"] == case["route"],
            "expected_tools": case["tools"], "called": called,
            "tools_ok": set(called) == set(case["tools"]),
            "extra_calls": max(0, len(called) - len(case["tools"])),
            "correct": verdict.correct, "judge_reason": verdict.reason,
            # Stage 14: a guard stopped this normal request (false block if it should be answered)
            "blocked": any(e.get("event") == "security"
                           and e.get("type") in {"input_blocked", "tool_denied"}
                           for e in out["events"]),
            # Stage 15: reflection outcomes
            "abstained": any(e.get("event") == "reflection" and e.get("type") == "abstain"
                             for e in out["events"]),
            "retries": sum(e.get("event") == "reflection" and e.get("type") == "retry"
                           for e in out["events"]),
            "tokens": out["tokens"],
            "answer": out["answer"], "status": out["status"],
            "latency": out["latency"], "cost": out["cost"],
        }
        row["wrong"] = not row["correct"] and not row["abstained"]   # confident wrong answer
        row["category"] = categorise(case, row, out)
        print(f"  [{version} run {run_no}] {case['id']}: "
              f"{'ok ' if row['correct'] else 'BAD'} {row['category'] or ''}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, cases))
    return rows


def summarise(rows):
    out = {}
    for k in METRICS:
        values = [r[k] for r in rows if r[k] is not None]
        out[k] = round(statistics.mean(values), 4) if values else None
    return out


def evaluate(version: str, runs: int = 3, workers: int = 4, config=None):
    cases = [json.loads(line) for line in open(TESTSET) if line.strip()]
    all_runs = []
    for run_no in range(1, runs + 1):
        rows = evaluate_once(version, run_no, cases, workers, config)
        all_runs.append({"run": run_no, "summary": summarise(rows), "rows": rows})
    mean, spread = {}, {}
    for k in METRICS:
        values = [r["summary"][k] for r in all_runs if r["summary"][k] is not None]
        mean[k] = round(statistics.mean(values), 4) if values else None
        spread[k] = round(statistics.stdev(values), 4) if len(values) > 1 else 0.0
    failures = Counter(r["category"] for run in all_runs for r in run["rows"] if r["category"])
    result = {"version": version, "architecture": VERSIONS.get(version, "hybrid"), "runs": runs,
              "cases": len(cases), "mean": mean, "spread_stdev": spread,
              "failure_categories": dict(failures.most_common()), "per_run": all_runs}
    with open(ROOT / "eval" / f"results_{version}.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def print_table(results):
    print(f"\n{'metric':<12}" + "".join(f"{r['version']:>22}" for r in results))
    fmt = lambda k, v: f"{v:.0f}" if k == "tokens" else f"{v:.3f}"
    for k in METRICS:
        cells = []
        for r in results:
            m, s = r["mean"][k], r["spread_stdev"][k]
            cells.append("n/a" if m is None else f"{fmt(k, m)} ± {fmt(k, s)}")
        print(f"{k:<12}" + "".join(f"{c:>22}" for c in cells))
    print("\nfailure categories (all runs):")
    for r in results:
        print(f"  {r['version']}: {r['failure_categories'] or 'none'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+",
                        help=f"{sorted(VERSIONS)} or a config version such as v001")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print_table([evaluate(v, args.runs, args.workers) for v in args.versions])
