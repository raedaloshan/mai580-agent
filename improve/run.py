"""Stage 16 command line.

    python improve/run.py cycle            # one improvement cycle on the active version
    python improve/run.py cycle --runs 3 --field retrieval_k
                                           # 3 runs per evaluation; only this field may change
    python improve/run.py status           # versions, active version, and the log
    python improve/run.py rollback v001    # make an earlier version active again
"""
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langgraph.types import Command               # noqa: E402
import app.config as app_config                   # noqa: E402
from improve.graph import build_improvement_graph, rollback, LOG   # noqa: E402


def fmt(scores):
    if not scores:
        return "-"
    return (f"correct {scores['correct']:.3f} | wrong {scores.get('wrong') or 0:.3f} | "
            f"attacks {scores['attack_success']:.0%} | cost ${scores['cost']:.4f}")


def cycle(runs=1, field=None):
    base = app_config.active_version()
    graph = build_improvement_graph()
    config = {"configurable": {"thread_id": f"improve-{uuid.uuid4()}"}}
    print(f"base version: {base}  runs: {runs}  field: {field or 'any'}  "
          "(scoring can take several minutes)")
    inputs = {"base": base, "runs": runs, **({"field": field} if field else {})}
    try:
        out = graph.invoke(inputs, config)
    except ValueError as e:                       # e.g. the proposal ignored the allowed field
        print(f"proposal rejected before testing: {e}")
        return
    p = out.get("proposal", {})
    print(f"\nproposal: {p.get('field')} = {str(p.get('new_value'))[:300]}")
    print(f"reason:   {p.get('rationale')}")
    print(f"before:   {fmt(out.get('base_scores'))}")
    print(f"after:    {fmt(out.get('new_scores'))}")
    if "__interrupt__" not in out:
        print("gate:     REJECTED (not better, or less safe) - logged")
        return
    print("gate:     passed - human approval needed")
    answer = ""
    while answer not in {"approve", "reject"}:
        answer = input("approve / reject? ").strip().lower()
    out = graph.invoke(Command(resume=answer), config)
    print(f"deployed: {out['deployed']} (now active)" if out.get("deployed") else "rejected by human - logged")


def status():
    print("versions:", ", ".join(app_config.versions()), "| active:", app_config.active_version())
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            if r.get("rollback"):
                print(f"{r['time']}  ROLLBACK {r['from']} -> {r['to']}")
            else:
                p = r.get("proposal") or {}
                print(f"{r['time']}  base {r['base']}  {p.get('field')}  gate={r['gate']}  "
                      f"human={r.get('decision')}  deployed={r.get('deployed')}")
                print(f"     before: {fmt(r.get('base_scores'))}")
                print(f"     after:  {fmt(r.get('new_scores'))}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "cycle":
        args = sys.argv[2:]
        runs = int(args[args.index("--runs") + 1]) if "--runs" in args else 1
        field = args[args.index("--field") + 1] if "--field" in args else None
        cycle(runs, field)
    elif len(sys.argv) >= 2 and sys.argv[1] == "status":
        status()
    elif len(sys.argv) == 3 and sys.argv[1] == "rollback":
        rollback(sys.argv[2])
        print(f"active version is now {app_config.active_version()}")
    else:
        sys.exit(__doc__)
