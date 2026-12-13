"""Stage 12: summarise eval/traces.jsonl.

Run from the repo root:  python eval/summary.py   (or: python eval/summary.py path/to/traces.jsonl)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, quantiles

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "traces.jsonl")
runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
if not runs:
    sys.exit(f"No runs in {path}")


def pct(values, p):
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[p - 1]


latency = sorted(r["latency_s"] for r in runs)
errors = [r for r in runs if r.get("status") == "error"]
tools = Counter(c["name"] for r in runs for c in r.get("tool_calls", []))
routes = Counter(f"{r.get('complexity')}/{r.get('route')}" for r in runs)
node_time = defaultdict(list)
for r in runs:
    for t in r.get("node_timings", []):
        node_time[t["node"]].append(t["s"])

print(f"runs:          {len(runs)}")
print(f"error rate:    {len(errors) / len(runs):.1%}  ({len(errors)} errors)")
print(f"interrupted:   {sum(r.get('status') == 'interrupted' for r in runs)}")
print(f"latency p50:   {pct(latency, 50):.2f}s")
print(f"latency p95:   {pct(latency, 95):.2f}s")
print(f"mean cost:     ${mean(r['cost_usd'] for r in runs):.5f}  (total ${sum(r['cost_usd'] for r in runs):.4f})")
print(f"mean tokens:   {mean(r['tokens_in'] for r in runs):.0f} in / {mean(r['tokens_out'] for r in runs):.0f} out")
print("top 3 tools:  ", ", ".join(f"{n} ({c})" for n, c in tools.most_common(3)) or "none")
print("routes (complexity/intent):")
for route, count in routes.most_common():
    print(f"   {route:<28} {count}")

print("\nslowest nodes (mean seconds):")
for node, secs in sorted(node_time.items(), key=lambda kv: -mean(kv[1]))[:5]:
    print(f"   {node:<28} {mean(secs):.2f}s  over {len(secs)} calls")
top = max(runs, key=lambda r: r["cost_usd"])
print(f"\nmost expensive run: ${top['cost_usd']:.5f}  {top['tokens_in']} in / {top['tokens_out']} out")
print(f"   input: {top['input'][:100]}")
print(f"   route: {top.get('complexity')}/{top.get('route')}  nodes: {len(top['nodes'])}  tools: {len(top['tool_calls'])}")
for r in errors[:3]:
    print(f"\nerror in run {r['run_id']}: {r.get('error', '')[:150]}")
    print(f"   input: {r['input'][:100]}")
    print(f"   last nodes: {r['nodes'][-3:]}")
