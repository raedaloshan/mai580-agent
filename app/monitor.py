"""Stage 12: trace every run to eval/traces.jsonl.

Differences from the starter code (all for correct numbers in this project):
- subgraphs=True: most LLM calls happen inside subgraphs (direct_answer, workflow, planner),
  which the parent stream does not show otherwise.
- Tokens come from a usage callback, so structured-output calls (classifier, planner,
  profile extractor) are counted too. They do not appear as messages in the state.
- Messages already in the thread before this run are skipped, so earlier turns are not
  counted again when a subgraph returns the full message list.
- Per-node timings (node_timings) to find the slowest node.
- A paused run (Stage 11 approval) is logged with status "interrupted" and its payload.
"""
import json
import time
import uuid
from pathlib import Path
from langchain_core.callbacks import get_usage_metadata_callback
from langgraph.types import Command

PRICE_PER_1M = {"input": 0.40, "output": 1.60}   # gpt-4.1-mini; check your model's current price
RECURSION_LIMIT = 12


def _input_text(inputs) -> str:
    if isinstance(inputs, Command):
        return f"[resume] {inputs.resume}"
    return inputs["messages"][-1].content


def run_traced(graph, inputs, config, context, log="eval/traces.jsonl"):
    run = {"run_id": str(uuid.uuid4()), "thread_id": config["configurable"]["thread_id"],
           "user_id": getattr(context, "user_id", None), "input": _input_text(inputs),
           "nodes": [], "node_timings": [], "tool_calls": [], "events": [],
           "tokens_in": 0, "tokens_out": 0}
    seen = {m.id for m in graph.get_state(config).values.get("messages", [])}
    config = {**config, "recursion_limit": RECURSION_LIMIT}
    start = prev = time.perf_counter()
    last_in_ns = {}
    try:
        with get_usage_metadata_callback() as usage_cb:
            for ns, mode, chunk in graph.stream(inputs, config, context=context,
                                                stream_mode=["updates", "custom"], subgraphs=True):
                now = time.perf_counter()
                if mode == "custom":
                    run["events"].append(chunk)
                    continue
                path = "/".join(n.split(":")[0] for n in ns)
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        run["interrupt"] = update[0].value
                        continue
                    name = f"{path}/{node}" if path else node
                    run["nodes"].append(name)
                    run["node_timings"].append(
                        {"node": name, "s": round(now - last_in_ns.get(path, prev), 3)})
                    msgs = (update or {}).get("messages", []) if isinstance(update, dict) else []
                    for m in msgs:
                        if m.id in seen:
                            continue
                        seen.add(m.id)
                        run["tool_calls"] += [{"name": c["name"], "args": c["args"]}
                                              for c in getattr(m, "tool_calls", None) or []]
                last_in_ns[path] = prev = now
        for usage in usage_cb.usage_metadata.values():
            run["tokens_in"] += usage.get("input_tokens", 0)
            run["tokens_out"] += usage.get("output_tokens", 0)
        run["status"] = "interrupted" if "interrupt" in run else "ok"
    except Exception as e:
        run["status"], run["error"] = "error", repr(e)
    run["latency_s"] = round(time.perf_counter() - start, 2)
    run["cost_usd"] = round(run["tokens_in"] / 1e6 * PRICE_PER_1M["input"]
                            + run["tokens_out"] / 1e6 * PRICE_PER_1M["output"], 5)
    state = graph.get_state(config).values
    run["route"] = state.get("intent")
    run["complexity"] = state.get("complexity")
    run["answer"] = state["messages"][-1].content if state.get("messages") else None
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(run, default=str) + "\n")
    return run
