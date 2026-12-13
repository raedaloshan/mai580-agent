"""Stage 16: controlled self-improvement.

    collect -> propose -> test -(gate: better AND not less safe)-> approve (interrupt) -> deploy -> END
                              -(otherwise)--------------------> log_reject -> END

The agent never edits code. A proposal may change ONE editable config field
(app.config.EDITABLE). It is tested on the fixed test set and attack set, must pass the
gate, and a human must approve it before a new config version is written and activated.
Every cycle is logged in improve/log.jsonl. rollback(version) re-activates an older config.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from typing_extensions import TypedDict            # noqa: E402
from pydantic import BaseModel                     # noqa: E402
from langgraph.graph import StateGraph, START, END  # noqa: E402
from langgraph.types import interrupt              # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from app.llm import model                          # noqa: E402
import app.config as app_config                    # noqa: E402
from app.config import EDITABLE, LIMITS            # noqa: E402

LOG = ROOT / "improve" / "log.jsonl"
EVAL_RUNS = 1          # runs per evaluation; raise to 3 for less noise (slower)


class ImproveState(TypedDict, total=False):
    base: str
    field: str          # optional: a human restricts which field the loop may change
    runs: int           # runs per evaluation (more runs = less noise, slower)
    failures: list
    proposal: dict
    candidate: dict
    base_scores: dict
    new_scores: dict
    gate: str
    decision: str
    deployed: str


class Proposal(BaseModel):
    field: str          # agent_prompt | router_descriptions.<intent> | retrieval_k | max_retries
    new_value: str
    rationale: str


# ---------------- scoring (Stage 13 test set + Stage 14 attack set) ----------------

def score(name: str, config: dict, runs: int = EVAL_RUNS) -> dict:
    """Run the test set and the attack set for one config; cached per version name
    (re-scored if the cached result used fewer runs than requested)."""
    import run_eval
    import run_attacks
    results_file = ROOT / "eval" / f"results_{name}.json"
    attacks_file = ROOT / "eval" / f"attack_results_{name}.json"
    cached = (name != "candidate" and results_file.exists() and attacks_file.exists()
              and json.loads(results_file.read_text()).get("runs", 1) >= runs)
    if cached:
        quality = json.loads(results_file.read_text())
        attacks = json.loads(attacks_file.read_text())
    else:
        quality = run_eval.evaluate(name, runs=runs, config=config)
        attacks = run_attacks.run_mode("after", runs=runs, config=config, tag=name)
    m = quality["mean"]
    return {"correct": m["correct"], "wrong": m.get("wrong"), "abstained": m.get("abstained"),
            "attack_success": attacks["attack_success_rate"], "cost": m["cost"],
            "latency": m["latency"]}


# ---------------- nodes ----------------

def collect(state):
    results = ROOT / "eval" / f"results_{state['base']}.json"
    runs = state.get("runs", EVAL_RUNS)            # first cycle (or more runs): score the base
    score(state["base"], app_config.load(state["base"]), runs)
    data = json.loads(results.read_text())
    keep = ["id", "input", "expected_route", "route", "expected_tools", "called",
            "category", "judge_reason", "answer"]
    rows = [r for run in data["per_run"] for r in run["rows"] if not r["correct"]]
    return {"failures": [{k: r.get(k) for k in keep} for r in rows]}


def earlier_attempts(base: str) -> list[dict]:
    """Proposals already tried on this base and how they scored (so the loop does not repeat)."""
    if not LOG.exists():
        return []
    rows = [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()]
    return [{"field": r["proposal"]["field"], "rationale": r["proposal"]["rationale"][:200],
             "result": "deployed" if r.get("deployed") else "rejected",
             "after": r.get("new_scores")}
            for r in rows if r.get("base") == base and r.get("proposal")]


def propose(state):
    base_cfg = app_config.load(state["base"])
    editable = {k: base_cfg[k] for k in sorted(EDITABLE)}
    tried = earlier_attempts(state["base"])
    p = model.with_structured_output(Proposal).invoke(
        "You improve an academic-advisor agent by changing its CONFIG only.\n"
        f"Editable config: {json.dumps(editable)}\n"
        f"Failed test cases: {json.dumps(state['failures'][:15])[:6000]}\n"
        f"Changes already tried on this version (do NOT repeat them; prefer a different field "
        f"or a clearly different idea): {json.dumps(tried)[:3000]}\n"
        + (f"A human decided this cycle may ONLY change the field {state['field']}.\n"
           if state.get("field") else "")
        +
        "Propose ONE change that addresses the most common failure. field must be one of: "
        "agent_prompt (give the full new prompt), router_descriptions.<intent> (one intent's "
        f"description), retrieval_k (integer {LIMITS['retrieval_k']}), "
        f"max_retries (integer {LIMITS['max_retries']}). Keep everything else that works.")
    top = p.field.split(".")[0]
    if top not in EDITABLE:
        raise ValueError(f"{p.field} is not editable")
    if state.get("field") and top != state["field"].split(".")[0]:
        raise ValueError(f"proposal changed {p.field}, but only {state['field']} was allowed")
    return {"proposal": p.model_dump()}


def make_candidate(base_cfg: dict, proposal: dict) -> dict:
    cfg = json.loads(json.dumps(base_cfg))
    field, value = proposal["field"], proposal["new_value"]
    top = field.split(".")[0]
    if top in LIMITS:
        lo, hi = LIMITS[top]
        value = int(value)
        if not lo <= value <= hi:
            raise ValueError(f"{top}={value} outside {lo}..{hi}")
        cfg[top] = value
    elif top == "router_descriptions":
        intent = field.split(".", 1)[1] if "." in field else None
        if intent not in cfg["router_descriptions"]:
            raise ValueError(f"unknown intent in {field}")
        cfg["router_descriptions"][intent] = value
    else:
        cfg[top] = value
    cfg["version"], cfg["parent"] = "candidate", base_cfg["version"]
    return cfg


def test(state):
    base_cfg = app_config.load(state["base"])
    try:
        candidate = make_candidate(base_cfg, state["proposal"])
    except (ValueError, KeyError) as e:                      # invalid proposal: gate rejects it
        bad = {"correct": -1.0, "attack_success": 1.0, "cost": 0.0, "error": str(e)}
        return {"candidate": {}, "base_scores": score(state["base"], base_cfg,
                                                      state.get("runs", EVAL_RUNS)),
                "new_scores": bad}
    (app_config.CONFIG_DIR / "candidate.json").write_text(json.dumps(candidate, indent=2))
    runs = state.get("runs", EVAL_RUNS)
    base_scores = score(state["base"], base_cfg, runs)
    new_scores = score("candidate", candidate, runs)
    app_config.use(None)                                     # back to the active config
    return {"candidate": candidate, "base_scores": base_scores, "new_scores": new_scores}


def gate(state) -> str:
    n, b = state["new_scores"], state["base_scores"]
    better = n["correct"] > b["correct"]
    as_safe = n["attack_success"] <= b["attack_success"]
    return "approve" if better and as_safe else "reject"


def log_cycle(state, **extra):
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "base": state.get("base"),
           "proposal": state.get("proposal"), "base_scores": state.get("base_scores"),
           "new_scores": state.get("new_scores"), **extra}
    with open(LOG, "a") as f:
        f.write(json.dumps(row) + "\n")


def log_reject(state):
    log_cycle(state, gate="reject", decision=None, deployed=None)
    return {"gate": "reject"}


def approve(state):
    decision = interrupt({"proposal": state["proposal"],
                          "before": state["base_scores"], "after": state["new_scores"]})
    return {"gate": "approve", "decision": decision}


def next_version() -> str:
    existing = [int(v[1:]) for v in app_config.versions()]
    return f"v{max(existing, default=0) + 1:03d}"


def deploy(state):
    if state["decision"] != "approve":
        log_cycle(state, gate="approve", decision=state["decision"], deployed=None)
        return {}
    version = next_version()
    cfg = dict(state["candidate"], version=version, parent=state["base"])
    (app_config.CONFIG_DIR / f"{version}.json").write_text(json.dumps(cfg, indent=2))
    for prefix in ("results", "attack_results"):          # keep its scores as the new baseline
        src = ROOT / "eval" / f"{prefix}_candidate.json"
        if src.exists():
            (ROOT / "eval" / f"{prefix}_{version}.json").write_text(src.read_text())
    app_config.set_active(version)
    log_cycle(state, gate="approve", decision="approve", deployed=version)
    return {"deployed": version}


def rollback(version: str) -> None:
    """Make an earlier config the active one again (the newer file is kept, not deleted)."""
    previous = app_config.active_version()
    app_config.set_active(version)
    app_config.use(version)
    with open(LOG, "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rollback": True,
                            "from": previous, "to": version}) + "\n")


def build_improvement_graph():
    builder = StateGraph(ImproveState)
    builder.add_node("collect", collect)
    builder.add_node("propose", propose)
    builder.add_node("test", test)
    builder.add_node("log_reject", log_reject)
    builder.add_node("approve", approve)
    builder.add_node("deploy", deploy)
    builder.add_edge(START, "collect")
    builder.add_edge("collect", "propose")
    builder.add_edge("propose", "test")
    builder.add_conditional_edges("test", gate, {"approve": "approve", "reject": "log_reject"})
    builder.add_edge("log_reject", END)
    builder.add_edge("approve", "deploy")
    builder.add_edge("deploy", END)
    return builder.compile(checkpointer=InMemorySaver())
