"""Chat with the advisor agent.

Short-term memory (conversations) is saved in memory.db (SQLite).
Long-term memory (student profiles) is kept in an in-memory store.

Commands:
  /new          start a new conversation (new thread), same student
  /thread <id>  switch to (or resume) a thread by id
  /state        show the saved state of this thread and the student's profile
  /forget       delete this student's long-term profile
  exit | quit   leave

Write actions (e.g. register_course) pause for approval: approve / reject / edit.
A pending approval survives a restart: run  python run.py <thread_id>  to answer it.

Resume a conversation after a restart:  python run.py <thread_id>
"""
import sys
import uuid
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from app.graph import build_graph
from app.monitor import run_traced
from app.state import Context


def make_config(thread_id=None):
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


def show_state(graph, config, ns):
    values = graph.get_state(config).values
    history = list(graph.get_state_history(config))
    print("state>", {k: v for k, v in values.items() if k != "messages"})
    for m in values.get("messages", []):
        text = m.content or f"[tool calls: {[c['name'] for c in getattr(m, 'tool_calls', [])]}]"
        print(f"   {m.type:>5}: {text[:100]}")
    print(f"state> {len(values.get('messages', []))} messages, {len(history)} checkpoints")
    item = graph.store.get(ns, "profile")
    print("profile>", item.value if item else "(empty)")


def pending_interrupts(graph, config):
    """Interrupts waiting on this thread (also those raised inside subgraphs)."""
    snap = graph.get_state(config, subgraphs=True)
    found = list(getattr(snap, "interrupts", ()))
    for task in snap.tasks:
        found += list(task.interrupts)
    return found


def ask_decision(request):
    """Show the paused tool calls and ask the advisor what to do."""
    print("APPROVAL NEEDED:", request["question"])
    for c in request["tool_calls"]:
        print(f"   {c['name']}({c['args']})")
    while True:
        answer = input("approve / reject / edit? ").strip().lower()
        if answer == "approve":
            return {"action": "approve"}
        if answer == "reject":
            return {"action": "reject", "reason": input("reason> ").strip()}
        if answer == "edit":
            calls = []
            for c in request["tool_calls"]:
                args = dict(c["args"])
                for key, value in args.items():
                    new = input(f"   {c['name']}.{key} [{value}] (Enter to keep)> ").strip()
                    if new:
                        args[key] = new
                calls.append({"name": c["name"], "args": args, "id": c["id"], "type": "tool_call"})
            return {"action": "edit", "tool_calls": calls}
        print("please type approve, reject or edit")


def handle_interrupts(graph, run, config, context):
    """Stage 11: while the run is paused, ask for a decision and resume the same thread.
    Stage 12: every resume is traced too."""
    while run.get("interrupt"):
        decision = ask_decision(run["interrupt"])
        run = run_traced(graph, Command(resume=decision), config, context)
    return run


def show_answer(run):
    if run["status"] == "error":
        print("agent> Sorry, something went wrong:", run["error"][:200])
    else:
        print("agent>", run["answer"])
    print(f"   [{run.get('complexity')}/{run.get('route')} | {run['latency_s']}s | "
          f"{run['tokens_in'] + run['tokens_out']} tokens | ${run['cost_usd']}]")


with SqliteSaver.from_conn_string("memory.db") as saver:
    graph = build_graph(checkpointer=saver)

    user_id = ""
    while not user_id:
        user_id = input("user id> ").strip()
    context = Context(user_id=user_id)          # set by the app, never by the model
    ns = ("students", user_id)

    config = make_config(sys.argv[1] if len(sys.argv) > 1 else None)
    print("thread:", config["configurable"]["thread_id"])

    pending = pending_interrupts(graph, config)          # e.g. after a restart
    if pending:
        print("This thread has a pending approval.")
        run = handle_interrupts(graph, {"interrupt": pending[0].value}, config, context)
        show_answer(run)

    while True:
        question = input("you> ").strip()
        if not question:
            continue
        if question in {"exit", "quit"}:
            break
        if question == "/new":
            config = make_config()
            print("new thread:", config["configurable"]["thread_id"])
            continue
        if question.startswith("/thread "):
            config = make_config(question.split(maxsplit=1)[1])
            print("thread:", config["configurable"]["thread_id"])
            continue
        if question == "/state":
            show_state(graph, config, ns)
            continue
        if question == "/forget":
            graph.store.delete(ns, "profile")
            print(f"profile for {user_id} deleted")
            continue

        run = run_traced(graph, {"messages": [HumanMessage(question)]}, config, context)
        run = handle_interrupts(graph, run, config, context)
        show_answer(run)
