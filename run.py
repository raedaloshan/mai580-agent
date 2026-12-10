"""Chat with the advisor agent. Memory is saved in memory.db (SQLite).

Commands:
  /new          start a new conversation (new thread)
  /thread <id>  switch to (or resume) a thread by id
  /state        show the saved state and how many checkpoints it has
  exit | quit   leave

Resume a conversation after a restart:  python run.py <thread_id>
"""
import sys
import uuid
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from app.graph import build_graph, run_graph


def make_config(thread_id=None):
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


def show_state(graph, config):
    values = graph.get_state(config).values
    history = list(graph.get_state_history(config))
    print("state>", {k: v for k, v in values.items() if k != "messages"})
    for m in values.get("messages", []):
        text = m.content or f"[tool calls: {[c['name'] for c in getattr(m, 'tool_calls', [])]}]"
        print(f"   {m.type:>5}: {text[:100]}")
    print(f"state> {len(values.get('messages', []))} messages, {len(history)} checkpoints")


with SqliteSaver.from_conn_string("memory.db") as saver:
    graph = build_graph(checkpointer=saver)
    config = make_config(sys.argv[1] if len(sys.argv) > 1 else None)
    print("thread:", config["configurable"]["thread_id"])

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
            show_state(graph, config)
            continue

        out = run_graph(graph, {"messages": [HumanMessage(question)]}, config)
        print("agent>", out["messages"][-1].content)
