from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.config import get_stream_writer
from app.llm import model


class Plan(BaseModel):
    steps: list[str] = Field(description="Ordered, concrete steps. Each step is one sub-task.")


class Decision(BaseModel):
    done: bool
    final_answer: str | None = None
    remaining_steps: list[str] = []


planner_llm = model.with_structured_output(Plan)
replanner_llm = model.with_structured_output(Decision)


def planner(state):
    plan = planner_llm.invoke([SystemMessage(
        "Break the request into at most 6 steps. Each step must be answerable with one or two "
        "tool calls: prefer list_eligible_courses (what the student can take) and get_timetable "
        "(what is offered in a semester) over looking up courses one by one.")]
                              + state["messages"])
    return {"plan": plan.steps}


def make_executor(react_graph):
    def executor(state):
        step = state["plan"][0]
        # The step alone loses context (e.g. which courses the student completed),
        # so the agent also sees the original request and the results so far.
        done = "\n".join(f"- {s}: {r}" for s, r in state.get("past_steps", [])) or "none yet"
        task = (f"Original request: {state['messages'][-1].content}\n"
                f"Results of earlier steps:\n{done}\n\n"
                f"Do only this step now: {step}")
        out = react_graph.invoke({"messages": [HumanMessage(task)],
                                  "profile": state.get("profile", {})})
        return {"past_steps": [(step, out["messages"][-1].content)]}
    return executor


def replanner(state):
    d = replanner_llm.invoke([SystemMessage(
        f"Original request: {state['messages'][-1].content}\n"
        f"Plan: {state['plan']}\nCompleted: {state['past_steps']}\n"
        "If the request is fully answered, set done=true and write final_answer. "
        "Otherwise list ONLY the remaining steps.")])
    if not d.done and d.remaining_steps:
        get_stream_writer()({"event": "replan", "remaining": len(d.remaining_steps)})   # Stage 12
    if d.done or not d.remaining_steps:
        answer = d.final_answer or "\n\n".join(r for _, r in state["past_steps"])
        return {"plan": [], "messages": [AIMessage(answer)]}
    return {"plan": d.remaining_steps}


def should_continue(state) -> str:
    return "executor" if state["plan"] else "__end__"
