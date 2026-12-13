import operator
from dataclasses import dataclass
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # Stage 1
    analysis: str      # Stage 2: what the user is really asking
    draft: str         # Stage 2: first answer before review
    intent: str       # Stage 3: what the user is really asking
    profile: dict      # Stage 7: long-term facts about the student, loaded from the store
    retrieved_docs: list[dict]   # Stage 8: policy passages found by retrieval
    plan: list[str]                                              # Stage 9: steps still to do
    past_steps: Annotated[list[tuple[str, str]], operator.add]   # Stage 9: (step, result) pairs done
    complexity: str    # Stage 10: simple / predictable / complex
    safety_status: str  # Stage 14: ok / blocked / tool_denied
    evaluation_score: float   # Stage 15: 1.0 supported, 0.0 not
    critique: list[str]       # Stage 15: unsupported claims found by the validator
    retry_count: int          # Stage 15: reset to 0 at the start of each request
    evidence: list[str]       # Stage 15: planner step results, used as evidence
    # later stages add fields here — never create a second state class


@dataclass
class Context:
    user_id: str            # Stage 7: set by the app after login, never by the model
    role: str = "student"   # Stage 14: decides which tools are allowed (least privilege by default)
