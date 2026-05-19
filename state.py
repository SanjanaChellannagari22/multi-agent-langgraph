from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    retrieved_context: str
    confidence_score: float
    current_step: str
    status: str
    audit_log: list[str]
    iteration_count: int
