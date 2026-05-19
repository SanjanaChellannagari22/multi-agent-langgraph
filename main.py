from fastapi import FastAPI
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

from state import AgentState
from agents.retrieval_agent import retrieval_agent
from agents.reasoning_agent import reasoning_agent
from agents.synthesis_agent import synthesis_agent
from agents.supervisor import supervisor

app = FastAPI()


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("retrieval", retrieval_agent)
    builder.add_node("reasoning", reasoning_agent)
    builder.add_node("synthesis", synthesis_agent)

    builder.set_entry_point("retrieval")

    builder.add_conditional_edges("retrieval", supervisor)
    builder.add_conditional_edges("reasoning", supervisor)
    builder.add_edge("synthesis", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()


class QueryRequest(BaseModel):
    query: str
    thread_id: str = "default"


@app.post("/query")
def run_query(request: QueryRequest):
    initial_state: AgentState = {
        "messages": [HumanMessage(content=request.query)],
        "retrieved_context": "",
        "confidence_score": 0.0,
        "current_step": "start",
        "status": "running",
        "audit_log": [],
        "iteration_count": 0,
    }

    config = {"configurable": {"thread_id": request.thread_id}}
    result = graph.invoke(initial_state, config=config)

    final_message = result["messages"][-1]
    content = final_message.content if hasattr(final_message, "content") else final_message.get("content", "")

    return {
        "answer": content,
        "status": result["status"],
        "confidence": result["confidence_score"],
        "audit_log": result["audit_log"],
    }
