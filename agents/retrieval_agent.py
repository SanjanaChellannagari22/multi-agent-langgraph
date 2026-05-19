from state import AgentState
from utils.vector_store import faiss_index, doc_store, search


def retrieval_agent(state: AgentState) -> AgentState:
    query = state["messages"][-1].content
    context = search(query, faiss_index, doc_store)

    state["retrieved_context"] = context
    state["current_step"] = "retrieval"
    state["audit_log"].append(f"Retrieval agent fetched context for query: {query}")

    return state
