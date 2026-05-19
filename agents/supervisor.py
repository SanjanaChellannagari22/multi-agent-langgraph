from state import AgentState

MAX_ITERATIONS = 5


def supervisor(state: AgentState) -> str:
    if state["iteration_count"] >= MAX_ITERATIONS:
        state["status"] = "fallback"
        state["audit_log"].append("Max iterations reached. Routing to fallback.")
        return "synthesis"

    if state["current_step"] == "start":
        state["audit_log"].append("Supervisor routing to retrieval agent.")
        return "retrieval"

    if state["current_step"] == "retrieval":
        state["audit_log"].append("Supervisor routing to reasoning agent.")
        return "reasoning"

    if state["current_step"] == "reasoning":
        if state["confidence_score"] < 0.7:
            state["iteration_count"] += 1
            state["audit_log"].append(
                f"Low confidence ({state['confidence_score']}). Retrying. Iteration {state['iteration_count']}."
            )
            return "retrieval"
        state["audit_log"].append("Confidence sufficient. Routing to synthesis agent.")
        return "synthesis"

    return "synthesis"
