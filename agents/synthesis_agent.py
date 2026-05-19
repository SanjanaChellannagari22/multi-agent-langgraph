from state import AgentState


def synthesis_agent(state: AgentState) -> AgentState:
    messages = state["messages"]
    last_response = messages[-1].content if messages else "No response generated."

    if state["confidence_score"] < 0.7:
        final_answer = (
            "I was unable to find a confident answer to your question. "
            "Please contact a banking representative for assistance."
        )
        state["status"] = "fallback"
    else:
        final_answer = last_response.split("CONFIDENCE:")[0].strip()
        state["status"] = "complete"

    state["current_step"] = "synthesis"
    state["audit_log"].append(f"Synthesis agent produced final answer. Status: {state['status']}")
    state["messages"].append({"role": "assistant", "content": final_answer})

    return state
