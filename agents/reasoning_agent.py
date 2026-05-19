from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState

llm = ChatOllama(model="llama3.2", temperature=0)

SYSTEM_PROMPT = """You are a helpful banking assistant. 
Answer the user's question using only the context provided.
At the end of your answer, output a confidence score between 0.0 and 1.0 on a new line in this exact format:
CONFIDENCE: 0.85"""


def reasoning_agent(state: AgentState) -> AgentState:
    query = state["messages"][-1].content
    context = state["retrieved_context"]

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ]

    response = llm.invoke(messages)
    full_response = response.content

    confidence = 0.5
    for line in full_response.splitlines():
        if line.startswith("CONFIDENCE:"):
            try:
                confidence = float(line.split(":")[1].strip())
            except ValueError:
                pass

    state["messages"].append(response)
    state["confidence_score"] = confidence
    state["current_step"] = "reasoning"
    state["audit_log"].append(f"Reasoning agent responded with confidence: {confidence}")

    return state
