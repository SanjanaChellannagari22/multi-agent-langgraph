# Multi-Agent LangGraph System

A production-grade multi-agent AI system built with LangGraph, FAISS, and FastAPI. Designed to simulate an enterprise banking knowledge assistant with supervisor-worker agent orchestration.

## Architecture

```
User Query → FastAPI → Supervisor Agent
                           ↓
                    Retrieval Agent (FAISS)
                           ↓
                    Reasoning Agent (Llama 3.2)
                           ↓
                    Synthesis Agent
                           ↓
                      Final Answer
```

## Features

- **Supervisor-Worker Pattern** — supervisor routes queries to the correct worker agent based on current state
- **FAISS Vector Search** — retrieval agent uses semantic search to find relevant documents
- **Confidence Thresholds** — if confidence < 0.7, supervisor retries automatically
- **Max Iteration Guard** — graceful fallback after 5 iterations to prevent infinite loops
- **LangGraph Checkpointing** — agent state is saved and can resume if interrupted
- **Audit Logging** — every agent decision is logged for traceability
- **FastAPI Endpoint** — REST API accepts queries and returns structured responses

## Tech Stack

- Python 3.12
- LangGraph
- LangChain
- FAISS + Sentence Transformers
- Ollama (Llama 3.2) — free local LLM
- FastAPI + Uvicorn

## Setup

```bash
# Clone the repo
git clone https://github.com/SanjanaChellannagari22/multi-agent-langgraph.git
cd multi-agent-langgraph

# Create and activate virtual environment
python3 -m venv multiagent-env
source multiagent-env/bin/activate

# Install dependencies
pip install langgraph langchain langchain-community langchain-ollama
pip install faiss-cpu sentence-transformers
pip install fastapi "uvicorn[standard]"
pip install sqlalchemy python-dotenv langchain-openai langgraph-checkpoint-sqlite

# Install and start Ollama
brew install ollama
ollama serve &
ollama pull llama3.2
```

## Run

```bash
python -m uvicorn main:app --reload
```

## Test

```bash
python test_agent.py
```

## Example Response

```json
{
  "answer": "The minimum credit score required for a loan application is 650.",
  "status": "complete",
  "confidence": 1.0,
  "audit_log": [
    "Retrieval agent fetched context for query: What is the minimum credit score for a loan?",
    "Supervisor routing to reasoning agent.",
    "Reasoning agent responded with confidence: 1.0",
    "Confidence sufficient. Routing to synthesis agent.",
    "Synthesis agent produced final answer. Status: complete"
  ]
}
```

## Author

Sanjana Chellannagari — Senior AI/ML Engineer
