import requests

BASE_URL = "http://127.0.0.1:8000"

test_queries = [
    "What is the minimum credit score for a loan?",
    "How are wire transfers handled after 4pm?",
    "What documents are needed to open a bank account?",
]

def run_test(query: str):
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print('='*60)

    response = requests.post(
        f"{BASE_URL}/query",
        json={"query": query, "thread_id": "test-session"},
    )

    if response.status_code == 200:
        data = response.json()
        print(f"ANSWER:     {data['answer']}")
        print(f"STATUS:     {data['status']}")
        print(f"CONFIDENCE: {data['confidence']}")
        print(f"AUDIT LOG:")
        for log in data["audit_log"]:
            print(f"  → {log}")
    else:
        print(f"ERROR: {response.status_code} - {response.text}")

if __name__ == "__main__":
    print("Starting Multi-Agent LangGraph System Tests...")
    for query in test_queries:
        run_test(query)
    print(f"\n{'='*60}")
    print("All tests complete!")
