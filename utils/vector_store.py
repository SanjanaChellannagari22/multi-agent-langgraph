from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

SAMPLE_DOCUMENTS = [
    "The customer must provide two forms of ID to open a bank account.",
    "Fraud detection systems flag transactions above $10,000 for review.",
    "Loan applications require a credit score of at least 650.",
    "Interest rates for savings accounts are updated every quarter.",
    "Wire transfers initiated after 4pm are processed the next business day.",
]

def build_index(documents: list[str]):
    embeddings = model.encode(documents)
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, documents

def search(query: str, index, documents: list[str], top_k: int = 2) -> str:
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")
    _, indices = index.search(query_embedding, top_k)
    results = [documents[i] for i in indices[0] if i < len(documents)]
    return "\n".join(results)

faiss_index, doc_store = build_index(SAMPLE_DOCUMENTS)
