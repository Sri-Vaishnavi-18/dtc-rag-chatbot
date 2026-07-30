import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def retrieve_diagnostic_context(user_query, top_k=1):
    # 1. Load vector index and text metadata
    index = faiss.read_index("dtc_vector_index.faiss")
    with open("metadata_chunks.json", "r") as f:
        metadata = json.load(f)

    # 2. Embed the incoming natural language query
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    query_vector = embedder.encode([user_query], convert_to_numpy=True).astype(np.float32)

    # 3. Perform nearest-neighbor vector search in FAISS
    distances, indices = index.search(query_vector, top_k)

    retrieved_results = []
    for idx, dist in zip(indices[0], distances[0]):
        retrieved_results.append({
            "context": metadata[idx],
            "distance_score": float(dist)
        })
    return retrieved_results

if __name__ == "__main__":
    # Test queries simulating real fleet technician inquiries
    sample_queries = [
        "Vehicle engine is shaking heavily and check engine light is flashing",
        "ABS light came on and traction control disabled on left front wheel",
        "Telematics unit lost CAN bus connection and car won't crank"
    ]

    print("==========================================================================")
    print("🛠️  DTC RAG Diagnostic Troubleshooting Assistant (Vector Search Active)")
    print("==========================================================================")

    for query in sample_queries:
        print(f"\n❓ Technician Query: '{query}'")
        results = retrieve_diagnostic_context(query, top_k=1)
        best_match = results[0]
        
        print(f"🔍 Top Retrieved Match (L2 Vector Distance: {best_match['distance_score']:.4f}):")
        print(f"💡 Grounded Retrieval Context:\n   {best_match['context']}")
        print("-" * 75)