import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# 1. Load technical manual knowledge base
with open("knowledge_base.json", "r") as f:
    docs = json.load(f)

# 2. Format documents into rich contextual strings
text_chunks = []
for doc in docs:
    chunk = (
        f"DTC Code: {doc['code']} | Title: {doc['title']} | Severity: {doc['severity']} | "
        f"System: {doc['system']} | Symptoms: {doc['symptoms']} | "
        f"Root Cause: {doc['root_cause']} | Required Repair Action: {doc['action']}"
    )
    text_chunks.append(chunk)

print(f"🔄 Chunked {len(text_chunks)} diagnostic manual entries.")

# 3. Generate dense vector embeddings using open-source SentenceTransformer
print("⚡ Generating vector embeddings via MiniLM model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(text_chunks, convert_to_numpy=True)

# 4. Initialize FAISS index (IndexFlatL2 uses Euclidean vector distance)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings.astype(np.float32))

# 5. Save vector index and metadata mapping to disk
faiss.write_index(index, "dtc_vector_index.faiss")
with open("metadata_chunks.json", "w") as f:
    json.dump(text_chunks, f, indent=2)

print("✅ FAISS Vector Database built and index saved to disk (dtc_vector_index.faiss).")