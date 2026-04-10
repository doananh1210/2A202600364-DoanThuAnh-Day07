# retrieval_test.py
import os
import sys
import pickle
import faiss
import numpy as np

# thêm src vào path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = os.path.join(base_dir, "src")
sys.path.append(src_path)

from embeddings import LocalEmbedder
from benchmark_queries import queries, gold_answers

# =========================
# CONFIG PATHS
# =========================

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

faiss_index_path = os.path.join(
    base_dir,
    "rag_project",
    "chunked_output",
    "faiss_index.index"
)

metadata_path = os.path.join(
    base_dir,
    "rag_project",
    "chunked_output",
    "chunk_metadata.pkl"
)


# =========================
# LOAD INDEX + METADATA
# =========================

print("Loading FAISS index...")
index = faiss.read_index(faiss_index_path)

print("Loading metadata...")
with open(metadata_path, "rb") as f:
    chunks = pickle.load(f)

print(f"Loaded {len(chunks)} chunk metadata records.")


# =========================
# LOAD EMBEDDER
# =========================

print("Loading embedding model...")
embedder = LocalEmbedder()


# =========================
# TEST BENCHMARK QUERIES
# =========================

top_k = 3
relevant_count = 0

print("\n========== RETRIEVAL TEST ==========\n")

for q_num, query in enumerate(queries, start=1):
    print(f"\nQuery {q_num}: {query}")
    print(f"Gold Answer: {gold_answers[query]}")

    # Embed query
    query_vector = embedder(query)
    query_vector = np.array([query_vector]).astype("float32")

    # Ensure the extract_car_model function is defined before usage
    def extract_car_model(query: str):
        query = query.upper()

        if "VF3" in query:
            return "VINFAST VF3"
        elif "VF5" in query:
            return "VINFAST VF5"
        elif "VF6" in query:
            return "VINFAST VF6"
        elif "VF7" in query:
            return "VINFAST VF7"
        elif "VF8" in query:
            return "VINFAST VF8"
        elif "VF9" in query:
            return "VINFAST VF9"

        return None

    car_model = extract_car_model(query)

    # Lọc chunk + index
    filtered_metadata = []
    filtered_vectors = []
    
    for orig_idx, chunk in enumerate(chunks):
        # Lấy car_model của chunk. Nếu query có đề cập xe, chỉ giữ lại chunk của xe đó.
        chunk_car_model = chunk.get("car_model")
        if car_model and chunk_car_model != car_model:
            continue
            
        filtered_metadata.append(chunk)
        # Lấy vector tương ứng từ id ban đầu của FAISS
        vector = index.reconstruct(orig_idx)
        filtered_vectors.append(vector)

    print(f"Loaded {len(filtered_metadata)} relevant chunk metadata records.")

    if not filtered_metadata:
        print("\n❌ No relevant chunks found for the specified car model.")
        print("\n" + "=" * 60)
        continue

    # Create temporary FAISS index for filtered data
    filtered_vectors = np.array(filtered_vectors).astype("float32")
    temp_index = faiss.IndexFlatL2(filtered_vectors.shape[1])
    temp_index.add(filtered_vectors)

    # Determine how many results to fetch (in case we have fewer than top_k chunks)
    k = min(top_k, len(filtered_metadata))
    distances, indices = temp_index.search(query_vector, k)

    found_relevant = False
    print("\nTop Retrieved Chunks:")

    for rank, idx in enumerate(indices[0], start=1):
        if idx == -1:
            continue
            
        chunk = filtered_metadata[idx]

        print(f"\nTop {rank}:")
        print(f"Score: {distances[0][rank-1]:.4f}")
        print(f"Source: {chunk['source']}")
        print(f"Car Model: {chunk['car_model']}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Text: {chunk['text']}")

        # Check if gold answer appears in chunk text
        if gold_answers[query].lower() in chunk["text"].lower():
            found_relevant = True

    if found_relevant:
        relevant_count += 1
        print("\n✅ Relevant chunk found in Top-3")
    else:
        print("\n❌ Relevant chunk NOT found in Top-3")

    print("\n" + "=" * 60)


# =========================
# FINAL RESULT
# =========================

print("\n========== FINAL RESULT ==========")
print(f"Relevant in Top-3: {relevant_count} / {len(queries)}")
print("Retrieval test complete!")