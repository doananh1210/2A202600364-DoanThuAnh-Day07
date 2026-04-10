# build_embeddings.py

import os
import json
import pickle
import numpy as np
import faiss

from embeddings import LocalEmbedder   # dùng file embeddings.py sẵn có của bạn


# =========================
# CONFIG
# =========================

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

json_path = os.path.join(base_dir, "rag_project", "chunked_output", "all_chunks.json")
faiss_index_path = os.path.join(base_dir, "rag_project", "chunked_output", "faiss_index.index")
metadata_path = os.path.join(base_dir, "rag_project", "chunked_output", "chunk_metadata.pkl")


# =========================
# LOAD CHUNK DATA
# =========================

with open(json_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks.")


# =========================
# LOAD EMBEDDING MODEL
# =========================

print("Loading embedding model...")
embedder = LocalEmbedder()


# =========================
# CREATE EMBEDDINGS
# =========================

texts = [chunk["text"] for chunk in chunks]

print("Generating embeddings...")
embeddings = []

for i, text in enumerate(texts, start=1):
    vector = embedder(text)
    embeddings.append(vector)

    print(f"Embedded {i}/{len(texts)}")

embeddings = np.array(embeddings).astype("float32")


# =========================
# BUILD FAISS INDEX
# =========================

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("FAISS index created.")
print("Total vectors stored:", index.ntotal)


# =========================
# SAVE FAISS INDEX
# =========================

faiss.write_index(index, faiss_index_path)

print(f"Saved FAISS index to: {faiss_index_path}")


# =========================
# SAVE METADATA
# =========================

with open(metadata_path, "wb") as f:
    pickle.dump(chunks, f)

print(f"Saved metadata to: {metadata_path}")


# =========================
# DONE
# =========================

print("\nEmbedding pipeline complete!")