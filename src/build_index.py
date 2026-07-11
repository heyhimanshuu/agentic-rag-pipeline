"""
build_index.py
Loads the saved embeddings and builds a FAISS index for fast similarity search.
Also saves a mapping from FAISS index position -> chunk data, so that when
FAISS returns "closest vector at position 5", we can look up what text that was.
"""

import json
import numpy as np
import faiss
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
FAISS_INDEX_FILE = PROCESSED_DIR / "faiss_index.bin"


def load_data():
    with open(CHUNKS_FILE, "r") as f:
        chunks = json.load(f)
    embeddings = np.load(EMBEDDINGS_FILE)
    return chunks, embeddings


def build_faiss_index(embeddings):
    """
    Build a flat (brute-force) FAISS index using L2 (Euclidean) distance.
    'Flat' means it checks every vector rather than using approximation
    tricks — the right choice at our scale (dozens-hundreds of chunks).
    Approximate indexes (like IVF or HNSW) only start mattering at
    millions of vectors, where brute-force search would be too slow.
    """
    dimension = embeddings.shape[1]  # 384, from our embedding model
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def sanity_check(index, embeddings):
    """Quick check: search using the first chunk's own embedding —
    it should match itself as the top result, with distance ~0."""
    query_vector = embeddings[0:1]  # shape (1, 384), FAISS expects 2D input
    distances, indices = index.search(query_vector, k=3)

    print("\n--- Sanity Check ---")
    print(f"Searched using chunk 0's own embedding.")
    print(f"Top 3 nearest chunk indices: {indices[0]}")
    print(f"Top 3 distances: {distances[0]}")
    print("(Expect chunk 0 itself as the closest match, with distance ~0)")

if __name__ == "__main__":
    chunks, embeddings = load_data()
    print(f"Building FAISS index for {embeddings.shape[0]} vectors "
          f"of dimension {embeddings.shape[1]}...")
    index = build_faiss_index(embeddings)
    print(f"Index built. Total vectors in index: {index.ntotal}")

    sanity_check(index, embeddings)

    faiss.write_index(index, str(FAISS_INDEX_FILE))
    print(f"Saved FAISS index to {FAISS_INDEX_FILE}")