"""
hybrid_retrieval.py
Combines FAISS (dense/semantic) and BM25 (sparse/keyword) retrieval into
a single hybrid retriever using weighted score fusion.
"""

import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

from bm25_retrieval import build_bm25_index, simple_tokenize

PROCESSED_DIR = Path("data/processed")
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
FAISS_INDEX_FILE = PROCESSED_DIR / "faiss_index.bin"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# How much weight to give each retriever. 0.5/0.5 = equal trust.
# We'll revisit these numbers once we have the eval layer (Day 7) to
# actually measure which weighting performs best, instead of guessing.
DENSE_WEIGHT = 0.5
SPARSE_WEIGHT = 0.5


def load_everything():
    with open(CHUNKS_FILE, "r") as f:
        chunks = json.load(f)
    embeddings = np.load(EMBEDDINGS_FILE)
    faiss_index = faiss.read_index(str(FAISS_INDEX_FILE))
    bm25_index = build_bm25_index(chunks)
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return chunks, faiss_index, bm25_index, embed_model


def normalize_scores(scores):
    """Scale a list of scores to 0-1 range so different retrievers
    can be fairly combined. Avoids division by zero if all scores are equal."""
    scores = np.array(scores, dtype=float)
    min_s, max_s = scores.min(), scores.max()
    if max_s - min_s == 0:
        return np.zeros_like(scores)
    return (scores - min_s) / (max_s - min_s)


def dense_search(query, embed_model, faiss_index, chunks, top_k):
    query_vector = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = faiss_index.search(query_vector, top_k)

    # FAISS gives distances (lower = better) — flip sign so higher = better,
    # consistent with how we'll treat BM25 scores.
    raw_scores = [-d for d in distances[0]]
    return list(indices[0]), raw_scores


def sparse_search(query, bm25_index, chunks, top_k):
    tokenized_query = simple_tokenize(query)
    all_scores = bm25_index.get_scores(tokenized_query)
    top_indices = sorted(range(len(all_scores)), key=lambda i: all_scores[i], reverse=True)[:top_k]
    top_scores = [all_scores[i] for i in top_indices]
    return top_indices, top_scores


def hybrid_search(query, embed_model, faiss_index, bm25_index, chunks, top_k=5, candidate_k=10):
    """Runs both retrievers, normalizes scores, fuses them with weights,
    and returns the top_k combined results."""

    dense_indices, dense_scores = dense_search(query, embed_model, faiss_index, chunks, candidate_k)
    sparse_indices, sparse_scores = sparse_search(query, bm25_index, chunks, candidate_k)

    dense_norm = normalize_scores(dense_scores)
    sparse_norm = normalize_scores(sparse_scores)

    # Combine into a single dict: chunk_id -> fused score
    fused_scores = {}

    for idx, score in zip(dense_indices, dense_norm):
        fused_scores[idx] = fused_scores.get(idx, 0) + DENSE_WEIGHT * score

    for idx, score in zip(sparse_indices, sparse_norm):
        fused_scores[idx] = fused_scores.get(idx, 0) + SPARSE_WEIGHT * score

    # Sort by fused score, descending
    ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    results = []
    for idx, score in ranked:
        results.append({
            "chunk_id": chunks[idx]["chunk_id"],
            "text": chunks[idx]["text"],
            "fused_score": round(score, 4),
            "page": chunks[idx]["metadata"].get("page"),
        })
    return results


if __name__ == "__main__":
    chunks, faiss_index, bm25_index, embed_model = load_everything()
    print("Loaded chunks, FAISS index, BM25 index, and embedding model")

    test_query = "employee lifecycle hiring"
    print(f"\n--- Hybrid search: '{test_query}' ---")

    results = hybrid_search(test_query, embed_model, faiss_index, bm25_index, chunks, top_k=3)

    for i, r in enumerate(results):
        print(f"\n[Result {i+1}] Fused score: {r['fused_score']} (page {r['page']})")
        print(r["text"][:200])