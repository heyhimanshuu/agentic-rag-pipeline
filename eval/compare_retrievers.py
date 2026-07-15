"""
compare_retrievers.py
Runs the same evaluation dataset through dense-only (FAISS), sparse-only
(BM25), and hybrid retrieval separately — so we can see whether hybrid
actually earns its complexity, or if a single method would've been enough.
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "src"))

from hybrid_retrieval import load_everything, dense_search, sparse_search, hybrid_search

EVAL_DATASET_FILE = Path(__file__).parent / "eval_dataset.json"
TOP_K = 3


def load_eval_dataset():
    with open(EVAL_DATASET_FILE, "r") as f:
        return json.load(f)


def score_method(eval_data, retrieve_fn):
    """retrieve_fn should be a function that takes a question and returns
    a list of retrieved chunk_ids (already sorted best-first)."""
    hits = 0
    reciprocal_ranks = []

    for item in eval_data:
        expected_id = item["expected_chunk_id"]
        retrieved_ids = retrieve_fn(item["question"])

        if expected_id in retrieved_ids:
            hits += 1
            rank = retrieved_ids.index(expected_id) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

    hit_rate = hits / len(eval_data)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    return hit_rate, mrr


if __name__ == "__main__":
    print("Loading retrieval components...")
    chunks, faiss_index, bm25_index, embed_model = load_everything()

    eval_data = load_eval_dataset()
    print(f"Loaded {len(eval_data)} evaluation questions\n")

    # --- Dense only (FAISS) ---
    def dense_only(question):
        indices, _ = dense_search(question, embed_model, faiss_index, chunks, TOP_K)
        return list(indices)

    dense_hit_rate, dense_mrr = score_method(eval_data, dense_only)

    # --- Sparse only (BM25) ---
    def sparse_only(question):
        indices, _ = sparse_search(question, bm25_index, chunks, TOP_K)
        return list(indices)

    sparse_hit_rate, sparse_mrr = score_method(eval_data, sparse_only)

    # --- Hybrid (both combined) ---
    def hybrid(question):
        results = hybrid_search(question, embed_model, faiss_index, bm25_index, chunks, top_k=TOP_K)
        return [r["chunk_id"] for r in results]

    hybrid_hit_rate, hybrid_mrr = score_method(eval_data, hybrid)

    # --- Report ---
    print("=" * 60)
    print("RETRIEVAL METHOD COMPARISON")
    print("=" * 60)
    print(f"{'Method':<15} {'Hit Rate':<12} {'MRR':<10}")
    print("-" * 60)
    print(f"{'Dense (FAISS)':<15} {dense_hit_rate:.2%}      {dense_mrr:.4f}")
    print(f"{'Sparse (BM25)':<15} {sparse_hit_rate:.2%}      {sparse_mrr:.4f}")
    print(f"{'Hybrid':<15} {hybrid_hit_rate:.2%}      {hybrid_mrr:.4f}")
    print("=" * 60)