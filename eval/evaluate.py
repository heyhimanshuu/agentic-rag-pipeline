"""
evaluate.py
Runs our evaluation dataset through hybrid retrieval and calculates
Hit Rate and MRR (Mean Reciprocal Rank) — the two core metrics that
prove retrieval quality, rather than just eyeballing results.
"""

import json
import sys
from pathlib import Path

# Allow importing from src/ since this script lives in eval/
sys.path.append(str(Path(__file__).parent.parent / "src"))

from hybrid_retrieval import load_everything, hybrid_search

EVAL_DATASET_FILE = Path(__file__).parent / "eval_dataset.json"

TOP_K = 3  # how many chunks we retrieve per query, for evaluation purposes


def load_eval_dataset():
    with open(EVAL_DATASET_FILE, "r") as f:
        return json.load(f)


def evaluate_retrieval(eval_data, embed_model, faiss_index, bm25_index, chunks):
    """For each test question, run hybrid search and check whether the
    expected chunk appears in the results, and at what rank."""

    hits = 0
    reciprocal_ranks = []
    detailed_results = []

    for item in eval_data:
        question = item["question"]
        expected_id = item["expected_chunk_id"]

        results = hybrid_search(
            question, embed_model, faiss_index, bm25_index, chunks, top_k=TOP_K
        )
        retrieved_ids = [r["chunk_id"] for r in results]

        if expected_id in retrieved_ids:
            hits += 1
            rank = retrieved_ids.index(expected_id) + 1  # 1-indexed rank
            reciprocal_rank = 1 / rank
        else:
            rank = None
            reciprocal_rank = 0

        reciprocal_ranks.append(reciprocal_rank)

        detailed_results.append({
            "question": question,
            "expected_chunk_id": expected_id,
            "retrieved_ids": retrieved_ids,
            "found": expected_id in retrieved_ids,
            "rank": rank,
        })

    hit_rate = hits / len(eval_data)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    return hit_rate, mrr, detailed_results


def print_report(hit_rate, mrr, detailed_results):
    print("=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    for r in detailed_results:
        status = "✓ HIT" if r["found"] else "✗ MISS"
        rank_str = f"(rank {r['rank']})" if r["found"] else ""
        print(f"\n[{status}] {rank_str} \"{r['question']}\"")
        print(f"   Expected chunk: {r['expected_chunk_id']} | Retrieved: {r['retrieved_ids']}")

    print("\n" + "=" * 60)
    print(f"HIT RATE: {hit_rate:.2%}  ({sum(r['found'] for r in detailed_results)}/{len(detailed_results)} questions found expected chunk)")
    print(f"MRR:      {mrr:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    print("Loading retrieval components...")
    chunks, faiss_index, bm25_index, embed_model = load_everything()

    eval_data = load_eval_dataset()
    print(f"Loaded {len(eval_data)} evaluation questions\n")

    hit_rate, mrr, detailed_results = evaluate_retrieval(
        eval_data, embed_model, faiss_index, bm25_index, chunks
    )

    print_report(hit_rate, mrr, detailed_results)