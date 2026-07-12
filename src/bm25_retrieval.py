"""
bm25_retrieval.py
Builds a BM25 keyword-based retriever over our chunks — the "sparse"
half of hybrid retrieval. Complements FAISS's semantic (dense) search
by catching exact keyword/term matches that embeddings can miss.
"""

import json
from pathlib import Path
from rank_bm25 import BM25Okapi

PROCESSED_DIR = Path("data/processed")
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"


def load_chunks():
    with open(CHUNKS_FILE, "r") as f:
        return json.load(f)


def simple_tokenize(text):
    """BM25 works on tokenized (word-split) text, not raw strings.
    Lowercasing + splitting on whitespace is a simple but effective
    baseline tokenizer for this."""
    return text.lower().split()


def build_bm25_index(chunks):
    tokenized_corpus = [simple_tokenize(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25


def search_bm25(bm25, chunks, query, top_k=3):
    """Search the BM25 index and return the top_k most relevant chunks."""
    tokenized_query = simple_tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Get indices of top_k highest scores, sorted descending
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "chunk_id": chunks[idx]["chunk_id"],
            "text": chunks[idx]["text"],
            "score": scores[idx],
            "page": chunks[idx]["metadata"].get("page"),
        })
    return results


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks")

    bm25 = build_bm25_index(chunks)
    print("BM25 index built")

    # Test query — adjust this to something you know appears in your
    # actual HR document, for a more meaningful test
    test_query = "employee lifecycle hiring"
    print(f"\n--- Test search: '{test_query}' ---")

    results = search_bm25(bm25, chunks, test_query, top_k=3)
    for i, r in enumerate(results):
        print(f"\n[Result {i+1}] Score: {r['score']:.4f} (page {r['page']})")
        print(r["text"][:200])
        