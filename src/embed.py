"""
embed.py
Loads chunks from data/processed/chunks.json, generates embeddings using
sentence-transformers, and saves the embeddings alongside the chunk data.
"""

import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

PROCESSED_DIR = Path("data/processed")
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"

# A small, fast, well-regarded open embedding model — good default for
# local/offline RAG projects. 384-dimensional vectors, runs fine on CPU.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks():
    with open(CHUNKS_FILE, "r") as f:
        return json.load(f)


def generate_embeddings(chunks):
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} ...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    return embeddings


def save_embeddings(embeddings):
    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"Saved embeddings with shape {embeddings.shape} to {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    chunks = load_chunks()
    embeddings = generate_embeddings(chunks)
    save_embeddings(embeddings)