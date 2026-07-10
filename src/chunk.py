"""
chunk.py
Splits loaded documents into overlapping chunks suitable for embedding.
Uses RecursiveCharacterTextSplitter, which respects paragraph and sentence
boundaries before falling back to a hard character cut.
"""

import json
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from ingest import load_documents  # reuses Day 2 Task 2 script

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Chunking config — kept as plain variables here for now,
# we'll move these into configs/ later once we start tuning them.
CHUNK_SIZE = 500       # target characters per chunk
CHUNK_OVERLAP = 50     # characters shared between consecutive chunks


def chunk_documents(docs):
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # tries these in order
    )
    chunks = splitter.split_documents(docs)
    return chunks


def save_chunks(chunks, filename="chunks.json"):
    """Save chunks to disk as JSON so later steps (embedding) can load them
    without re-running ingestion + chunking every time."""
    output_path = PROCESSED_DIR / filename

    data = [
        {
            "chunk_id": i,
            "text": chunk.page_content,
            "metadata": chunk.metadata,
        }
        for i, chunk in enumerate(chunks)
    ]

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved {len(chunks)} chunks to {output_path}")


def inspect_chunks(chunks):
    """Print stats to sanity-check the chunking before moving on."""
    print("\n--- Chunk Stats ---")
    print(f"Total chunks created: {len(chunks)}")

    lengths = [len(c.page_content) for c in chunks]
    print(f"Average chunk length: {sum(lengths) // len(lengths)} chars")
    print(f"Shortest chunk: {min(lengths)} chars")
    print(f"Longest chunk: {max(lengths)} chars")

    print("\n--- Sample: First 2 chunks ---")
    for i, chunk in enumerate(chunks[:2]):
        print(f"\n[Chunk {i}] (page {chunk.metadata.get('page')}):")
        print(chunk.page_content)
        print("-" * 40)


if __name__ == "__main__":
    documents = load_documents()
    if documents:
        chunks = chunk_documents(documents)
        inspect_chunks(chunks)
        save_chunks(chunks)