"""
ingest.py
Loads documents from data/raw/ and prints basic stats.
This is our first step before chunking — we need to see what
the raw extracted text actually looks like.
"""

import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

RAW_DATA_DIR = Path("data/raw")


def load_documents():
    """Load all PDFs from data/raw/ and return a list of LangChain Document objects."""
    all_docs = []

    pdf_files = list(RAW_DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {RAW_DATA_DIR}. Add a PDF and try again.")
        return []

    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path.name}")
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()  # returns one Document per page
        all_docs.extend(docs)

    return all_docs


def inspect_documents(docs):
    """Print basic stats so we understand the document before chunking."""
    print("\n--- Document Stats ---")
    print(f"Total pages loaded: {len(docs)}")

    total_chars = sum(len(doc.page_content) for doc in docs)
    print(f"Total characters: {total_chars}")
    print(f"Average characters per page: {total_chars // len(docs) if docs else 0}")

    print("\n--- Sample: First page content (first 500 chars) ---")
    if docs:
        print(docs[0].page_content[:500])
        print("\n--- Metadata of first page ---")
        print(docs[0].metadata)


if __name__ == "__main__":
    documents = load_documents()
    if documents:
        inspect_documents(documents)