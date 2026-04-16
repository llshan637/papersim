#!/usr/bin/env python3
"""One-time document ingestion: parse all docs, chunk, embed, and persist.

Usage:
    python ingest_docs.py
"""

import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.config import DOCS_DIR, PARSED_DIR, STORAGE_DIR
from rag.ingest import ingest_all
from rag.vectorstore import SimpleVectorStore


def main():
    # Ensure output directories exist
    os.makedirs(PARSED_DIR, exist_ok=True)
    os.makedirs(STORAGE_DIR, exist_ok=True)

    print(f"=== PhysicsRAG Document Ingestion ===\n")
    print(f"Documents directory: {DOCS_DIR}")
    print(f"Parsed output: {PARSED_DIR}")
    print(f"Vector store: {STORAGE_DIR}\n")

    # Step 1: Parse and chunk all documents
    print("Step 1: Parsing and chunking documents...")
    chunks = ingest_all(DOCS_DIR)

    if not chunks:
        print("ERROR: No chunks produced. Check that docs/ contains PDF or TXT files.")
        return

    # Step 2: Embed and persist
    print("\nStep 2: Embedding chunks...")
    store = SimpleVectorStore(STORAGE_DIR)
    store.build_from_chunks(chunks)
    store.save()

    print(f"\n=== Ingestion Complete ===")
    print(f"  Chunks: {len(chunks)}")
    print(f"  Storage: {STORAGE_DIR}/")
    print(f"\nYou can now run: python rag_query.py design \"2D Ising model\"")


if __name__ == "__main__":
    main()
