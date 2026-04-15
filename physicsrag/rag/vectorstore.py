"""Simple vector store using OpenAI embeddings and numpy cosine similarity."""

import json
import os
from typing import List, Dict, Optional

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

from physicsrag.rag.config import (
    STORAGE_DIR,
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE,
    TOP_K_DEFAULT,
)

load_dotenv()


class SimpleVectorStore:
    """In-memory vector store with OpenAI embeddings and disk persistence."""

    def __init__(self, storage_dir: str = STORAGE_DIR):
        self.storage_dir = storage_dir
        self.chunks: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI()
        return self._client

    def build_from_chunks(self, chunks: List[Dict]):
        """Embed all chunks and store in memory."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        print(f"Embedding {len(texts)} chunks...")
        all_embeddings = []

        for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[i:i + EMBEDDING_BATCH_SIZE]
            batch_embeddings = self._embed_batch(batch)
            all_embeddings.extend(batch_embeddings)
            print(f"  Embedded {min(i + EMBEDDING_BATCH_SIZE, len(texts))}/{len(texts)}")

        self.embeddings = np.array(all_embeddings, dtype=np.float32)
        print(f"Embedding matrix shape: {self.embeddings.shape}")

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Call OpenAI embeddings API for a batch of texts."""
        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _embed_single(self, text: str) -> np.ndarray:
        """Embed a single query text."""
        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[text],
        )
        return np.array(response.data[0].embedding, dtype=np.float32)

    def query(
        self,
        query_text: str,
        top_k: int = TOP_K_DEFAULT,
        filter_sources: Optional[List[str]] = None,
    ) -> List[Dict]:
        """Return top-k most similar chunks to the query.

        Args:
            query_text: The search query.
            top_k: Number of results to return.
            filter_sources: If provided, only return chunks from these source files.

        Returns:
            List of chunk dicts with added 'score' field, sorted by similarity.
        """
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        query_emb = self._embed_single(query_text)

        # Cosine similarity (OpenAI embeddings are already normalized)
        scores = np.dot(self.embeddings, query_emb)

        # Apply source filter
        if filter_sources:
            for i, chunk in enumerate(self.chunks):
                if chunk["metadata"]["source"] not in filter_sources:
                    scores[i] = -1.0

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(scores[idx])
            results.append(chunk)

        return results

    def save(self):
        """Persist chunks and embeddings to disk."""
        os.makedirs(self.storage_dir, exist_ok=True)

        # Save chunks
        chunks_path = os.path.join(self.storage_dir, "chunks.json")
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2)

        # Save embeddings
        if self.embeddings is not None:
            emb_path = os.path.join(self.storage_dir, "embeddings.npy")
            np.save(emb_path, self.embeddings)

        # Save index metadata
        meta = {
            "num_chunks": len(self.chunks),
            "embedding_shape": list(self.embeddings.shape) if self.embeddings is not None else None,
            "sources": list(set(c["metadata"]["source"] for c in self.chunks)),
        }
        meta_path = os.path.join(self.storage_dir, "index_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"Saved {len(self.chunks)} chunks to {self.storage_dir}/")

    def load(self):
        """Load chunks and embeddings from disk."""
        chunks_path = os.path.join(self.storage_dir, "chunks.json")
        emb_path = os.path.join(self.storage_dir, "embeddings.npy")

        if not os.path.exists(chunks_path):
            raise FileNotFoundError(
                f"No vector store found at {self.storage_dir}/. Run ingest_docs.py first."
            )

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        if os.path.exists(emb_path):
            self.embeddings = np.load(emb_path)

        print(f"Loaded {len(self.chunks)} chunks from {self.storage_dir}/")
