"""
This converts chunk text into embedding vectors using OpenAI's API.
 
An embedding is a list of floats (e.g. 1536 numbers) that encodes the
*meaning* of a piece of text as a point in high-dimensional space. Two
chunks with similar meaning will have vectors that are close together —
that's what makes retrieval work. Embed the query with the same model,
then find the stored chunks whose vectors are nearest to it.
 
Model choice: text-embedding-3-small
- 1536 dimensions
- Significantly cheaper than text-embedding-ada-002 (the old default)
- Better performance on retrieval benchmarks than ada-002
 
The key engineering decisions I made here:
1. Batching: OpenAI accepts up to 2048 inputs per request. I batch to avoid per-request overhead when ingesting large documents.
2. Retry on rate limit: simple exponential backoff
3. The embedder knows nothing about Chroma or pgvector. It just takes text and returns floats. Storage is the vector_store's job.
"""

import time
import os
from dataclasses import dataclass
 
from openai import OpenAI, RateLimitError, APIError
 
from app.services.chunker import Chunk

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
@dataclass
class EmbeddedChunk:
    """
    A Chunk that has been embedded — ready to be stored in the vector DB.
    It carries both the original chunk (text + metadata) and its vector.
    """
    chunk: Chunk
    embedding: list[float]

    @property
    def text(self):
        return self.chunk.text
    
    @property
    def metadata(self):
        return self.chunk.metadata
    
    @property
    def chunk_id(self):
        return self.chunk.chunk_id
    
# ---------------------------------------------------------------------------
# Embedder class
# ---------------------------------------------------------------------------


class Embedder:
    """
    Wraps the OpenAI embeddings API with batching and retry logic.
 
    Usage:
        embedder = Embedder()                        # reads OPENAI_API_KEY from env
        embedded = embedder.embed_chunks(chunks)     # list[EmbeddedChunk]
        vector   = embedder.embed_query("What is attention mechanism?")  # list[float]
 
    The same model MUST be used for both document chunks and queries.
    Using different models breaks retrieval silently — vectors won't be
    comparable. I enforce this by having one class own both operations.
    """

    MODEL = "text-embedding-3-small"
    BATCH_SIZE = 100                    # stay well under the 2048 limit; tunable
    MAX_RETRIES = 3
    RETRY_BASE_DELAY = 1.0              # seconds; doubles on each retry

    def __init__(self, api_key: str | None = None):
        self.client = OpenAI(api_key=api_key or os.getenv("OPEN_API_KEY"))

    def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """
        Embed a list of Chunks. Handles batching internally.
 
        Args:
            chunks: output from chunker.chunk_document()
 
        Returns:
            list of EmbeddedChunk, in the same order as input
 
        Why preserve order?
        Chroma and pgvector both take parallel lists: (ids, embeddings, texts,
        metadatas). Keeping order means I can zip(chunks, embeddings) safely.
        """
        if not chunks:
            return []
        
        all_embedded: list[EmbeddedChunk] = []

        # Process in batches to avoid hitting input limits
        for batch_start in range(0, len(chunks), self.BATCH_SIZE):
            batch = chunks[batch_start : batch_start + self.BATCH_SIZE]
            texts = [c.text for c in batch]

            # Call API with retry
            vectors = self._embed_with_retry(texts)

            for chunk, vector in zip(batch, vectors):
                all_embedded.append(EmbeddedChunk(chunk=chunk, embedding=vector))

        return all_embedded
    
    def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query string for retrieval.
 
        This is called at query time, not ingest time.
        Returns a single vector (list of floats).
        """

        if not query.strip():
            raise ValueError("Query cannot be empty")
        
        vectors = self._embed_with_retry([query])
        return vectors[0]
    
    # ---------------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------------

    def _embed_with_retry(self, text: list[str]) -> list[list[float]]:
        """
        Call the OpenAI embeddings endpoint with exponential backoff.
 
        OpenAI rate limits are per-minute on tokens. When ingest a
        large PDF it may hit the limit mid-document. I retry rather than
        crash so the caller never needs to handle this.
        """
        delay = self.RETRY_BASE_DELAY

        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.embedding.create(
                    model = self.MODEL,
                    input = text,
                    # encoding_format="float" is the default — explicit for clarity
                    encoding_format = "float"
                )
                # Response data is ordered to match input order (per OpenAI docs)
                return [item.embedding for item in response.data]
            
            except RateLimitError:
                if attempt == self.MAX_RETRIES - 1:
                    raise # out of retries
                print(f"  Rate limited. Retrying in {delay}s (attempt {attempt + 1})")
                time.sleep(delay)
                delay *= 2          # exponential backoff

            except APIError as e:
                # Non-rate-limit API errors (5xx etc.) — retry with backoff
                if attempt == self.MAX_RETRIES - 1:
                    raise
                print(f"  API error: {e}. Retrying in {delay}s")
                time.sleep(delay)
                delay *= 2

        raise RuntimeError("Embedding failed after all retries")

