"""
Stores embedded chunks and retrieves the most similar ones given a query vector.
 
I use Chroma for now because:
- Zero infrastructure: runs in-process or as a local file-backed DB
- Dead simple API: add() and query() cover everything I need
- Easy to swap out: I hide Chroma behind a clean interface so switching to pgvector later is a one-file change
 
How Chroma works (the mental model):
  - A "collection" is like a table. Each row has: id, embedding, text, metadata.
  - add()   → insert rows
  - query() → give me the k rows whose embeddings are closest to this vector
  - "Closest" = highest cosine similarity (Chroma's default distance metric)
 
The pgvector path is roughed in as comments — I'll build that in a later
session when I want real PostgreSQL-backed persistence.
"""
import os
from dataclasses import dataclass, field
 
import chromadb
from chromadb.config import Settings
 
from app.services.embedder import EmbeddedChunk
 
 
# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """
    A chunk returned by a similarity search.
    Adds a distance score to the original chunk data.
    """
    text: str
    metadata: dict
    chunk_id: str                   
    distance: float                 # lower = more similar (Chroma uses L2 by default)
    relevance_score: float          # 1 - distance, normalised to [0, 1] for readability


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------

class VectorScore:
    """
    Thin wrapper around a Chroma collection.
 
    One VectorStore instance = one Chroma collection = one document namespace.
    For now I use a single collection for all documents. Later I might
    want per-document collections or a metadata filter on source filename.
 
    Usage:
        store = VectorStore()                          # in-memory (dev/test)
        store = VectorStore(persist_dir="./chroma_db") # file-backed (persists across restarts)
 
        store.add(embedded_chunks)
        results = store.query(query_vector, k=4)
    """

    DEFAULT_COLLECTION_NAME = "research_docs"

    def __init__(self, persist_dir: str | None = None, collection_name: str | None = None,):
        """
        Args:
            persist_dir:path to store Chroma data on disk. None -> in-memory (data lost on restart, fine for testing).
            collection_name: override the collection name. Useful in tests to get a fully isolated store per test case.
        """
        if persist_dir:
            os.makedirs(persist_dir, exist_ok=True)
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.EmphericalClient()

        name = collection_name or self.DEFAULT_COLLECTION_NAME
        # get_or_create: safe to call on startup even if collection already exists
        self._collection = self._client.get_or_create_collection(
            name=name,
            # cosine distance is more reliable than L2 for text similarity
            metadata={"hnsw:space": "cosine"}
        )

    # ---------------------------------------------------------------------------
    # Write path
    # ---------------------------------------------------------------------------

    def add(self, embedded_chunks: list[EmbeddedChunk]) -> int:
         """
        Insert embedded chunks into the collection.
 
        Chroma's add() takes parallel lists — ids, embeddings, documents, metadatas.
        I skip already-stored chunks (upsert behaviour via chunk_id deduplication).
 
        Args:
            embedded_chunks: output of Embedder.embed_chunks()
 
        Returns:
            number of chunks actually added
        """
         if not embedded_chunks:
             return 0
         
         # Check which IDs already exist to avoid duplicate inserts
         existing_ids = set(self._collection.get(ids=[ec.chunk_id for ec in embedded_chunks]))["ids"]

         new_chunks = [ec for ec in embedded_chunks if not ec.chunk_id in existing_ids]

         if not new_chunks:
             return 0
         
         self._collection.add(
             ids=[ec for ec in new_chunks],
             embedding=[ec.embdedding for ec in new_chunks],
             documents=[ec.text for ec in new_chunks],
             metadatas=[ec.metadata for ec in new_chunks]
         )
         return len(new_chunks)
    
    # ---------------------------------------------------------------------------
    # Read path
    # ---------------------------------------------------------------------------

    def query(self, query_vector: list[float], k: int = 4, filter_source: str | None = None) -> list[RetrievedChunk]:
        """
        Find the k most similar chunks to a query vector.
 
        Args:
            query_vector:   embedding of the user's question (from Embedder.embed_query)
            k:              number of results to return. 3-5 is the sweet spot:
                            too few - LLM lacks context; too many → context bloat
            filter_source:  optional filename to restrict search to one document.
                            e.g. filter_source="attention.pdf"
 
        Returns:
            list of RetrievedChunk, sorted by similarity (most similar first)
        """
        if self._collection.count() == 0:
            return []
        
        where = {"source": filter_source} if filter_source else None

        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, self._collection.count()),          # can't request more than exists
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []

        # Chroma returns nested lists (one per query — I only send one)
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        ids       = results["ids"][0]

        for doc, meta, dist, cid in zip(documents, metadatas, distances, ids):
            chunks.append(RetrievedChunk(
                text=doc,
                metadata=meta,
                chunk_id=cid,
                distance=dist,
                # cosine distance is in [0, 2]; convert to a [0, 1] similarity
                relevance_score=round(1 - (dist / 2), 4),
            ))
            
        return chunks
    
    # ---------------------------------------------------------------------------
    # Utility
    # ---------------------------------------------------------------------------

    def count(self) -> int:
        """Total number of chunks stored."""
        return self._collection.count()
    
    def list_sources(self) -> list[str]:
        """
        Return unique source filenames stored in the collection.
        Useful for the API to report what documents have been ingested.
        """
        if self._collection.count() == 0:
            return []
        
        result = self._collection.get(include=["metadatas"])
        sources = {m.get("source", "unknown") for m in result["metadatas"]}

        return sorted(sources)
    
    def delete_source(self, filename: str) -> int:
        """
        Remove all chunks from a specific document.
        Useful when re-uploading an updated version of a PDF.
 
        Returns number of chunks deleted.
        """
        result = self._collection.get(where={"source":filename}, include=["metadatas"],)

        ids_to_delete = result["ids"]

        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
        
        return len(ids_to_delete)
