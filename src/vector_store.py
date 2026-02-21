"""
📦 Vector Store Module
======================
This module wraps FAISS to provide a simple interface for:
  - Storing document embeddings
  - Performing semantic similarity search
  - Getting collection statistics

🧠 KEY CONCEPT: Vector Database
A vector database stores text as numerical arrays (embeddings).
When you search, it finds the most mathematically similar vectors,
which correspond to the most semantically similar text chunks.

We use FAISS (Facebook AI Similarity Search) — one of the most popular
and efficient vector search libraries, developed by Meta AI Research.

For embeddings, we use HuggingFace's all-MiniLM-L6-v2 model which runs
100% locally — no API key needed! It's small (80MB) but effective.
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ──────────────────────────────────────────────
FAISS_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "faiss_db")


def get_embedding_function():
    """
    Returns the embedding function used to convert text → vectors.
    
    🧠 WHAT ARE EMBEDDINGS?
    An embedding is a list of numbers (e.g., 384 floats) that represents
    the "meaning" of a piece of text. Similar texts have similar numbers.
    
    Example:
      "dog"   → [0.12, -0.34, 0.56, ...]
      "puppy" → [0.13, -0.33, 0.55, ...]  ← very similar numbers!
      "car"   → [-0.87, 0.21, -0.45, ...]  ← very different numbers

    We use "all-MiniLM-L6-v2" — a small, fast model that runs LOCALLY.
    No API key needed! It downloads once (~80MB) and runs on your machine.
    """
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store():
    """
    Loads the FAISS vector store from disk if it exists.
    
    🧠 WHAT HAPPENS HERE:
    1. FAISS stores vectors in an efficient index structure
    2. When you search, it uses optimized algorithms to quickly
       find the nearest vectors without checking every single one
    3. The index is saved to disk so it persists between runs
    
    Returns None if no index exists yet (need to ingest documents first).
    """
    if os.path.exists(FAISS_DB_PATH):
        embedding_function = get_embedding_function()
        vector_store = FAISS.load_local(
            FAISS_DB_PATH,
            embedding_function,
            allow_dangerous_deserialization=True,
        )
        return vector_store
    return None


def create_vector_store(documents):
    """
    Create a NEW FAISS vector store from a list of documents.
    
    🧠 WHAT HAPPENS:
    1. Each document's text is processed by the local embedding model
    2. The model returns a vector (list of 384 floats) for each chunk
    3. FAISS builds an index from all these vectors
    4. The index is saved to disk for future use
    """
    embedding_function = get_embedding_function()
    vector_store = FAISS.from_documents(documents, embedding_function)
    vector_store.save_local(FAISS_DB_PATH)
    return vector_store


def add_to_vector_store(documents):
    """Add documents to an existing FAISS index, or create a new one."""
    existing_store = get_vector_store()
    
    if existing_store is not None:
        embedding_function = get_embedding_function()
        new_store = FAISS.from_documents(documents, embedding_function)
        existing_store.merge_from(new_store)
        existing_store.save_local(FAISS_DB_PATH)
        return existing_store
    else:
        return create_vector_store(documents)


def get_collection_stats():
    """Returns statistics about what's stored in the vector database."""
    try:
        store = get_vector_store()
        if store is not None:
            count = store.index.ntotal
            return {
                "total_chunks": count,
                "index_type": "FAISS (Flat L2)",
                "db_path": FAISS_DB_PATH,
                "status": "ready" if count > 0 else "empty — run ingestion first!",
            }
        else:
            return {
                "total_chunks": 0,
                "index_type": "FAISS (not created)",
                "db_path": FAISS_DB_PATH,
                "status": "empty — run ingestion first!",
            }
    except Exception as e:
        return {"error": str(e), "status": "not initialized"}
