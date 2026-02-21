"""
📥 Document Ingestion Module
=============================
This module handles the first step of RAG: getting documents INTO the vector database.

The pipeline is:
  1. LOAD    — Read PDF and text files from the documents/ folder
  2. SPLIT   — Break long documents into smaller chunks
  3. EMBED   — Convert each chunk into a numerical vector
  4. STORE   — Save the vectors in FAISS

🧠 KEY CONCEPT: Why do we chunk documents?
LLMs have a limited context window (e.g., 4K-128K tokens). We can't feed
an entire book. Instead, we split it into small pieces and only retrieve
the RELEVANT pieces for each question. This is the "R" in RAG!
"""

import os
import glob
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.vector_store import add_to_vector_store

# ── Configuration ──────────────────────────────────────────────
DOCUMENTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "documents")
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # overlap between chunks to preserve context


def load_documents():
    """
    Load all documents from the documents/ directory.
    
    Supports:
      - .txt files (plain text)
      - .pdf files (extracts text from each page)
    
    🧠 WHAT HAPPENS: Each file becomes a LangChain "Document" object
    containing the text content and metadata (filename, page number, etc.)
    """
    documents = []
    
    # Load text files
    txt_files = glob.glob(os.path.join(DOCUMENTS_DIR, "*.txt"))
    for filepath in txt_files:
        print(f"  📄 Loading text file: {os.path.basename(filepath)}")
        loader = TextLoader(filepath, encoding="utf-8")
        documents.extend(loader.load())
    
    # Load PDF files
    pdf_files = glob.glob(os.path.join(DOCUMENTS_DIR, "*.pdf"))
    for filepath in pdf_files:
        print(f"  📕 Loading PDF file: {os.path.basename(filepath)}")
        loader = PyPDFLoader(filepath)
        documents.extend(loader.load())
    
    print(f"\n  ✅ Loaded {len(documents)} document(s) total")
    return documents


def split_documents(documents):
    """
    Split documents into smaller chunks.
    
    🧠 WHY OVERLAP?
    If we split "The cat sat on the mat" into ["The cat sat", "on the mat"],
    we lose the connection. With overlap, we get ["The cat sat on", "sat on the mat"],
    preserving context across chunk boundaries.
    
    The RecursiveCharacterTextSplitter tries to split on natural boundaries:
      1. First tries splitting on paragraphs (\\n\\n)
      2. Then on sentences (\\n)
      3. Then on words (spaces)
      4. Finally on characters
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"  🔪 Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def ingest_documents():
    """
    Full ingestion pipeline: Load → Split → Embed → Store.
    
    🧠 THE FULL PICTURE:
    
    ┌─────────┐     ┌─────────┐     ┌──────────┐     ┌──────────┐
    │  Files   │ ──> │  Chunks │ ──> │ Vectors  │ ──> │  FAISS   │
    │ PDF/TXT  │     │ 500char │     │ [0.1,...] │     │  Index   │
    └─────────┘     └─────────┘     └──────────┘     └──────────┘
    """
    print("\n🚀 Starting document ingestion pipeline...\n")
    
    # Step 1: Load
    print("Step 1/3: Loading documents...")
    documents = load_documents()
    
    if not documents:
        print("  ❌ No documents found in documents/ folder!")
        print(f"  📁 Add .txt or .pdf files to: {DOCUMENTS_DIR}")
        return {"status": "error", "message": "No documents found"}
    
    # Step 2: Split
    print("\nStep 2/3: Splitting into chunks...")
    chunks = split_documents(documents)
    
    # Step 3: Embed & Store
    print("\nStep 3/3: Generating embeddings and storing in FAISS...")
    add_to_vector_store(chunks)
    
    result = {
        "status": "success",
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
    }
    
    print(f"\n✅ Ingestion complete!")
    print(f"   Documents loaded: {result['documents_loaded']}")
    print(f"   Chunks stored:    {result['chunks_created']}")
    
    return result


# ── Run directly to test ───────────────────────────────────────
if __name__ == "__main__":
    ingest_documents()
