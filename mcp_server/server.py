"""
🌐 MCP Server — Model Context Protocol
========================================
This module creates an MCP server that exposes your RAG tools to ANY MCP client.

🧠 KEY CONCEPT: What is MCP?
Think of MCP as "USB-C for AI" — a universal standard that lets AI apps
connect to your tools without custom integration.

Before MCP:
  Claude ──custom code──> Your Tool
  GPT   ──different code──> Your Tool
  Gemini ──yet more code──> Your Tool

With MCP:
  Claude ──MCP──┐
  GPT   ──MCP──├──> Your MCP Server ──> Your Tool
  Gemini ──MCP──┘

The MCP server has three concepts:
  1. TOOLS    — Functions the AI can call (search, ask, stats)
  2. RESOURCES — Data the AI can read (like file contents)
  3. PROMPTS   — Pre-built prompt templates

We're implementing TOOLS in this server.
"""

import sys
import os

# Add project root to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP
from src.rag_engine import RAGEngine
from src.vector_store import get_collection_stats
from src.ingest import ingest_documents
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

# ── Create the MCP Server ─────────────────────────────────────
# FastMCP is a high-level wrapper that makes it easy to create servers
mcp = FastMCP(
    "RAG Knowledge Base",
    description="A RAG-powered knowledge base that can search documents, answer questions, and provide database statistics.",
)

# Initialize the RAG engine
rag_engine = RAGEngine()


# ══════════════════════════════════════════════════════════════
#  MCP TOOLS — These are exposed to any connected MCP client
# ══════════════════════════════════════════════════════════════

@mcp.tool()
def search_knowledge_base(query: str) -> str:
    """
    Search the knowledge base for documents relevant to a query.
    Returns matching text passages with source information.
    
    Args:
        query: The search query to find relevant documents
    """
    # 🧠 This tool wraps our RAG retrieval step
    docs = rag_engine.retrieve(query)
    
    if not docs:
        return "No relevant documents found. The knowledge base may be empty — try ingesting documents first."
    
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        results.append(f"[Result {i}] (Source: {source})\n{doc.page_content}")
    
    return "\n\n---\n\n".join(results)


@mcp.tool()
def ask_question(question: str) -> str:
    """
    Ask a question and get an AI-generated answer based on the knowledge base.
    Uses RAG (Retrieval-Augmented Generation) to find relevant context
    and generate an accurate answer.
    
    Args:
        question: The question to answer using the knowledge base
    """
    # 🧠 This tool runs the FULL RAG pipeline: retrieve → augment → generate
    result = rag_engine.rag_query(question)
    
    response = f"Answer: {result['answer']}\n\n"
    response += f"Sources ({result['chunks_used']} chunks used):\n"
    for i, source in enumerate(result["sources"], 1):
        response += f"  {i}. {source['source']}\n"
    
    return response


@mcp.tool()
def get_database_stats() -> str:
    """
    Get statistics about the vector database, including the number
    of stored document chunks and the database status.
    """
    stats = get_collection_stats()
    return (
        f"Knowledge Base Statistics:\n"
        f"  Index type: {stats.get('index_type', 'N/A')}\n"
        f"  Total chunks: {stats.get('total_chunks', 0)}\n"
        f"  Status: {stats.get('status', 'unknown')}\n"
        f"  Storage: {stats.get('db_path', 'N/A')}"
    )


@mcp.tool()
def ingest_new_documents() -> str:
    """
    Ingest all documents from the documents/ folder into the vector database.
    Run this after adding new PDF or text files to the documents/ directory.
    """
    result = ingest_documents()
    if result["status"] == "success":
        return (
            f"✅ Ingestion complete!\n"
            f"  Documents loaded: {result['documents_loaded']}\n"
            f"  Chunks created: {result['chunks_created']}"
        )
    else:
        return f"❌ Ingestion failed: {result.get('message', 'Unknown error')}"


# ── Run the server ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 Starting MCP Server: RAG Knowledge Base")
    print("   Transport: stdio")
    print("   Tools: search_knowledge_base, ask_question, get_database_stats, ingest_new_documents")
    mcp.run(transport="stdio")
