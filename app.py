"""
🌐 FastAPI Web Application
===========================
This is the web server that connects the frontend chat UI to the RAG agent backend.

Endpoints:
  POST /chat     — Send a question, get an agent-powered answer
  POST /ingest   — Trigger document ingestion
  GET  /stats    — Get vector DB statistics
  GET  /         — Serve the chat UI
"""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()

# ── App Setup ──────────────────────────────────────────────────
rag_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the RAG engine when the server starts."""
    global rag_engine
    print("🚀 Initializing RAG Engine...")
    from src.rag_engine import RAGEngine
    rag_engine = RAGEngine()
    print("✅ RAG Engine ready!")
    yield
    print("👋 Shutting down...")


app = FastAPI(
    title="RAG Learning Project",
    description="A RAG-powered Q&A system with agents and vector database",
    lifespan=lifespan,
)

# Serve static files (HTML, CSS, JS)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ── Request/Response Models ────────────────────────────────────
class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    agent_actions: list = []


# ── API Endpoints ──────────────────────────────────────────────

@app.get("/")
async def root():
    """Serve the chat UI."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message and get a RAG-powered response.
    
    Pipeline:
    1. Search the vector DB for relevant chunks
    2. Inject them as context into the LLM prompt
    3. Generate an answer grounded in your documents
    """
    try:
        result = rag_engine.rag_query(request.message)
        
        # Show which sources were used (like agent tool calls)
        actions = []
        for source in result.get("sources", []):
            actions.append({
                "tool": "search_documents",
                "input": f"Retrieved from: {source['source']}",
                "output": source["content"][:200],
            })
        
        return ChatResponse(
            response=result["answer"],
            agent_actions=actions,
        )
    except Exception as e:
        return ChatResponse(
            response=f"Error: {str(e)}. Make sure you've ingested documents first!",
            agent_actions=[],
        )


@app.post("/ingest")
async def ingest():
    """Trigger document ingestion from the documents/ folder."""
    try:
        from src.ingest import ingest_documents
        result = ingest_documents()
        return result
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/stats")
async def stats():
    """Get vector database statistics."""
    from src.vector_store import get_collection_stats
    return get_collection_stats()


# ── Start the server ───────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  🧠 RAG Learning Project")
    print("  📍 http://localhost:8000")
    print("=" * 50 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
