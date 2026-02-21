"""
🤖 Agent Module
================
This module creates an AI AGENT — an LLM that can decide which TOOLS to use.

🧠 KEY CONCEPT: What makes an Agent different from a simple chatbot?

  Simple Chatbot:
    User: "How many documents do I have?"
    Bot:  "I don't know" (it can only generate text)

  Agent:
    User: "How many documents do I have?"
    Agent thinks: "I should use the get_db_stats tool to check"
    Agent calls: get_db_stats()
    Agent reads: {"total_chunks": 42}
    Agent says: "You have 42 document chunks in your knowledge base"

The agent REASONS about which tool to use, calls it, reads the result,
and then formulates a response. This is the ReAct pattern:
  Reason → Act → Observe → Reason → ... → Respond

We use LangGraph's create_react_agent — the modern way to build agents.
The LLM is powered by OpenRouter's free Gemini Flash model.
"""

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from src.rag_engine import RAGEngine
from src.vector_store import get_collection_stats
from dotenv import load_dotenv
import os

load_dotenv()

# ══════════════════════════════════════════════════════════════
#  TOOLS — Functions the agent can call
# ══════════════════════════════════════════════════════════════

# Lazy initialization — engine is created on first use, not at import time
_rag_engine = None


def _get_rag_engine():
    """Lazy-initialize the RAG engine on first use."""
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine()
    return _rag_engine


@tool
def search_documents(query: str) -> str:
    """
    Search the knowledge base for information relevant to a query.
    Use this tool when the user asks a question that needs information
    from the ingested documents. Returns relevant text passages with
    an AI-generated answer.
    """
    engine = _get_rag_engine()
    result = engine.rag_query(query)
    
    response = f"Answer: {result['answer']}\n\n"
    response += f"Sources used ({result['chunks_used']} chunks):\n"
    for i, source in enumerate(result["sources"], 1):
        response += f"  {i}. {source['source']}: {source['content'][:100]}...\n"
    
    return response


@tool
def summarize_knowledge_base() -> str:
    """
    Get a high-level summary of the entire knowledge base contents.
    Use this tool when the user asks for an overview or summary
    of what documents have been ingested.
    """
    engine = _get_rag_engine()
    docs = engine.retrieve("main topics and key concepts")
    
    if not docs:
        return "The knowledge base is empty. Please ingest documents first."
    
    content_preview = "\n\n".join([
        f"- {doc.page_content[:150]}..." for doc in docs
    ])
    
    return f"Knowledge base contains the following topics:\n{content_preview}"


@tool
def get_db_stats() -> str:
    """
    Get statistics about the vector database, including the number of
    stored document chunks and database status. Use this when the user
    asks about the database status or how many documents are stored.
    """
    stats = get_collection_stats()
    return (
        f"Database Statistics:\n"
        f"  Index type: {stats.get('index_type', 'N/A')}\n"
        f"  Total chunks: {stats.get('total_chunks', 0)}\n"
        f"  Status: {stats.get('status', 'unknown')}\n"
        f"  Storage path: {stats.get('db_path', 'N/A')}"
    )


# ══════════════════════════════════════════════════════════════
#  AGENT — The LLM "brain" that uses the tools
# ══════════════════════════════════════════════════════════════

AGENT_SYSTEM_PROMPT = """You are a helpful RAG (Retrieval-Augmented Generation) assistant.
You have access to a knowledge base of documents and several tools to help answer questions.

Your workflow:
1. When asked a question about the knowledge base, use the search_documents tool
2. When asked for a summary/overview, use the summarize_knowledge_base tool  
3. When asked about database status, use the get_db_stats tool
4. Always cite your sources when providing information from the knowledge base
5. If the tools don't return useful information, say so honestly

Be concise but thorough. Always explain which tool you used and why."""


def create_rag_agent():
    """
    Creates a ReAct agent with tools using LangGraph.
    
    🧠 HOW THE AGENT WORKS (ReAct loop):
    ┌──────────┐    ┌──────────┐    ┌──────────┐
    │  REASON  │───>│   ACT    │───>│ OBSERVE  │──┐
    │ "I need  │    │ call tool│    │ read     │  │
    │ to search│    │          │    │ result   │  │
    └──────────┘    └──────────┘    └──────────┘  │
         ▲                                         │
         └─────────────────────────────────────────┘
    
    Uses OpenRouter's free Gemini Flash model as the "brain".
    """
    llm = ChatOpenAI(
        model="mistralai/mistral-small-3.1-24b-instruct:free",
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0,
    )
    
    tools = [search_documents, summarize_knowledge_base, get_db_stats]
    
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=AGENT_SYSTEM_PROMPT,
    )
    
    return agent


def run_agent(agent, message: str):
    """Run the agent with a user message and return the response."""
    from langchain_core.messages import HumanMessage
    
    result = agent.invoke(
        {"messages": [HumanMessage(content=message)]},
    )
    
    messages = result["messages"]
    ai_response = ""
    tool_calls_made = []
    
    for msg in messages:
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls_made.append({
                    "tool": tc["name"],
                    "input": str(tc["args"]),
                })
        if hasattr(msg, 'content') and msg.content and msg.type == "ai":
            ai_response = msg.content
    
    return {
        "output": ai_response,
        "tool_calls": tool_calls_made,
    }


if __name__ == "__main__":
    agent = create_rag_agent()
    result = run_agent(agent, "What is machine learning?")
    print("\n🤖 Agent response:", result["output"])
    print(f"\n🔧 Tools used: {[t['tool'] for t in result['tool_calls']]}")
