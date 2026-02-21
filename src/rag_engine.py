"""
🔍 RAG Engine Module
=====================
This is the HEART of the project — the Retrieval-Augmented Generation engine.

The RAG pattern in 3 steps:
  1. RETRIEVE — Find relevant document chunks from the vector DB
  2. AUGMENT  — Inject those chunks into the LLM prompt as context
  3. GENERATE — Let the LLM answer using the provided context

🧠 KEY CONCEPT: Why RAG instead of just asking the LLM?
LLMs are trained on data up to a cutoff date. They don't know about
YOUR documents. RAG bridges this gap by feeding relevant snippets
from YOUR data into the prompt, so the LLM can answer accurately.

We use OpenRouter — a free API gateway that gives access to models
like Google Gemini Flash. It uses the same API format as OpenAI!
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.vector_store import get_vector_store
from dotenv import load_dotenv
import os

load_dotenv()

# ── RAG Prompt Template ───────────────────────────────────────
RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant. Answer the user's question 
based ONLY on the following context retrieved from the knowledge base.

If the context doesn't contain enough information to answer the question, 
say "I don't have enough information in my knowledge base to answer that."

Always cite which part of the context you used.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def get_llm():
    """
    Create an LLM instance using OpenRouter.
    
    🧠 KEY CONCEPT: OpenRouter
    OpenRouter is a unified API gateway for many LLMs. It uses the same
    API format as OpenAI, so we just change the base_url and API key!
    
    We use google/gemini-flash-1.5 which is FREE on OpenRouter.
    """
    return ChatOpenAI(
        model="google/gemma-3n-e2b-it:free",
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0,
    )


class RAGEngine:
    """
    The RAG Engine orchestrates the retrieve → augment → generate pipeline.
    
    🧠 HOW IT WORKS:
    
    User: "What is reinforcement learning?"
         │
         ▼
    ┌─────────────────┐
    │   1. RETRIEVE    │  Query vector DB for similar chunks
    │   FAISS          │  → Returns top 4 matching chunks
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   2. AUGMENT     │  Insert chunks into the prompt template
    │   Prompt Builder │  → "Based on this context: [chunks]..."
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   3. GENERATE    │  Send augmented prompt to LLM
    │   Gemini Flash   │  → "Reinforcement learning is..."
    └─────────────────┘
    """
    
    def __init__(self):
        self.llm = get_llm()
        self.prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    
    def _get_retriever(self):
        """Get the FAISS retriever. Loaded fresh each time for new documents."""
        vector_store = get_vector_store()
        if vector_store is None:
            return None
        return vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )
    
    def retrieve(self, query: str):
        """
        Step 1: RETRIEVE — Find relevant chunks from the vector database.
        
        🧠 WHAT HAPPENS:
        1. Your query text gets converted to an embedding vector (locally!)
        2. FAISS compares it against all stored vectors using L2 distance
        3. Returns the top-k most similar chunks
        
        This is semantic search — it understands MEANING, not just keywords!
        """
        retriever = self._get_retriever()
        if retriever is None:
            return []
        docs = retriever.invoke(query)
        return docs
    
    def format_docs(self, docs):
        """Format retrieved documents into a single context string."""
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            formatted.append(f"[Source {i}: {source}]\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)
    
    def rag_query(self, question: str):
        """Full RAG pipeline: Retrieve → Augment → Generate."""
        retrieved_docs = self.retrieve(question)
        
        if not retrieved_docs:
            return {
                "answer": "The knowledge base is empty. Please ingest documents first using the 'Ingest Documents' button.",
                "sources": [],
                "chunks_used": 0,
            }
        
        context = self.format_docs(retrieved_docs)
        chain = self.prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "question": question,
        })
        
        sources = []
        for doc in retrieved_docs:
            sources.append({
                "content": doc.page_content[:200] + "...",
                "source": doc.metadata.get("source", "unknown"),
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "chunks_used": len(retrieved_docs),
        }


if __name__ == "__main__":
    engine = RAGEngine()
    result = engine.rag_query("What is machine learning?")
    print("\n🤖 Answer:", result["answer"])
    print(f"\n📚 Used {result['chunks_used']} source chunks")
