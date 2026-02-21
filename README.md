# 🧠 RAG Learning Project

A hands-on project to learn **Retrieval-Augmented Generation (RAG)**, **Vector Databases**, **AI Agents**, and **MCP Servers**.

## 🎯 What You'll Learn

| Concept | File(s) | Description |
|---|---|---|
| **Vector Database** | `src/vector_store.py` | FAISS stores documents as embeddings for semantic search |
| **Document Ingestion** | `src/ingest.py` | Load → Chunk → Embed → Store pipeline |
| **RAG Engine** | `src/rag_engine.py` | Retrieve relevant chunks → Augment prompt → Generate answer |
| **AI Agent** | `src/agent.py` | LLM that reasons about which tools to use (ReAct pattern) |
| **MCP Server** | `mcp_server/server.py` | Expose RAG tools via Model Context Protocol |
| **Web UI** | `app.py` + `static/` | Chat interface with agent reasoning visualization |

## 🏗️ Architecture

```
Documents (PDF/TXT)
     │
     ▼
┌──────────┐    ┌──────────────┐    ┌────────────┐
│  Chunker │───>│  Embeddings  │───>│   FAISS    │
└──────────┘    └──────────────┘    └─────┬──────┘
                                          │
     User Query ──────────────────>  RAG Engine
                                          │
                                    ┌─────▼──────┐
                                    │   Agent    │ (decides which tools to use)
                                    └─────┬──────┘
                                          │
                              ┌───────────┼───────────┐
                              │           │           │
                         MCP Server   Web Chat    CLI Test
```

## 🚀 Quick Start

### 1. Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 2. Ingest Documents
Place your `.txt` or `.pdf` files in the `documents/` folder (a sample document is included), then:
```bash
python -m src.ingest
```

### 3. Run the Web App
```bash
python app.py
# Open http://localhost:8000
```

### 4. Try the MCP Server (Optional)
```bash
python mcp_server/server.py
```
Or add to Claude Desktop using the config in `mcp_server/config.json`.

## 📚 How to Study This Project

**Recommended reading order:**
1. `src/vector_store.py` — Understand how text becomes vectors
2. `src/ingest.py` — See the document processing pipeline
3. `src/rag_engine.py` — Learn the Retrieve → Augment → Generate pattern
4. `src/agent.py` — See how agents reason about tool use
5. `mcp_server/server.py` — Understand the MCP protocol
6. `app.py` — See how it all comes together

Every file has detailed `🧠 KEY CONCEPT` comments explaining the "why" behind each step.
