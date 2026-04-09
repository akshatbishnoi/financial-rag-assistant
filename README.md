# SEC Filing RAG — Agentic Financial Research Assistant

An agentic RAG system that answers questions about SEC 10-K filings using
LangGraph, LlamaIndex, ChromaDB, and a locally hosted LLM via Ollama.

## Architecture

SEC EDGAR API → LlamaIndex (chunking) → ChromaDB (vector store)
↓
User Question → LangGraph Agent → Retriever → Ollama (Llama 3.1) → Answer
↑
FastAPI (REST API) ← Streamlit (UI)


## Stack

| Layer | Tool |
|---|---|
| Data ingestion | SEC EDGAR API |
| Document parsing + chunking | LlamaIndex |
| Vector store | ChromaDB |
| Agent orchestration | LangGraph |
| Local LLM | Ollama (Llama 3.1) |
| Backend | FastAPI |
| Frontend | Streamlit |

## Features

- Multi-document comparison across companies
- Agentic retrieval — agent decides which tool to call
- Fully local — no OpenAI API key needed, zero cost
- REST API for external integrations
- Chat UI with conversation history

## Setup

### Prerequisites
- Ollama with Llama 3.1: `ollama pull llama3.1`
- Python 3.10+

### First-time setup

```bash
# Clone the repo
git clone https://github.com/yourusername/sec-filing-rag
cd sec-filing-rag

# Create virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your details

# Ingest filings
cd ingestion
python embedder.py
cd ..
```

### Run the project

Every time you want to use the assistant, you need three things running:

**Step 1 - Start Ollama (only needed once, runs in background):**
```bash
brew services start ollama
```

**Step 2 - Start the API (Terminal 1):**
```bash
cd sec-filing-rag
source venv/bin/activate
python api/main.py
```

**Step 3 - Start the UI (Terminal 2):**
```bash
cd sec-filing-rag
source venv/bin/activate
streamlit run ui/app.py
```

Then open `http://localhost:8501` in your browser.

To stop everything, press `Ctrl+C` in each terminal, then:

```bash
brew services stop ollama
```

## Example Questions

- "What are Apple's main risk factors?"
- "Compare Apple and Microsoft's business segments"
- "What does Microsoft say about Azure growth?"
- "What were Apple's revenue figures in 2025?"

## Resume Bullet

> Built an agentic RAG system over SEC 10-K filings using LangGraph,
> LlamaIndex, and ChromaDB with a locally hosted LLM via Ollama,
> enabling multi-document financial analysis with sub-30s query latency









## Re-ingesting data

If you want to add more companies, add their CIK to `COMPANY_CIK_MAP` in 
`ingestion/edgar_fetcher.py`, then re-run the ingestion pipeline:

```bash
cd ingestion
python embedder.py
```
