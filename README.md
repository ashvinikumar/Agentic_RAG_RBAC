# Agentic RAG Knowledge System with Hierarchical RBAC

A production-ready **Agentic Retrieval-Augmented Generation (RAG)** platform built with **LangChain**, **LlamaIndex**, **ChromaDB**, **LLaMA 3 (Ollama)**, **FastAPI**, and **Streamlit**, containerized with **Docker** for **AWS EC2** deployment behind **Nginx**.

## Key Capabilities

- **Agentic Multi-Step RAG Pipeline**: Performs LLM-driven query decomposition & expansion, Reciprocal Rank Fusion (RRF) over dense vector chunks, confidence-gated grounded synthesis, and transparent general-LLM reasoning fallback when retrieval confidence is below threshold.
- **Hierarchical Role-Based Access Control (RBAC)**: Enforces 3-tier clearance (`junior` -> Level 1, `executive` -> Level 2, `director` -> Level 3) directly inside **ChromaDB** metadata filters (`{"clearance_level": {"$lte": user_clearance}}`) plus defense-in-depth post-retrieval verification so restricted chunks never enter the LLM prompt context.
- **Hybrid Document Ingestion**: Uses **LlamaIndex** sentence-window / semantic chunking and **PyPDF** extraction with SHA-256 content-hash deduplication and dense **Hugging Face** embeddings (`BAAI/bge-small-en-v1.5`).
- **Production Model Serving & Observability**: Async **FastAPI** inference service, interactive **Streamlit** console, structured JSONL audit logging (tracking user role, expanded queries, retrieved document IDs, RBAC blocks, fallback triggers, and latency), and **Docker + Nginx** configs ready for **AWS EC2**.

## Architecture

```mermaid
flowchart LR
    U[Client / Streamlit UI] -->|Bearer Role Token| API[FastAPI Async Service]
    API --> RBAC[Hierarchical RBAC Guard]
    RBAC --> QE[LangChain Query Expander]
    QE --> VDB[(ChromaDB Vector Store)]
    ING[PDF Ingestion + LlamaIndex Chunker] -->|Dense Embeddings + Clearance Metadata| VDB
    VDB -->|Metadata-Filtered Chunks + RRF| EVAL{Confidence >= Threshold?}
    EVAL -->|Yes| GEN[LLaMA 3 Grounded Synthesis]
    EVAL -->|No| FB[Multi-Step LLM Reasoning Fallback]
    GEN --> AUD[(Audit Log JSONL)]
    FB --> AUD
```

## Project Structure

```text
Agentic_RAG_RBAC/
├── app/
│   ├── __init__.py
│   ├── config.py          # Environment-driven configuration
│   ├── rbac.py            # Hierarchical RBAC roles, metadata filters & post-checks
│   ├── ingestion.py       # PDF extraction, LlamaIndex chunking & ChromaDB indexing
│   ├── agentic_rag.py     # Query expansion, RRF retrieval & LLaMA 3 fallback engine
│   ├── audit.py           # Append-only structured audit logger
│   └── main.py            # Async FastAPI endpoints (/ingest, /query, /audit, /health)
├── ui/
│   └── streamlit_app.py   # Role-aware Streamlit frontend & trace inspector
├── deploy/
│   └── nginx.conf         # Nginx reverse-proxy configuration for AWS EC2
├── tests/
│   └── test_rbac_and_audit.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Quick Start

### 1. Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Ensure Ollama is running locally with LLaMA 3
ollama pull llama3

# Start FastAPI backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Start Streamlit UI in a second terminal
streamlit run ui/streamlit_app.py
```

### 2. Docker & AWS EC2 Deployment

```bash
docker compose up --build -d
```

### 3. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```
