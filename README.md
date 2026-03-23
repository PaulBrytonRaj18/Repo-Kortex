# CodeAtlas AI 🗺️

> Repository intelligence platform — GraphRAG over codebases.
> Replaces text-based RAG with a knowledge graph of functions, classes, and dependencies.

## What's Built (Phase 1 & 2)

| Layer | Component | Status |
|---|---|---|
| Parser | Tree-sitter AST walker | ✅ Phase 2 |
| Graph DB | Neo4j client (nodes + edges) | ✅ Phase 2 |
| Vector DB | Qdrant client (embeddings) | ✅ Phase 2 |
| Embeddings | sentence-transformers (local, free) | ✅ Phase 2 |
| Ingestion | Full pipeline orchestrator | ✅ Phase 2 |
| API Server | FastAPI + health endpoints | ✅ Phase 1 |
| CLI | `scripts/ingest.py` with progress bar | ✅ Phase 2 |
| AI Engine | LlamaIndex + GraphRAG retriever | 🔜 Phase 3 |
| Query API | POST /api/query (streaming SSE) | 🔜 Phase 4 |
| Frontend | Next.js 3-panel UI + D3 graph | 🔜 Phase 5 |

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- Docker + Docker Compose

### 2. Clone and set up environment
```bash
git clone <your-repo>
cd codeatlas

# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt

# Copy and fill in your environment variables
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 3. Start databases
```bash
docker-compose up -d

# Wait ~15 seconds, then verify:
# Neo4j Browser → http://localhost:7474  (user: neo4j / pass: codeatlas123)
# Qdrant UI     → http://localhost:6333/dashboard
```

### 4. Test all connections
```bash
python -m scripts.test_connection
```
All four items should show green ✓ before proceeding.

### 5. Test the parser
```bash
# Test on built-in sample code
python -m scripts.test_parser

# Test on a real file
python -m scripts.test_parser --file path/to/your/file.py
```

### 6. Ingest a repository
```bash
# Ingest any Python repo
python -m scripts.ingest --path ./path/to/any/python/repo

# Re-ingest cleanly (clears existing data first)
python -m scripts.ingest --path ./repo --clear

# Check what's been indexed
python -m scripts.ingest --stats-only
```

### 7. Start the API server
```bash
uvicorn backend.main:app --reload --port 8000
```

Then test:
- `http://localhost:8000/health` → `{"status": "ok"}`
- `http://localhost:8000/health/db` → Neo4j + Qdrant status
- `http://localhost:8000/health/ai` → Anthropic API status
- `http://localhost:8000/docs` → Interactive API docs

---

## Project Structure

```
codeatlas/
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   ├── config.py                # All settings (reads from .env)
│   ├── api/
│   │   └── routes/
│   │       ├── health.py        # GET /health, /health/db, /health/ai
│   │       └── ingest.py        # POST /api/ingest/repo
│   ├── core/
│   │   └── anthropic_client.py  # Claude API wrapper
│   ├── parser/
│   │   ├── models.py            # FunctionNode, ClassNode, ParseResult
│   │   ├── ast_walker.py        # Tree-sitter AST → structured data
│   │   └── ingestion.py        # Full pipeline orchestrator
│   ├── graph/
│   │   └── neo4j_client.py      # Neo4j reads + writes
│   └── vector/
│       ├── embedder.py          # sentence-transformers wrapper
│       └── qdrant_client.py     # Qdrant reads + writes
├── scripts/
│   ├── ingest.py                # CLI: python -m scripts.ingest --path ./repo
│   ├── test_connection.py       # CLI: verify all services are up
│   └── test_parser.py          # CLI: test Tree-sitter on sample code
├── docker-compose.yml           # Neo4j + Qdrant local services
├── .env.example                 # Copy to .env and fill in secrets
└── README.md
```

---

## Architecture

```
Developer
    ↓ (Phase 5) Next.js UI
    ↓ (Phase 4) FastAPI REST + SSE
    ↓ (Phase 3) LlamaIndex GraphRAG Engine
    ↙               ↘
Neo4j             Qdrant
(call graph)      (embeddings)
    ↑               ↑
    └── Tree-sitter Parser ──┘
              ↑
       Code Repository
```

---

## Phase Roadmap

| Phase | What | When |
|---|---|---|
| ✅ 1 | Dev environment + FastAPI scaffold | Week 1–2 |
| ✅ 2 | Tree-sitter parser + Neo4j + Qdrant | Week 3–4 |
| 🔜 3 | LlamaIndex GraphRAG engine | Week 5–6 |
| 🔜 4 | Full REST API + SSE streaming | Week 7–9 |
| 🔜 5 | Next.js frontend + D3 graph | Week 10–11 |
| 🔜 6 | Deploy + demo | Week 12 |

---

## Phase 3 Integration Notes

When you start Phase 3, these are the hooks already in place:

- `Neo4jClient.get_blast_radius(function_name)` — ready for LlamaIndex retriever
- `Neo4jClient.get_subgraph(node_id)` — ready for `/api/graph/{nodeId}` endpoint
- `QdrantClient.search(query)` — ready for semantic retriever
- `anthropic_client.stream()` / `astream()` — ready for SSE endpoint
- `backend/main.py` — just uncomment the Phase 3 router imports
- `backend/requirements.txt` — just uncomment the llama-index lines

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Backend language |
| FastAPI | REST API framework |
| Tree-sitter | AST parsing (50+ languages) |
| Neo4j | Graph database (call relationships) |
| Qdrant | Vector database (semantic search) |
| sentence-transformers | Free local embeddings |
| Claude 3.5 Sonnet | LLM reasoning (Phase 3+) |
| LlamaIndex | GraphRAG orchestration (Phase 3+) |
| Next.js 14 | Frontend (Phase 5+) |
