# Agentic PDF Intelligence

> **TOC-First Hierarchical Navigation · Multi-Page Table Header Stitching · Qdrant Hybrid Search (Dense + Sparse RRF) · LangGraph Tool-Calling & Pydantic v2 Self-Correction Guardrails**

Production-grade asynchronous microservice for extracting strict, byte-exact data contracts from 120–700+ page enterprise banking and technical specifications (ISO 20022, SEPA Credit Transfer / Direct Debit, CAMT.053 core banking record layouts).

---

## Why Naive RAG Fails on Enterprise Specifications

Standard fixed-chunk RAG pipelines fail structurally on dense regulatory and core-banking manuals:

1. **Context Bloat & Retrieval Noise:** Chunking and embedding all 700+ pages wastes tokens and floods top-$k$ retrieval with irrelevant compliance boilerplate.
2. **Broken Multi-Page Tables:** Fixed-width record layout tables routinely span 2–4 pages and omit repeated column headers on continuation pages, causing naive text chunkers to lose column semantics (`Offset`, `Len`, `Type`, `Appendix`).
3. **Unresolved Cross-References:** Main layout fields reference external code lists (`Appendix A`, `Appendix B`, ...) located 60+ pages away; single-hop semantic search fails exact-code recall.
4. **Silent Hallucinations:** Unvalidated LLM JSON outputs silently introduce duplicate field codes, overlapping byte offsets, mismatched total record lengths, or ungrounded page citations.

**Agentic PDF Intelligence** eliminates all four failure modes through a deterministic, contract-enforced multi-agent pipeline.

---

## Architecture

### Hexagonal Layering & LangGraph Multi-Agent Workflow

Agents and FastAPI routes depend strictly on `Protocol` ports in [`src/pdf_intel/domain/ports.py`](src/pdf_intel/domain/ports.py) — never directly on PyMuPDF, `pdfplumber`, Qdrant, or LLM SDKs.

```mermaid
flowchart LR
    Client["Client / CI Pipeline"] -->|"POST /v1/documents/ingest"| API["FastAPI Async Microservice"]
    Client -->|"POST /v1/extractions (202)"| API
    API -->|"asyncio.create_task"| Graph

    subgraph Graph["LangGraph StateGraph (Agentic Extraction)"]
        N1["1. toc_planner_node<br/>(TOC Tree Only)"] -->|"NavigationPlan"| N2["2. selective_indexer_node<br/>(Header Stitching + Hybrid Upsert)"]
        N2 --> N3["3. extractor_agent_node<br/>(4 Navigation & Search Tools)"]
        N3 --> N4["4. pydantic_guardrail_node<br/>(RecordLayoutContract)"]
        N4 -->|"Valid"| OK["END: VERIFIED"]
        N4 -->|"ValidationError &<br/>retry_count < max_retries"| N3
        N4 -->|"retry_count >= max_retries"| FAIL["END: FAILED_VALIDATION"]
    end

    N2 -.->|"PDFParserPort<br/>(asyncio.to_thread)"| PDF["PyMuPDF + pdfplumber<br/>Table Stitcher"]
    N2 -.->|"VectorStorePort"| Qdrant[("Qdrant Hybrid Store<br/>Dense + Sparse RRF")]
    N3 -.->|"Tools via Ports"| PDF
    N3 -.->|"hybrid_search_cross_ref"| Qdrant
```

### Core Capabilities

- **Node 1 — `toc_planner_node`**: Reads **only** the hierarchical `TOCSection` JSON tree (extracted from PDF outlines with a printed-TOC regex fallback) and generates a minimal `NavigationPlan` targeting exact layout sections and cross-referenced appendices.
- **Node 2 — `selective_indexer_node`**: Parses **only** planned page ranges inside `asyncio.to_thread`, stitches continuation tables across page breaks with automatic column header inheritance (`table_parser.py`), and indexes chunks into Qdrant using named **Dense + Sparse (BM25/IDF)** vectors fused with **Reciprocal Rank Fusion (RRF)**.
- **Node 3 — `extractor_agent_node`**: Tool-calling agent equipped with:
  - `get_toc_tree(doc_id)`
  - `read_page_range(doc_id, start_page, end_page)`
  - `extract_stitched_tables(doc_id, start_page, end_page)`
  - `hybrid_search_cross_ref(doc_id, query, exact_code_filter)`
- **Node 4 — `pydantic_guardrail_node`**: Enforces deterministic `RecordLayoutContract` invariants via Pydantic v2 `@model_validator`:
  - Unique `field_code` matching `^[A-Z][A-Z0-9_-]{1,31}$`
  - Strictly contiguous 0-based byte offsets (`field[i].start_offset + field[i].length == field[i+1].start_offset`) and `sum(length) == total_length`
  - Every field carries verified provenance (`source_page` within `[1, total_pages]`, `section_id`, `table_id`)
  - Every `referenced_appendix` has non-empty `resolved_code_values`
  - Formats exact multi-violation repair diffs back into `extractor_agent_node` up to `MAX_VALIDATION_RETRIES` (default `3`), failing closed with `FAILED_VALIDATION` and full `audit_trace` if exhausted.

---

## Benchmark: Agentic TOC-First vs. Naive Fixed-Chunk RAG

Captured directly via `uv run python evals/benchmark_vs_rag.py --pages 120` on the synthetic 120-page `SEPA_Core_Spec_v2.pdf` specification (containing 3 multi-page record layouts spanning 2–3 pages each with omitted continuation headers and 5 cross-referenced Appendix code tables) scored against `evals/fixtures/ground_truth.json`:

| Metric | Naive Fixed-Chunk RAG | Agentic TOC-First + Hybrid RRF | Delta / Improvement |
| --- | ---: | ---: | ---: |
| **Pages Read (%)** | 100.0% (120/120) | **6.1%** (7.3/120) | **-93.9 pp** |
| **Avg Tokens Processed** | 61,285 | **12,492** | **-79.6% tokens** |
| **Schema Validation Pass Rate (%)** | 0.0% | **100.0%** | **+100.0 pp** |
| **Strict Field Extraction F1 (%)** | 25.5% | **100.0%** | **+74.5 pp** |
| **Appendix Cross-Ref Resolution (%)** | 0.0% | **100.0%** | **+100.0 pp** |

> On a 700-page enterprise specification (`--pages 700`), TOC-first selective indexing keeps pages read nearly constant (~8 pages, **~1.1%** of the manual), pushing token reduction beyond **95%**.

---

## Repository Structure

```text
agentic-pdf-intelligence/
├── AGENTS.md                        # Persistent architectural & verification rules
├── pyproject.toml                   # Managed with uv (ruff, mypy --strict, pytest-asyncio)
├── Dockerfile                       # Multi-stage lightweight build with uv
├── docker-compose.yml               # Qdrant + FastAPI (+ optional Arize Phoenix profile)
├── .env.example
├── scripts/
│   └── generate_manual.py           # Synthetic 120-700+ page SEPA PDF + ground_truth.json
├── src/pdf_intel/
│   ├── core/                        # pydantic-settings config + structlog JSON logging
│   ├── domain/                      # Strict Pydantic v2 schemas, invariants, Protocol ports
│   ├── infrastructure/
│   │   ├── pdf/                     # TOC extractor (+ fallback) & multi-page table stitcher
│   │   ├── vector/                  # Qdrant Hybrid Search (Dense + Sparse RRF)
│   │   ├── llm/                     # Provider-agnostic factory (OpenAI, Gemini, Ollama, Mock)
│   │   └── repositories.py          # Async DocumentStorePort & JobStorePort adapters
│   ├── agents/                      # Typed LangGraph StateGraph, tools, planner, extractor, guardrail
│   └── api/                         # FastAPI app, lifespan, DI, document & extraction routes
├── evals/
│   ├── benchmark_vs_rag.py          # Agentic vs Naive RAG reproducible evaluation harness
│   └── fixtures/                    # Generated SEPA_Core_Spec_v2.pdf & ground_truth.json
└── tests/
    ├── unit/                        # Domain validators, TOC tree, table stitching, Qdrant, LangGraph
    └── integration/                 # End-to-end FastAPI + httpx.AsyncClient + in-memory Qdrant
```

---

## Quickstart

### Prerequisites
- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/) package manager

### 1. Install Dependencies & Run Quality Gates

```bash
uv sync
uv run ruff check .
uv run mypy src
uv run pytest
```

All unit and end-to-end integration tests run deterministically in seconds with **zero external API keys or Docker containers** (defaulting to Qdrant `:memory:`, deterministic hybrid embeddings, and `MockLLMProvider`).

### 2. Generate a Synthetic Banking Manual & Run the Benchmark

```bash
# Generate a 120-page (or 700-page) banking manual + ground_truth.json
uv run python scripts/generate_manual.py --pages 120 --output-dir evals/fixtures

# Run Agentic TOC-First vs Naive Fixed-Chunk RAG comparison
uv run python evals/benchmark_vs_rag.py --pages 120
```

### 3. Launch the Interactive Web Application & API Locally

```bash
cp .env.example .env
uv run uvicorn pdf_intel.api.main:app --reload --port 8000
```

Then open **`http://127.0.0.1:8000`** in your browser to use the integrated Web App:
- **Drag & Drop any PDF** (or click **Demo SEPA (120p)** for an instant 120-page banking specification demo).
- **Interactive TOC Explorer**: browse the document's section tree and jump directly to page ranges.
- **Tab 1 — Agentic Extraction (LangGraph + Pydantic v2)**: launch multi-agent record layout jobs, watch live metrics (`pages_read`, tokens, validation retries, latency), inspect the full LangGraph audit trail, and export verified **JSON / CSV** contracts.
- **Tab 2 — Hybrid Search & Q&A (Any PDF)**: run selective Qdrant Dense + Sparse RRF search with grounded page/section citations on *any* uploaded PDF.
- **Tab 3 — Multi-Page Table Stitcher & Page Reader**: stitch tables across page breaks with automatic header inheritance and download CSV/JSON.
- **Runtime LLM Switcher**: toggle between `Mock (Deterministic)`, `Mock (Self-Repair Guardrail Demo)`, `OpenAI`, `Google Gemini`, and local `Ollama` directly in the UI.

#### Example API Workflow (`curl`)

```bash
# 1. Check API & Qdrant readiness
curl http://127.0.0.1:8000/v1/health

# 2. Ingest PDF & extract TOC hierarchy immediately (or POST /v1/documents/demo)
curl -X POST http://127.0.0.1:8000/v1/documents/ingest \
  -F "file=@evals/fixtures/SEPA_Core_Spec_v2.pdf"

# 3. Inspect extracted TOC tree
curl http://127.0.0.1:8000/v1/documents/<doc_id>/toc

# 4. Trigger async multi-agent extraction job (returns 202 + job_id)
curl -X POST http://127.0.0.1:8000/v1/extractions \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "<doc_id>",
    "target_record_type": "SEPA-CT-01",
    "query": "Extract complete SEPA-CT-01 layout with all Appendix code values."
  }'

# 5. Poll job status, metrics, audit trail, and verified RecordLayoutContract
curl http://127.0.0.1:8000/v1/extractions/<job_id>

# 6. Generic PDF endpoints: Hybrid Search & Multi-Page Table Stitching
curl -X POST http://127.0.0.1:8000/v1/documents/<doc_id>/search \
  -H "Content-Type: application/json" \
  -d '{"query": "ISO 4217 settlement currency codes", "section_id": "6.1"}'

curl -X POST http://127.0.0.1:8000/v1/documents/<doc_id>/tables \
  -H "Content-Type: application/json" \
  -d '{"start_page": 51, "end_page": 53}'
```

### 4. Run with Docker Compose (Qdrant + API + Optional Observability)

```bash
# Standard stack (Qdrant + FastAPI)
docker compose up --build

# With optional Arize Phoenix observability UI on http://localhost:6006
docker compose --profile observability up --build
```

### Switching to Live LLM & FastEmbed Backends

Edit `.env` to swap adapters without touching application code:

```dotenv
LLM_PROVIDER=openai          # mock | openai | gemini | ollama
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...

QDRANT_MODE=remote           # memory | local | remote
QDRANT_URL=http://localhost:6333

EMBEDDING_PROVIDER=fastembed # deterministic | fastembed
```
