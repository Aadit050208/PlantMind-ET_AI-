# PlantMind AI

**Unified Asset & Operations Brain** — ET AI Hackathon 2026, Topic 8.

Industrial plants run on disconnected document systems. PlantMind ingests maintenance logs, safety procedures, near-miss reports, and equipment manuals, builds a live knowledge graph, answers cross-document questions with citations, surfaces recurring risk patterns, and flags regulatory compliance gaps.

## Architecture

```
Documents (PDF/CSV/TXT)
        │
        ▼
  Text extraction → Chunking (400/80) → Embeddings (all-MiniLM-L6-v2)
        │                                      │
        ▼                                      ▼
  Entity extraction (regex NER)          FAISS vector index
        │
        ▼
  NetworkX knowledge graph ◄──── SQLite document metadata
        │
        ├── GET /graph          (live visualization)
        ├── POST /chat          (RAG + Ollama / extractive fallback)
        ├── GET /rca            (cross-document pattern engine)
        └── GET /compliance     (regulatory gap checker)
```

## Prerequisites

- Python 3.10+
- (Optional) [Ollama](https://ollama.com/) with `llama3.2` for generative Copilot answers

## Setup

```bash
cd plantmind/backend
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

First run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB).

### Optional: Ollama generative mode

```bash
ollama pull llama3.2
ollama serve
```

If Ollama is not running, the Copilot automatically falls back to extractive mode (top retrieved chunks quoted directly).

## Run (single command)

From the `plantmind` folder:

```bash
python run.py
```

Windows: double-click `run.bat` or run the same command in PowerShell.

This starts the backend, serves the frontend, and opens your browser automatically. If port 8000 is busy, it picks the next free port (8080, 8888, etc.) and prints the URL.

## Demo Script (5 minutes)

1. **Start backend** — confirm header status shows all zeros.
2. **Ingest tab** — click **Ingest sample plant documents**. Watch the log show 4 files, extracted entities (PUMP-101, OISD-105, personnel names, dates).
3. **Knowledge Graph tab** — click **Refresh graph**. Show color-coded nodes growing from ingestion: documents linked to equipment, standards, people, dates.
4. **Copilot tab** — ask:
   > Why does PUMP-101 keep coming up, and what should be checked after the bearing replacement?

   Point out cited sources from both `maintenance_log.csv` (coupling misalignment) and `equipment_manual.txt` (laser alignment within 48 hours). Note confidence score and mode badge.
5. **RCA & Compliance tab** — run **RCA pattern analysis**. PUMP-101 surfaces as top pattern (2 near-miss + 4 maintenance events). Run **compliance check** — gas testing clause flagged as missing; other clauses pass.
6. **Reset** — click Reset to clear state for next demo run.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/status` | Session counts |
| POST | `/reset` | Clear all in-memory state |
| POST | `/ingest/file` | Upload PDF/TXT/MD/CSV |
| POST | `/ingest/samples` | Ingest bundled sample data |
| POST | `/chat` | RAG Q&A with citations |
| GET | `/graph` | Knowledge graph JSON |
| GET | `/rca` | Cross-document RCA patterns |
| GET | `/compliance` | Safety procedure gap check |

## Sample Data

Bundled in `backend/sample_data/`:

- `maintenance_log.csv` — PUMP-101 vibration escalation through bearing replacement
- `near_miss_reports.csv` — correlated near-misses on shared equipment tags
- `safety_procedure.txt` — PTW SOP intentionally missing gas-testing clause
- `equipment_manual.txt` — PUMP-101 manual with laser alignment recommendation

## Tech Stack

FastAPI · sentence-transformers · FAISS · NetworkX · PyMuPDF · pandas · SQLite · Ollama (optional) · vis-network.js · vanilla HTML/JS
