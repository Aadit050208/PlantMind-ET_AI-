# PlantMind AI — Build Plan

Feature checklist for the ET AI Hackathon prototype.

## Core Capabilities

- [x] Multi-format document ingestion (PDF, CSV, TXT, MD)
- [x] Text chunking (400 chars, 80 overlap)
- [x] Embeddings with `all-MiniLM-L6-v2`
- [x] FAISS `IndexFlatIP` with normalized vectors
- [x] Regex-based entity extraction (equipment, standards, dates, personnel)
- [x] NetworkX knowledge graph with document-entity edges
- [x] SQLite document metadata logging
- [x] RAG Copilot with Ollama generative mode
- [x] Extractive fallback when Ollama unavailable
- [x] Cross-document RCA pattern engine
- [x] Compliance gap checker with hardcoded checklist
- [x] Session reset endpoint

## Backend Endpoints

- [x] `POST /ingest/file`
- [x] `POST /ingest/samples`
- [x] `POST /chat`
- [x] `GET /graph`
- [x] `GET /rca`
- [x] `GET /compliance`
- [x] `GET /status`
- [x] `POST /reset`

## Frontend Tabs

- [x] Ingest — samples, upload, reset, entity log
- [x] Copilot — chat UI with confidence/mode badges and expandable sources
- [x] Knowledge Graph — vis-network with color-coded legend
- [x] RCA & Compliance — pattern cards and checklist

## Acceptance Criteria

- [x] Fresh start: `/status` returns zeros
- [x] `/ingest/samples` → 4 documents, nonzero chunks and graph
- [x] Graph tab shows interactive color-coded graph
- [x] Copilot synthesizes PUMP-101 answer from maintenance log + equipment manual
- [x] RCA surfaces PUMP-101 as top recurring pattern
- [x] Compliance flags gas testing as missing
- [x] Reset clears all state

## Out of Scope

- OCR, P&ID vision parsing, multi-language, Neo4j, auth, mobile layout, Docker
