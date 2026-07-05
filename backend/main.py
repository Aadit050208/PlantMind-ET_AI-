"""
PlantMind AI — Unified Asset & Operations Brain
FastAPI backend: ingestion, RAG, knowledge graph, RCA, compliance.
"""

import io
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import fitz  # PyMuPDF
import httpx
import networkx as nx
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
DB_PATH = BASE_DIR / "plantmind.db"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
TOP_K = 4
EMBED_DIM = 384  # all-MiniLM-L6-v2

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

EQUIPMENT_PATTERN = re.compile(r"\b[A-Z]{2,6}-\d{2,4}\b")
STANDARD_PATTERN = re.compile(r"\b(OISD|IS|DGMS|BIS)-?\s?\d{1,4}\b", re.IGNORECASE)
DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
PERSON_PATTERN = re.compile(r"\b[A-Z]\.\s?[A-Z][a-z]+\b")

COMPLIANCE_CHECKLIST = [
    {
        "name": "Gas testing before permit issuance",
        "keywords": [
            "gas test",
            "gas testing",
            "atmospheric test",
            "flammable gas",
            "lel test",
            "gas detector",
        ],
    },
    {
        "name": "Lockout-tagout (LOTO) isolation",
        "keywords": [
            "lockout",
            "tagout",
            "loto",
            "lock out",
            "tag out",
            "isolation",
        ],
    },
    {
        "name": "PPE requirements specified",
        "keywords": [
            "ppe",
            "personal protective",
            "hard hat",
            "safety glasses",
            "coveralls",
            "hearing protection",
        ],
    },
    {
        "name": "Supervisor approval before work",
        "keywords": [
            "supervisor approval",
            "supervisor must",
            "supervisor sign",
            "area supervisor",
            "written approval",
        ],
    },
    {
        "name": "Reference to Factory Act / OISD standard",
        "keywords": [
            "factories act",
            "factory act",
            "oisd",
            "oisd-105",
            "oisd 105",
        ],
    },
]

# ---------------------------------------------------------------------------
# Global in-memory state
# ---------------------------------------------------------------------------

graph: nx.Graph = nx.Graph()
faiss_index: faiss.IndexFlatIP | None = None
chunk_store: list[dict[str, Any]] = []
embed_model: SentenceTransformer | None = None


def _get_embed_model() -> SentenceTransformer:
    global embed_model
    if embed_model is None:
        embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return embed_model


def _get_faiss_index() -> faiss.IndexFlatIP:
    global faiss_index
    if faiss_index is None:
        faiss_index = faiss.IndexFlatIP(EMBED_DIM)
    return faiss_index


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return vectors / norms


def _init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            ingested_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def _log_document(doc_id: str, name: str, doc_type: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO documents (id, name, doc_type, ingested_at) VALUES (?, ?, ?, ?)",
        (doc_id, name, doc_type, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()


def _document_count() -> int:
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
    conn.close()
    return row[0] if row else 0


def _clear_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM documents")
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str) -> list[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def extract_text_from_pdf(content: bytes) -> str:
    doc = fitz.open(stream=content, filetype="pdf")
    parts: list[str] = []
    for page in doc:
        parts.append(page.get_text())
    doc.close()
    return normalize_whitespace("\n".join(parts))


def extract_text_from_csv(content: bytes) -> str:
    df = pd.read_csv(io.BytesIO(content))
    return normalize_whitespace(df.to_string())


def extract_text_from_file(filename: str, content: bytes) -> tuple[str, str]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(content), "pdf"
    if ext in (".txt", ".md"):
        return normalize_whitespace(content.decode("utf-8", errors="replace")), ext.lstrip(".")
    if ext == ".csv":
        return extract_text_from_csv(content), "csv"
    raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")


# ---------------------------------------------------------------------------
# Entity extraction & graph
# ---------------------------------------------------------------------------


def extract_entities(text: str) -> dict[str, list[str]]:
    equipment = list(dict.fromkeys(EQUIPMENT_PATTERN.findall(text)))
    standards = list(
        dict.fromkeys(m.group(0).upper().replace(" ", "-") for m in STANDARD_PATTERN.finditer(text))
    )
    dates = list(dict.fromkeys(DATE_PATTERN.findall(text)))
    people = list(dict.fromkeys(PERSON_PATTERN.findall(text)))
    return {
        "equipment": equipment,
        "standard": standards,
        "date": dates,
        "person": people,
    }


def _node_id(node_type: str, value: str) -> str:
    return f"{node_type}:{value}"


def merge_entities_into_graph(doc_id: str, doc_name: str, entities: dict[str, list[str]]) -> None:
    doc_node = _node_id("document", doc_id)
    graph.add_node(doc_node, type="document", label=doc_name)

    relation_map = {
        "equipment": "mentions",
        "standard": "references",
        "date": "dated",
        "person": "involves",
    }

    for entity_type, values in entities.items():
        relation = relation_map.get(entity_type, "mentions")
        for value in values:
            entity_node = _node_id(entity_type, value)
            graph.add_node(entity_node, type=entity_type, label=value)
            graph.add_edge(entity_node, doc_node, relation=relation)


# ---------------------------------------------------------------------------
# Ingestion pipeline
# ---------------------------------------------------------------------------


def ingest_document(name: str, text: str, doc_type: str) -> dict[str, Any]:
    doc_id = str(uuid.uuid4())
    entities = extract_entities(text)
    merge_entities_into_graph(doc_id, name, entities)

    chunks = chunk_text(text)
    model = _get_embed_model()
    index = _get_faiss_index()

    if chunks:
        embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
        embeddings = _normalize(embeddings.astype(np.float32))
        index.add(embeddings)
        for i, chunk in enumerate(chunks):
            chunk_store.append(
                {
                    "doc_id": doc_id,
                    "doc_name": name,
                    "text": chunk,
                    "index": len(chunk_store),
                }
            )

    _log_document(doc_id, name, doc_type)

    return {
        "document": name,
        "chunks_added": len(chunks),
        "entities": entities,
    }


def ingest_bytes(filename: str, content: bytes) -> dict[str, Any]:
    text, doc_type = extract_text_from_file(filename, content)
    if not text:
        return {
            "document": filename,
            "chunks_added": 0,
            "entities": {"equipment": [], "standard": [], "date": [], "person": []},
            "warning": "No extractable text found",
        }
    return ingest_document(filename, text, doc_type)


# ---------------------------------------------------------------------------
# RAG / chat
# ---------------------------------------------------------------------------


def retrieve_chunks(question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    if not chunk_store:
        return []
    model = _get_embed_model()
    q_emb = model.encode([question], convert_to_numpy=True, show_progress_bar=False)
    q_emb = _normalize(q_emb.astype(np.float32))
    index = _get_faiss_index()
    k = min(top_k, len(chunk_store))
    scores, indices = index.search(q_emb, k)
    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunk_store):
            continue
        chunk = chunk_store[idx]
        results.append(
            {
                "doc_name": chunk["doc_name"],
                "excerpt": chunk["text"],
                "score": float(score),
            }
        )
    return results


async def call_ollama(context: str, question: str) -> str | None:
    system_prompt = (
        "You are PlantMind AI, an industrial knowledge assistant. "
        "Answer ONLY using the provided context. If the context does not contain "
        "enough information, say so plainly. Cite specific details from the context."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(OLLAMA_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "").strip()
    except Exception:
        return None


def extractive_answer(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "No relevant documents have been ingested yet."
    parts = ["[Extractive mode — Ollama unavailable] Based on retrieved documents:\n"]
    for i, src in enumerate(sources[:2], 1):
        parts.append(f"\n--- Source {i}: {src['doc_name']} ---\n{src['excerpt']}")
    return "".join(parts)


# ---------------------------------------------------------------------------
# RCA engine
# ---------------------------------------------------------------------------


def _load_csv_text(filename: str) -> str | None:
    path = SAMPLE_DATA_DIR / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    for chunk in chunk_store:
        if chunk["doc_name"] == filename:
            pass
    return None


def _parse_csv_rows(filename: str) -> list[dict[str, str]]:
    path = SAMPLE_DATA_DIR / filename
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def run_rca_analysis() -> list[dict[str, Any]]:
    near_miss = _parse_csv_rows("near_miss_reports.csv")
    maintenance = _parse_csv_rows("maintenance_log.csv")

    nm_by_tag: dict[str, list[dict]] = {}
    for row in near_miss:
        tag = row.get("equipment_tag", "")
        if tag:
            nm_by_tag.setdefault(tag, []).append(row)

    maint_by_tag: dict[str, list[dict]] = {}
    for row in maintenance:
        tag = row.get("equipment_tag", "")
        if tag:
            maint_by_tag.setdefault(tag, []).append(row)

    shared_tags = set(nm_by_tag.keys()) & set(maint_by_tag.keys())
    patterns: list[dict[str, Any]] = []

    for tag in shared_tags:
        nm_count = len(nm_by_tag[tag])
        maint_count = len(maint_by_tag[tag])
        is_pattern = nm_count >= 2 or (nm_count >= 1 and maint_count >= 2)
        if not is_pattern:
            continue

        nm_descriptions = [r.get("description", "") for r in nm_by_tag[tag]]
        maint_descriptions = [r.get("description", "") for r in maint_by_tag[tag]]
        total_events = nm_count + maint_count

        risk_note = (
            f"Recurring pattern on {tag}: {nm_count} near-miss report(s) correlated with "
            f"{maint_count} maintenance event(s). Cross-document analysis suggests escalating "
            f"reliability concern — recommend priority inspection and root-cause review."
        )

        patterns.append(
            {
                "equipment_tag": tag,
                "near_miss_count": nm_count,
                "maintenance_count": maint_count,
                "near_miss_descriptions": nm_descriptions,
                "maintenance_descriptions": maint_descriptions,
                "risk_note": risk_note,
                "total_events": total_events,
            }
        )

    patterns.sort(key=lambda p: p["total_events"], reverse=True)
    return patterns


# ---------------------------------------------------------------------------
# Compliance checker
# ---------------------------------------------------------------------------


def _get_safety_procedure_text() -> str:
    path = SAMPLE_DATA_DIR / "safety_procedure.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").lower()
    for chunk in chunk_store:
        if "safety_procedure" in chunk["doc_name"].lower() or "sop" in chunk["doc_name"].lower():
            return chunk["text"].lower()
    return ""


def run_compliance_check() -> dict[str, Any]:
    text = _get_safety_procedure_text()
    if not text:
        return {
            "clauses": [],
            "gaps": [c["name"] for c in COMPLIANCE_CHECKLIST],
            "message": "No safety procedure document found",
        }

    clauses: list[dict[str, Any]] = []
    gaps: list[str] = []

    for clause in COMPLIANCE_CHECKLIST:
        present = any(kw in text for kw in clause["keywords"])
        clauses.append({"name": clause["name"], "present": present})
        if not present:
            gaps.append(clause["name"])

    return {"clauses": clauses, "gaps": gaps}


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="PlantMind AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


class IngestSamplesRequest(BaseModel):
    filenames: list[str] | None = None


@app.on_event("startup")
def startup() -> None:
    _init_db()


@app.get("/status")
def get_status() -> dict[str, int]:
    return {
        "documents": _document_count(),
        "chunks": len(chunk_store),
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
    }


@app.post("/reset")
def reset_state() -> dict[str, str]:
    global faiss_index, chunk_store, graph
    faiss_index = None
    chunk_store = []
    graph = nx.Graph()
    _clear_db()
    return {"message": "All session state cleared"}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    content = await file.read()
    try:
        return ingest_bytes(file.filename, content)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ingest/samples")
def ingest_samples(body: IngestSamplesRequest | None = None) -> dict[str, Any]:
    filenames = body.filenames if body and body.filenames else None
    if filenames is None:
        files = sorted(SAMPLE_DATA_DIR.glob("*"))
        filenames = [f.name for f in files if f.is_file()]

    results: list[dict[str, Any]] = []
    for name in filenames:
        path = SAMPLE_DATA_DIR / name
        if not path.exists():
            results.append({"document": name, "error": "File not found"})
            continue
        content = path.read_bytes()
        try:
            results.append(ingest_bytes(name, content))
        except HTTPException as e:
            results.append({"document": name, "error": e.detail})

    return {"results": results}


@app.post("/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    question = req.question.strip()
    if not question:
        return {
            "answer": "Please provide a question.",
            "sources": [],
            "confidence": 0.0,
            "mode": "none",
        }

    if not chunk_store:
        return {
            "answer": "No documents have been ingested yet. Please ingest documents first.",
            "sources": [],
            "confidence": 0.0,
            "mode": "none",
        }

    sources = retrieve_chunks(question)
    confidence = sources[0]["score"] if sources else 0.0

    context_parts = []
    for i, src in enumerate(sources, 1):
        context_parts.append(f"[{i}] Document: {src['doc_name']}\n{src['excerpt']}")
    context = "\n\n".join(context_parts)

    answer = await call_ollama(context, question)
    if answer:
        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
            "mode": "generative",
        }

    return {
        "answer": extractive_answer(sources),
        "sources": sources,
        "confidence": confidence,
        "mode": "extractive",
    }


@app.get("/graph")
def get_graph() -> dict[str, list]:
    nodes = [
        {"id": node, "type": data.get("type", "unknown"), "label": data.get("label", node)}
        for node, data in graph.nodes(data=True)
    ]
    edges = [
        {
            "source": u,
            "target": v,
            "relation": data.get("relation", "related"),
        }
        for u, v, data in graph.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}


@app.get("/rca")
def get_rca() -> dict[str, Any]:
    patterns = run_rca_analysis()
    return {"patterns": patterns}


@app.get("/compliance")
def get_compliance() -> dict[str, Any]:
    return run_compliance_check()


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
