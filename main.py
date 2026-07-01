import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from db.database import VectorDB, DocumentDB, DIMS
from ollama_client import OllamaClient, chunk_text
from demo_data import load_demo

# ── App lifespan: load persistence on startup, save on shutdown ────────────

db     = VectorDB(dims=DIMS, save_path="vectordb.pkl")
doc_db = DocumentDB(save_path="docdb.pkl")
ollama = OllamaClient()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load persisted data (no-op if files don't exist yet)
    db.load()
    doc_db.load()

    # Only load demo vectors if the DB is empty (first run)
    if db.size() == 0:
        load_demo(db)
        db.save()
        print(f"[DB] Loaded {db.size()} demo vectors.")

    ollama_up = ollama.is_available()
    print("=== VectorDB Engine (Python) ===")
    print("http://localhost:8080")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print(f"Ollama: {'ONLINE' if ollama_up else 'OFFLINE (install from ollama.com)'}")

    yield  # server runs here

    # Save on shutdown
    db.save()
    doc_db.save()
    print("[DB] State saved to disk.")

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response models ──────────────────────────────────────────────

class InsertBody(BaseModel):
    metadata: str
    category: str = "general"
    embedding: list[float]

class DocInsertBody(BaseModel):
    title: str
    text: str

class DocAskBody(BaseModel):
    question: str
    k: int = 3

class DocSearchBody(BaseModel):
    question: str
    k: int = 3

# ── Serve index.html ───────────────────────────────────────────────────────

@app.get("/")
def serve_frontend():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(html_path, media_type="text/html")

# ── Demo Vector Endpoints ──────────────────────────────────────────────────

@app.get("/search")
def search(v: str, k: int = 5, metric: str = "cosine", algo: str = "hnsw"):
    query = [float(x) for x in v.split(",")]
    if len(query) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)

    out = db.search(query, k, metric, algo)
    return {
        "results": [
            {
                "id":        h.id,
                "metadata":  h.metadata,
                "category":  h.category,
                "distance":  round(h.dist, 6),
                "embedding": h.emb,
            }
            for h in out.hits
        ],
        "latencyUs": out.latency_us,
        "algo":      out.algo,
        "metric":    out.metric,
    }

@app.post("/insert")
def insert(body: InsertBody):
    if len(body.embedding) != DIMS:
        return JSONResponse({"error": "invalid embedding size"}, status_code=400)
    id = db.insert(body.metadata, body.category, body.embedding)
    db.save()
    return {"id": id}

@app.delete("/delete/{id}")
def delete(id: int):
    ok = db.remove(id)
    if ok:
        db.save()
    return {"ok": ok}

@app.get("/items")
def items():
    return [
        {"id": v.id, "metadata": v.metadata,
         "category": v.category, "embedding": v.emb}
        for v in db.all()
    ]

@app.get("/benchmark")
def benchmark(v: str, k: int = 5, metric: str = "cosine"):
    query = [float(x) for x in v.split(",")]
    if len(query) != DIMS:
        return JSONResponse({"error": f"need {DIMS}D vector"}, status_code=400)
    b = db.benchmark(query, k, metric)
    return {
        "bruteforceUs": b.bf_us,
        "kdtreeUs":     b.kd_us,
        "hnswUs":       b.hnsw_us,
        "itemCount":    b.item_count,
    }

@app.get("/hnsw-info")
def hnsw_info():
    return db.hnsw_info()

@app.get("/stats")
def stats():
    return {
        "count":      db.size(),
        "dims":       DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics":    ["euclidean", "cosine", "manhattan"],
    }

# ── Document + RAG Endpoints ───────────────────────────────────────────────

@app.post("/doc/insert")
def doc_insert(body: DocInsertBody):
    if not body.title or not body.text:
        return JSONResponse({"error": "need title and text"}, status_code=400)

    chunks = chunk_text(body.text, chunk_words=250, overlap_words=30)
    ids = []

    for i, chunk in enumerate(chunks):
        emb = ollama.embed(chunk)
        if not emb:
            return JSONResponse(
                {"error": "Ollama unavailable. Run: ollama pull nomic-embed-text && ollama serve"},
                status_code=503
            )
        title = f"{body.title} [{i+1}/{len(chunks)}]" if len(chunks) > 1 else body.title
        ids.append(doc_db.insert(title, chunk, emb))

    doc_db.save()
    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.get_dims()}

@app.delete("/doc/delete/{id}")
def doc_delete(id: int):
    ok = doc_db.remove(id)
    if ok:
        doc_db.save()
    return {"ok": ok}

@app.get("/doc/list")
def doc_list():
    return [
        {
            "id":      d.id,
            "title":   d.title,
            "preview": d.text[:120] + ("…" if len(d.text) > 120 else ""),
            "words":   len(d.text.split()),
        }
        for d in doc_db.all()
    ]

@app.post("/doc/search")
def doc_search(body: DocSearchBody):
    if not body.question:
        return JSONResponse({"error": "need question"}, status_code=400)
    q_emb = ollama.embed(body.question)
    if not q_emb:
        return JSONResponse({"error": "Ollama unavailable"}, status_code=503)
    hits = doc_db.search(q_emb, body.k)
    return {
        "contexts": [
            {"id": doc.id, "title": doc.title, "distance": round(d, 4)}
            for d, doc in hits
        ]
    }

@app.post("/doc/ask")
def doc_ask(body: DocAskBody):
    if not body.question:
        return JSONResponse({"error": "need question"}, status_code=400)

    # Step 1: embed
    q_emb = ollama.embed(body.question)
    if not q_emb:
        return JSONResponse({"error": "Ollama unavailable"}, status_code=503)

    # Step 2: retrieve
    hits = doc_db.search(q_emb, body.k)

    # Step 3: build prompt
    context = "\n\n".join(
        f"[{i+1}] {doc.title}:\n{doc.text}"
        for i, (_, doc) in enumerate(hits)
    )
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. Just answer the question naturally.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {body.question}\n\nAnswer:"
    )

    # Step 4: generate
    answer = ollama.generate(prompt)

    return {
        "answer":   answer,
        "model":    ollama.gen_model,
        "contexts": [
            {"id": doc.id, "title": doc.title,
             "text": doc.text, "distance": round(d, 4)}
            for d, doc in hits
        ],
        "docCount": doc_db.size(),
    }

@app.get("/status")
def status():
    up = ollama.is_available()
    return {
        "ollamaAvailable": up,
        "embedModel":      ollama.embed_model,
        "genModel":        ollama.gen_model,
        "docCount":        doc_db.size(),
        "docDims":         doc_db.get_dims(),
        "demoDims":        DIMS,
        "demoCount":       db.size(),
    }

# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False)
