#!/usr/bin/env python3
"""
FastAPI backend for Ollama RAG PWA
Run:  python server.py
      python server.py --port 8000 --model mistral
"""

import argparse
import json
import shutil
import threading
from pathlib import Path

try:
    import uvicorn
    from fastapi import FastAPI, File, UploadFile, HTTPException
    from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
except ImportError:
    raise SystemExit("Run:  pip install fastapi uvicorn[standard]")

import ollama

from rag_app import (
    get_collection,
    get_bm25,
    hybrid_retrieve,
    rerank,
    build_prompt,
    ingest_folder,
    MIN_RERANK_SCORE,
    RERANK_TOP_N,
    DEFAULT_MODEL,
    VECTOR_FETCH,
    BM25_FETCH,
    DB_DIR,
)

# ── Dirs ──────────────────────────────────────────────────────────────────────
UPLOAD_DIR = Path("uploaded_pdfs")
UPLOAD_DIR.mkdir(exist_ok=True)
STATIC_DIR = Path(__file__).parent / "pwa"
STATIC_DIR.mkdir(exist_ok=True)

_rag_lock = threading.Lock()

app = FastAPI(title="Ollama RAG")

# Serve PWA assets (index.html, app.css, app.js)
app.mount("/pwa", StaticFiles(directory=str(STATIC_DIR)), name="pwa")

# ── Serve the PWA shell ───────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    html_file = Path(__file__).parent / "pwa" / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


# ── Models ────────────────────────────────────────────────────────────────────
@app.get("/api/models")
async def list_models():
    try:
        models = [m["name"] for m in ollama.list()["models"]]
        return {"models": models or [DEFAULT_MODEL]}
    except Exception:
        return {"models": [DEFAULT_MODEL]}


# ── Documents ─────────────────────────────────────────────────────────────────
@app.get("/api/documents")
async def list_documents():
    try:
        collection = get_collection()
        if collection.count() == 0:
            return {"documents": [], "total_chunks": 0}
        metas = collection.get(include=["metadatas"])["metadatas"]
        sources = sorted({m["source"] for m in metas})
        return {"documents": sources, "total_chunks": collection.count()}
    except Exception as e:
        return {"documents": [], "total_chunks": 0, "error": str(e)}


@app.post("/api/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "No files provided")

    saved = []
    errors = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            errors.append(f"{f.filename}: not a PDF")
            continue
        dest = UPLOAD_DIR / f.filename
        content = await f.read()
        dest.write_bytes(content)
        saved.append(f.filename)

    if not saved:
        raise HTTPException(400, f"No PDFs saved. {'; '.join(errors)}")

    try:
        with _rag_lock:
            ingest_folder(UPLOAD_DIR, force=False)
    except Exception as e:
        raise HTTPException(500, f"Ingestion failed: {e}")

    collection = get_collection()
    return {
        "ingested": saved,
        "errors": errors,
        "total_chunks": collection.count(),
    }


@app.delete("/api/documents")
async def clear_documents():
    try:
        with _rag_lock:
            if DB_DIR.exists():
                shutil.rmtree(DB_DIR)
            if UPLOAD_DIR.exists():
                shutil.rmtree(UPLOAD_DIR)
            UPLOAD_DIR.mkdir(exist_ok=True)
        return {"status": "cleared"}
    except Exception as e:
        raise HTTPException(500, str(e))


# ── Chat (SSE streaming) ──────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    model: str = DEFAULT_MODEL
    top_k: int = RERANK_TOP_N


def _stream_chat(question: str, model: str, top_k: int):
    """Generator that yields SSE-formatted events."""

    def event(kind: str, data) -> str:
        return f"data: {json.dumps({'type': kind, 'payload': data})}\n\n"

    collection = get_collection()
    if collection.count() == 0:
        yield event("error", "No documents ingested yet. Please upload some PDFs first.")
        return

    # Retrieve
    yield event("status", "Searching knowledge base…")
    try:
        with _rag_lock:
            bm25_idx = get_bm25(collection)
            fused_ids, fused_docs, fused_meta = hybrid_retrieve(
                question, collection, bm25_idx,
                vector_fetch=max(VECTOR_FETCH, top_k * 4),
                bm25_fetch=max(BM25_FETCH, top_k * 4),
            )
            final_ids, final_docs, final_meta, final_scores = rerank(
                question, fused_ids, fused_docs, fused_meta, top_n=top_k
            )
    except Exception as e:
        yield event("error", f"Retrieval error: {e}")
        return

    if not final_docs:
        yield event("error", "No relevant content found for that question.")
        return

    # Emit sources
    sources = [
        {
            "source": Path(m["source"]).name,
            "full_source": m["source"],
            "chunk": m["chunk"],
            "score": round(s, 3),
            "text": d[:400],
            "low_confidence": s < MIN_RERANK_SCORE,
        }
        for m, s, d in zip(final_meta, final_scores, final_docs)
    ]
    yield event("sources", sources)

    # Stream answer
    yield event("status", "Generating answer…")
    prompt = build_prompt(question, final_docs)
    try:
        for part in ollama.generate(model=model, prompt=prompt, stream=True):
            token = part.get("response", "")
            if token:
                yield event("token", token)
    except Exception as e:
        yield event("error", f"Generation error: {e}")
        return

    yield event("done", "")


@app.post("/api/chat")
async def chat(req: ChatRequest):
    return StreamingResponse(
        _stream_chat(req.question, req.model, req.top_k),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Ollama RAG — PWA server")
    parser.add_argument("--port",  type=int, default=8000)
    parser.add_argument("--host",  default="127.0.0.1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    print(f"\n  Ollama RAG  →  http://{args.host}:{args.port}\n")
    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
