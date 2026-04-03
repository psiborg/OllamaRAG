#!/usr/bin/env python3
"""
Ollama RAG Application
Ingest PDF folders and query them using local LLMs via Ollama.

Retrieval pipeline:
  1. Vector search   — dense cosine similarity via ChromaDB + nomic-embed-text
  2. BM25 search     — sparse keyword matching via rank_bm25
  3. RRF fusion      — Reciprocal Rank Fusion merges both ranked lists
  4. Reranking       — cross-encoder (ms-marco-MiniLM) re-scores the fused set
"""

import sys
import math
import pickle
import hashlib
import argparse
from pathlib import Path
from typing import Optional

# ── Third-party imports (installed via requirements.txt) ──────────────────────
try:
    import ollama
    import chromadb
    import fitz                                    # PyMuPDF
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
    from rich.table import Table
    from rich.prompt import Prompt
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run:  pip install -r requirements.txt")
    sys.exit(1)

console = Console()

# ── Constants ─────────────────────────────────────────────────────────────────
DB_DIR          = Path(".rag_db")
COLLECTION_NAME = "pdf_documents"
CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 150
DEFAULT_MODEL   = "llama3.2"
EMBED_MODEL     = "nomic-embed-text"

# Hybrid search — how many candidates each retriever fetches before fusion
VECTOR_FETCH    = 20
BM25_FETCH      = 20
RRF_K           = 60    # RRF constant (higher = flatter score curve)

# Reranking
RERANK_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_N    = 5     # final chunks sent to the LLM after reranking

# Warn the user when the best rerank score is below this threshold
MIN_RERANK_SCORE = -5.0   # cross-encoder raw logit


# ─────────────────────────────────────────────────────────────────────────────
# Lazy singleton — cross-encoder reranker
# ─────────────────────────────────────────────────────────────────────────────

_reranker: Optional[CrossEncoder] = None

def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        with console.status(
            f"Loading reranker [cyan]{RERANK_MODEL}[/cyan] (downloads once)…"
        ):
            _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


# ─────────────────────────────────────────────────────────────────────────────
# Text utilities
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: Path) -> str:
    text_parts = []
    with fitz.open(str(pdf_path)) as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts)


def chunk_text(text: str,
               chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def tokenise(text: str) -> list[str]:
    """Whitespace + lowercase tokeniser for BM25."""
    return text.lower().split()


# ─────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pkl_path(name: str, db_path: Path = DB_DIR) -> Path:
    return db_path / f"{name}.pkl"

def _load(name: str, db_path: Path = DB_DIR, default=None):
    p = _pkl_path(name, db_path)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return default

def _save(name: str, obj, db_path: Path = DB_DIR) -> None:
    db_path.mkdir(parents=True, exist_ok=True)
    with open(_pkl_path(name, db_path), "wb") as f:
        pickle.dump(obj, f)


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB
# ─────────────────────────────────────────────────────────────────────────────

def get_collection(db_path: Path = DB_DIR) -> chromadb.Collection:
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def embed_text(texts: list[str]) -> list[list[float]]:
    embeddings = []
    for text in texts:
        resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        embeddings.append(resp["embedding"])
    return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# BM25 index
# ─────────────────────────────────────────────────────────────────────────────

class BM25Index:
    """
    Persisted BM25Okapi wrapper, keyed by ChromaDB chunk IDs.
    Rebuilt automatically whenever the collection size changes.
    """

    def __init__(self, corpus: list[str], ids: list[str]):
        self.ids    = ids
        self.corpus = corpus
        self._bm25  = BM25Okapi([tokenise(c) for c in corpus])

    def search(self, query: str, top_n: int) -> list[tuple[str, float]]:
        """Return [(chunk_id, bm25_score), …] sorted descending."""
        tokens = tokenise(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(self.ids[i], float(s)) for i, s in ranked[:top_n]]

    @classmethod
    def build(cls, collection: chromadb.Collection) -> "BM25Index":
        data = collection.get(include=["documents"])
        return cls(corpus=data["documents"], ids=data["ids"])

    def save(self, db_path: Path = DB_DIR) -> None:
        _save("bm25_index", self, db_path)

    @staticmethod
    def load(db_path: Path = DB_DIR) -> Optional["BM25Index"]:
        return _load("bm25_index", db_path)


def get_bm25(collection: chromadb.Collection) -> BM25Index:
    """Load from disk, or rebuild if missing / out of date."""
    idx = BM25Index.load()
    if idx is None or len(idx.ids) != collection.count():
        with console.status("Building BM25 index…"):
            idx = BM25Index.build(collection)
            idx.save()
    return idx


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid retrieval  (vector + BM25  →  RRF  →  rerank)
# ─────────────────────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """
    Combine multiple ranked ID lists with RRF.
    score(d) = Σ  1 / (k + rank(d))
    Returns [(chunk_id, rrf_score), …] sorted best-first.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_retrieve(
    question:     str,
    collection:   chromadb.Collection,
    bm25_idx:     BM25Index,
    vector_fetch: int = VECTOR_FETCH,
    bm25_fetch:   int = BM25_FETCH,
) -> tuple[list[str], list[str], list[dict]]:
    """
    Run vector search and BM25, fuse with RRF.
    Returns (chunk_ids, documents, metadatas) of the fused candidate set
    — still unranked relative to a cross-encoder; rerank() handles that.
    """
    n_results = min(vector_fetch, collection.count())

    # 1. Dense vector search
    q_vec    = embed_text([question])[0]
    v_result = collection.query(
        query_embeddings=[q_vec],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    v_ids  = v_result["ids"][0]
    v_docs = {cid: doc for cid, doc in zip(v_ids, v_result["documents"][0])}
    v_meta = {cid: m   for cid, m   in zip(v_ids, v_result["metadatas"][0])}

    # 2. Sparse BM25 search
    b_hits = bm25_idx.search(question, top_n=bm25_fetch)
    b_ids  = [cid for cid, _ in b_hits]

    # Fetch documents for BM25 hits not already in the vector result set
    missing = [cid for cid in b_ids if cid not in v_docs]
    if missing:
        fetched = collection.get(ids=missing, include=["documents", "metadatas"])
        for cid, doc, meta in zip(
            fetched["ids"], fetched["documents"], fetched["metadatas"]
        ):
            v_docs[cid] = doc
            v_meta[cid] = meta

    # 3. RRF fusion
    fused     = reciprocal_rank_fusion([v_ids, b_ids])
    fused_ids = [cid for cid, _ in fused if cid in v_docs]

    return (
        fused_ids,
        [v_docs[cid] for cid in fused_ids],
        [v_meta[cid] for cid in fused_ids],
    )


def rerank(
    question:  str,
    chunk_ids: list[str],
    documents: list[str],
    metadatas: list[dict],
    top_n:     int = RERANK_TOP_N,
) -> tuple[list[str], list[str], list[dict], list[float]]:
    """
    Score every (question, chunk) pair with the cross-encoder and return
    the top_n results sorted by score descending.
    """
    reranker = get_reranker()
    pairs    = [(question, doc) for doc in documents]
    scores   = reranker.predict(pairs).tolist()

    ranked = sorted(
        zip(chunk_ids, documents, metadatas, scores),
        key=lambda x: x[3],
        reverse=True,
    )[:top_n]

    if not ranked:
        return [], [], [], []

    ids_out, docs_out, meta_out, scores_out = zip(*ranked)
    return list(ids_out), list(docs_out), list(meta_out), list(scores_out)


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion
# ─────────────────────────────────────────────────────────────────────────────

def ingest_folder(folder: Path, force: bool = False) -> None:
    """Ingest all PDFs in *folder* into ChromaDB and rebuild the BM25 index."""
    pdf_files = sorted(folder.rglob("*.pdf"))
    if not pdf_files:
        console.print(f"[yellow]No PDF files found in {folder}[/yellow]")
        return

    collection      = get_collection()
    ingested_hashes = {} if force else _load("ingested_hashes", default={})
    new_hashes      = dict(ingested_hashes)

    _ensure_model(EMBED_MODEL)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} PDFs"),
        console=console,
    ) as progress:
        task = progress.add_task("Ingesting PDFs…", total=len(pdf_files))

        for pdf_path in pdf_files:
            fhash = file_hash(pdf_path)
            rel   = str(pdf_path.relative_to(folder))

            if not force and ingested_hashes.get(rel) == fhash:
                console.print(f"  [dim]Skipping (unchanged): {rel}[/dim]")
                progress.advance(task)
                continue

            progress.update(task, description=f"Processing {pdf_path.name}")

            # Remove stale chunks from this file before re-ingesting
            existing = collection.get(where={"source": rel})
            if existing["ids"]:
                collection.delete(ids=existing["ids"])

            try:
                raw_text = extract_text_from_pdf(pdf_path)
            except Exception as exc:
                console.print(f"  [red]Error reading {rel}: {exc}[/red]")
                progress.advance(task)
                continue

            chunks = chunk_text(raw_text)
            if not chunks:
                console.print(f"  [yellow]No text extracted from {rel}[/yellow]")
                progress.advance(task)
                continue

            BATCH = 16
            for i in range(0, len(chunks), BATCH):
                batch   = chunks[i : i + BATCH]
                vectors = embed_text(batch)
                ids     = [f"{rel}::chunk{i+j}" for j in range(len(batch))]
                metas   = [{"source": rel, "chunk": i + j} for j in range(len(batch))]
                collection.add(embeddings=vectors, documents=batch,
                               metadatas=metas, ids=ids)

            new_hashes[rel] = fhash
            console.print(f"  [green]✓[/green] {rel}  ({len(chunks)} chunks)")
            progress.advance(task)

    _save("ingested_hashes", new_hashes)

    # Always rebuild BM25 index after ingestion so it stays in sync
    with console.status("Rebuilding BM25 index…"):
        BM25Index.build(collection).save()
    console.print("[dim]BM25 index updated.[/dim]")

    console.print(Panel(
        f"[bold green]Ingestion complete.[/bold green]\n"
        f"Collection holds [cyan]{collection.count()}[/cyan] total chunks.",
        title="Done",
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Query / RAG
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    return (
        "You are a helpful assistant. Answer the question below using ONLY the "
        "provided context. If the answer is not in the context, say so.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def query(
    question:      str,
    model:         str  = DEFAULT_MODEL,
    top_k:         int  = RERANK_TOP_N,
    stream:        bool = True,
    show_pipeline: bool = True,
) -> None:
    """Full RAG pipeline: hybrid retrieve → rerank → generate."""
    collection = get_collection()
    if collection.count() == 0:
        console.print("[red]No documents ingested yet. Run:  rag ingest <folder>[/red]")
        return

    _ensure_model(model)

    # ── Step 1 + 2: hybrid retrieve (vector + BM25 → RRF) ────────────────────
    with console.status("Hybrid search (vector + BM25 → RRF)…"):
        bm25_idx = get_bm25(collection)
        fused_ids, fused_docs, fused_meta = hybrid_retrieve(
            question, collection, bm25_idx,
            vector_fetch=max(VECTOR_FETCH, top_k * 4),
            bm25_fetch=max(BM25_FETCH, top_k * 4),
        )

    # ── Step 3: cross-encoder rerank ─────────────────────────────────────────
    with console.status(f"Reranking {len(fused_docs)} candidates…"):
        final_ids, final_docs, final_meta, final_scores = rerank(
            question, fused_ids, fused_docs, fused_meta, top_n=top_k
        )

    if not final_docs:
        console.print("[red]Retrieval returned no results.[/red]")
        return

    # ── Confidence gate ───────────────────────────────────────────────────────
    if final_scores[0] < MIN_RERANK_SCORE:
        console.print(Panel(
            f"[yellow]⚠  Low relevance (best score: {final_scores[0]:.2f}).\n"
            "Retrieved chunks may not contain a good answer.[/yellow]",
            title="Confidence Warning",
        ))

    # ── Retrieval summary table ───────────────────────────────────────────────
    if show_pipeline:
        table = Table(
            title=f"Top {len(final_docs)} Chunks  "
                  f"(from {len(fused_docs)} candidates via vector + BM25 → RRF → rerank)",
            show_lines=True,
        )
        table.add_column("Source",       style="cyan", no_wrap=True)
        table.add_column("Chunk #",      justify="right")
        table.add_column("Rerank Score", justify="right")
        for meta, score in zip(final_meta, final_scores):
            color = "green" if score > 0 else "yellow" if score > MIN_RERANK_SCORE else "red"
            table.add_row(
                meta["source"],
                str(meta["chunk"]),
                f"[{color}]{score:+.3f}[/{color}]",
            )
        console.print(table)

    # ── Step 4: generate ─────────────────────────────────────────────────────
    prompt = build_prompt(question, final_docs)
    console.print(Panel(f"[bold]{question}[/bold]", title="Question"))
    console.print("\n[bold green]Answer:[/bold green]\n")

    if stream:
        for part in ollama.generate(model=model, prompt=prompt, stream=True):
            print(part["response"], end="", flush=True)
        print()
    else:
        resp = ollama.generate(model=model, prompt=prompt)
        console.print(resp["response"])

    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Interactive chat mode
# ─────────────────────────────────────────────────────────────────────────────

def chat_loop(model: str = DEFAULT_MODEL, top_k: int = RERANK_TOP_N) -> None:
    console.print(Panel(
        f"[bold cyan]Ollama RAG Chat[/bold cyan]\n"
        f"Model: [green]{model}[/green]   "
        f"Retrieval: [green]vector + BM25 → RRF → rerank[/green]   "
        f"Final chunks: [green]{top_k}[/green]\n"
        "Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
        title="Interactive Mode",
    ))
    while True:
        try:
            question = Prompt.ask("\n[bold yellow]You[/bold yellow]").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        query(question, model=model, top_k=top_k)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _ensure_model(model_name: str) -> None:
    try:
        local = {m["name"] for m in ollama.list()["models"]}
        if model_name not in local:
            console.print(f"[yellow]Pulling model '{model_name}'…[/yellow]")
            ollama.pull(model_name)
    except Exception:
        pass


def list_documents() -> None:
    collection = get_collection()
    if collection.count() == 0:
        console.print("[yellow]No documents ingested yet.[/yellow]")
        return
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    sources  = sorted({m["source"] for m in all_meta})
    table    = Table(title=f"Ingested Documents ({len(sources)})")
    table.add_column("#",      justify="right", style="dim")
    table.add_column("Source", style="cyan")
    for i, src in enumerate(sources, 1):
        table.add_row(str(i), src)
    console.print(table)


def clear_database() -> None:
    import shutil
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)
        console.print("[green]Database cleared.[/green]")
    else:
        console.print("[yellow]No database found.[/yellow]")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ollama RAG — ingest PDFs and query them locally.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rag_app.py ingest ./my_pdfs
  python rag_app.py query  "What is the refund policy?"
  python rag_app.py chat
  python rag_app.py list
  python rag_app.py clear
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest a folder of PDFs")
    p_ingest.add_argument("folder", type=Path)
    p_ingest.add_argument("--force", action="store_true",
                          help="Re-ingest even unchanged files")

    # query
    p_query = sub.add_parser("query", help="Ask a single question")
    p_query.add_argument("question", nargs="+")
    p_query.add_argument("--model",     default=DEFAULT_MODEL)
    p_query.add_argument("--top-k",     type=int, default=RERANK_TOP_N,
                         help="Final chunks to send to the LLM (after reranking)")
    p_query.add_argument("--no-stream", action="store_true")
    p_query.add_argument("--quiet",     action="store_true",
                         help="Hide the retrieval pipeline table")

    # chat
    p_chat = sub.add_parser("chat", help="Interactive chat loop")
    p_chat.add_argument("--model",  default=DEFAULT_MODEL)
    p_chat.add_argument("--top-k",  type=int, default=RERANK_TOP_N)

    # list / clear
    sub.add_parser("list",  help="List ingested documents")
    sub.add_parser("clear", help="Clear the vector database")

    args = parser.parse_args()

    if args.command == "ingest":
        folder = args.folder.expanduser().resolve()
        if not folder.is_dir():
            console.print(f"[red]Not a directory: {folder}[/red]")
            sys.exit(1)
        ingest_folder(folder, force=args.force)

    elif args.command == "query":
        query(
            " ".join(args.question),
            model=args.model,
            top_k=args.top_k,
            stream=not args.no_stream,
            show_pipeline=not args.quiet,
        )

    elif args.command == "chat":
        chat_loop(model=args.model, top_k=args.top_k)

    elif args.command == "list":
        list_documents()

    elif args.command == "clear":
        clear_database()


if __name__ == "__main__":
    main()
