# Ollama RAG — Local PDF Question Answering

Query a folder of PDF files using a **fully local** LLM stack:

| Layer | Tool |
|---|---|
| LLM inference | [Ollama](https://ollama.com) |
| Embeddings | `nomic-embed-text` (via Ollama) |
| Vector store | [ChromaDB](https://www.trychroma.com) (on-disk, no server needed) |
| PDF parsing | [PyMuPDF](https://pymupdf.readthedocs.io) |
| CLI | Python + [Rich](https://rich.readthedocs.io) |

Everything runs on your machine — no API keys, no cloud.

---

## Prerequisites

### 1. Install Ollama

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows — download from https://ollama.com/download
```

### 2. Pull the required models

```bash
# LLM for answering questions (swap for any model you prefer)
ollama pull llama3.2

# Embedding model (required for all operations)
ollama pull nomic-embed-text
```

> You can use any Ollama-compatible chat model (e.g. `mistral`, `gemma3`,
> `phi4`, `deepseek-r1`). Pass it with `--model <name>`.

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

---

## Quick Start

```bash
# 1. Ingest a folder of PDFs
python rag_app.py ingest ./my_pdfs

# 2. Ask a question
python rag_app.py query "What are the payment terms?"

# 3. Or start an interactive chat session
python rag_app.py chat
```

---

## Commands

### `ingest <folder>`

Recursively scans the folder for `*.pdf` files, chunks the text, embeds each
chunk, and stores everything in a local ChromaDB database (`.rag_db/`).

```bash
python rag_app.py ingest ./docs
python rag_app.py ingest ./docs --force   # re-ingest even unchanged files
```

- Already-ingested, **unchanged** files are skipped automatically (hash-based).
- Re-running after adding new PDFs only processes the new files.

---

### `query "<question>"`

Single-shot RAG query — embeds the question, retrieves the most relevant
chunks, and streams the LLM answer.

```bash
python rag_app.py query "Summarise the key findings"
python rag_app.py query "What is the refund policy?" --model mistral
python rag_app.py query "Who signed the contract?" --top-k 8 --no-stream
```

| Flag | Default | Description |
|---|---|---|
| `--model` | `llama3.2` | Ollama model to use for generation |
| `--top-k` | `5` | Number of chunks to retrieve |
| `--no-stream` | off | Print full answer at once instead of streaming |

---

### `chat`

Interactive REPL — type questions one after another without restarting.

```bash
python rag_app.py chat
python rag_app.py chat --model gemma3 --top-k 6
```

Type `exit` or `quit` to leave.

---

### `list`

Show all ingested source documents.

```bash
python rag_app.py list
```

---

### `clear`

Delete the entire vector database (`.rag_db/`).

```bash
python rag_app.py clear
```

---

## Configuration

Edit the constants near the top of `rag_app.py` to customise behaviour:

```python
CHUNK_SIZE   = 800    # characters per text chunk
CHUNK_OVERLAP= 150    # overlap between adjacent chunks
DEFAULT_MODEL= "llama3.2"
EMBED_MODEL  = "nomic-embed-text"
```

---

## How It Works

```
PDFs  ──►  PyMuPDF (text extraction)
           │
           ▼
        Chunker (sliding window)
           │
           ├──► nomic-embed-text (Ollama) ──► ChromaDB  (dense index)
           └──► BM25Okapi                ──► .pkl file  (sparse index)


  Query
    │
    ├─► embed ──► ChromaDB ANN search  ──► top-20 (vector)  ─┐
    └─► tokenise ──► BM25 search       ──► top-20 (keyword) ─┤
                                                              │
                                               RRF fusion ◄──┘
                                                    │
                                          cross-encoder rerank
                                          (ms-marco-MiniLM-L-6)
                                                    │
                                              top-5 chunks
                                                    │
                                          LLM prompt (Ollama)
                                                    │
                                                 Answer
```

### Retrieval pipeline in detail

1. **Ingest**: each PDF is chunked → dense-embedded (stored in ChromaDB) and a
   BM25 index is built from all chunk text (stored as a `.pkl` file).

2. **Vector search**: the question is embedded and ChromaDB returns the 20
   most semantically similar chunks.

3. **BM25 search**: the question is tokenised and BM25Okapi scores every chunk
   for keyword overlap, returning the top 20.

4. **RRF fusion**: Reciprocal Rank Fusion combines both ranked lists into a
   single merged candidate pool without requiring score normalisation.
   `score(d) = Σ 1 / (k + rank(d))`

5. **Cross-encoder rerank**: every *(question, chunk)* pair in the fused pool
   is scored by `ms-marco-MiniLM-L-6-v2`, a small but powerful cross-encoder.
   Unlike the bi-encoder used for embedding, it reads both texts together so it
   can catch fine-grained relevance signals. The top 5 are kept.

6. **Confidence gate**: if the best rerank score is below a threshold the user
   is warned that the answer may be unreliable.

7. **Generation**: the 5 reranked chunks are injected into a prompt and the
   Ollama LLM generates a grounded answer.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Connection refused` | Make sure `ollama serve` is running |
| `model not found` | Run `ollama pull <model>` first |
| Slow first query | Ollama loads the model into memory on first call |
| Empty answers | Try `--top-k 10` or check `rag list` to confirm ingestion |
| Bad PDF extraction | Some scanned PDFs need OCR — consider pre-processing with `ocrmypdf` |
