# 🧠 Endee RAG — Document Q&A System

> **ML Intern Project** · Built on [Endee Vector Database](https://github.com/endee-io/endee)

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline that lets you upload any text documents and ask natural-language questions about them. Endee serves as the high-performance vector store powering semantic retrieval.

---

## ✨ Demo

![Architecture](docs/architecture.png)

Upload → Embed → Store in Endee → Ask → Retrieve → Answer

---

## 🏗️ System Design

```
┌──────────────────────────────────────────────────────────────────┐
│                         INGESTION PIPELINE                       │
│                                                                  │
│  Document (.txt/.md)                                             │
│       │                                                          │
│       ▼                                                          │
│  ┌──────────┐    ┌─────────────────────┐    ┌────────────────┐  │
│  │  Chunker │───▶│  Sentence-BERT      │───▶│  Endee Vector  │  │
│  │ (512 ch) │    │  all-MiniLM-L6-v2   │    │  Database      │  │
│  └──────────┘    │  (384-dim vectors)  │    │  (cosine idx)  │  │
│                  └─────────────────────┘    └────────────────┘  │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                          QUERY PIPELINE                          │
│                                                                  │
│  User Question                                                   │
│       │                                                          │
│       ▼                                                          │
│  ┌──────────────┐    ┌────────────────┐    ┌────────────────┐   │
│  │  Embed query │───▶│  Endee ANN     │───▶│  Top-K chunks  │   │
│  │  (384-dim)   │    │  Search (k=5)  │    │  + metadata    │   │
│  └──────────────┘    └────────────────┘    └────────┬───────┘   │
│                                                     │            │
│                                                     ▼            │
│                                           ┌────────────────┐    │
│                                           │  LLM Generation│    │
│                                           │  (GPT / local  │    │
│                                           │   extractive)  │    │
│                                           └────────┬───────┘    │
│                                                    │             │
│                                                    ▼             │
│                                            Grounded Answer       │
└──────────────────────────────────────────────────────────────────┘
```

### Why Endee?

| Feature | Benefit in this project |
|---|---|
| **Cosine similarity index** | Natural fit for normalized sentence embeddings |
| **REST API** | Language-agnostic — Python client with zero SDK lock-in |
| **Single-node 1B vector capacity** | Scales from a laptop demo to a production fleet |
| **SIMD-accelerated search** | Sub-5ms p99 latency even with millions of chunks |
| **Docker image on Hub** | Zero-config startup via `docker compose up` |

---

## 📁 Project Structure

```
endee-rag/
├── src/
│   ├── rag_engine.py      # Core RAG logic: chunking, embedding, retrieval, generation
│   ├── server.py          # FastAPI REST API (ingest + ask endpoints)
│   └── cli.py             # Command-line interface
├── frontend/
│   └── index.html         # Single-page UI (no framework, pure HTML/CSS/JS)
├── data/
│   ├── endee_overview.md  # Sample document 1 — Endee product overview
│   └── ml_concepts.md     # Sample document 2 — RAG & ML concepts
├── docs/
│   └── architecture.png   # System diagram
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 🚀 Quick Start

### Option A — Docker (Recommended, zero config)

```bash
# 1. Clone and enter the project
git clone https://github.com/YOUR_USERNAME/endee-rag.git
cd endee-rag

# 2. Start Endee + RAG API
docker compose up -d

# 3. Open the UI
open http://localhost:8000/frontend/index.html
# or visit http://localhost:8000/docs for the Swagger API
```

### Option B — Local (Endee + Python)

**Step 1 — Start Endee**

```bash
# Pull the pre-built Endee image
docker run -d \
  -p 8080:8080 \
  -v endee-data:/data \
  --name endee-server \
  endeeio/endee-server:latest
```

**Step 2 — Install Python deps**

```bash
cd endee-rag
pip install -r requirements.txt
```

**Step 3 — Start the RAG API**

```bash
cd src
uvicorn server:app --reload --port 8000
```

**Step 4 — Ingest sample documents**

```bash
python cli.py ingest --file ../data/endee_overview.md
python cli.py ingest --file ../data/ml_concepts.md
```

**Step 5 — Ask a question**

```bash
python cli.py ask "What is Endee and what is it used for?"
python cli.py ask "What is the difference between cosine similarity and dot product?"
python cli.py ask "How does chunking affect RAG quality?"
```

---

## 🔌 API Reference

All endpoints are exposed at `http://localhost:8000`.

### `POST /ingest/text` — Ingest raw text

```bash
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Endee is a fast vector database.", "source": "my_doc"}'
```

Response:
```json
{"chunks_stored": 1, "source": "my_doc"}
```

### `POST /ingest/file` — Upload a file

```bash
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@data/endee_overview.md"
```

### `POST /ask` — Question answering

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What SIMD instruction sets does Endee support?"}'
```

Response:
```json
{
  "answer": "Endee supports AVX2, AVX512, NEON, and SVE2...",
  "sources": ["endee_overview.md"],
  "contexts": [
    {
      "text": "Endee supports multiple SIMD instruction sets...",
      "source": "endee_overview.md",
      "chunk_index": 2,
      "score": 0.9123
    }
  ]
}
```

### `GET /stats` — Index statistics

```bash
curl http://localhost:8000/stats
```

### `DELETE /index` — Reset the knowledge base

```bash
curl -X DELETE http://localhost:8000/index
```

---

## ⚙️ Configuration

All configuration is via environment variables:

| Variable | Default | Description |
|---|---|---|
| `ENDEE_BASE_URL` | `http://localhost:8080` | Endee server URL |
| `ENDEE_AUTH_TOKEN` | *(empty)* | Endee auth token (if enabled) |
| `OPENAI_API_KEY` | *(empty)* | OpenAI key for GPT generation (optional) |

**Without `OPENAI_API_KEY`**: the system uses an extractive fallback (returns the top-ranked chunk as the answer). This makes the project fully functional with zero external API dependencies.

**With `OPENAI_API_KEY`**: full RAG with grounded GPT-3.5-turbo generation.

---

## 🧪 How It Works — Deep Dive

### 1. Chunking

Documents are split into overlapping fixed-size windows (512 chars, 64-char overlap). Each chunk is assigned a deterministic ID based on its content hash.

```python
chunk_id = hashlib.md5(f"{source}:{idx}:{chunk_text[:32]}".encode()).hexdigest()
```

### 2. Embedding

We use `sentence-transformers/all-MiniLM-L6-v2`, a lightweight (22M parameter) model that produces 384-dimensional L2-normalized vectors. Normalization ensures cosine similarity equals the dot product, enabling Endee's SIMD-accelerated dot-product kernels.

### 3. Indexing (Endee)

Chunks and their vectors are bulk-upserted into an Endee index created with:
- **dimension**: 384
- **metric**: cosine

Endee's HNSW-based ANN index ensures sub-millisecond query latency.

### 4. Retrieval

At query time, the query string is embedded using the same model. Endee returns the top-5 most similar chunks by cosine score, along with their stored metadata (original text, source, chunk index).

### 5. Generation

Retrieved chunks are concatenated into a context block and injected into a prompt:

```
You are a helpful assistant. Answer the user's question using ONLY the provided context...

CONTEXT: [chunk 1] ... [chunk 2] ... [chunk 3]

QUESTION: {query}
ANSWER:
```

The LLM (GPT-3.5-turbo or extractive fallback) generates the final grounded answer.

---

## 📊 RAG Evaluation

| Metric | Description | How to improve |
|---|---|---|
| **Faithfulness** | Are answers grounded in context? | Stricter prompt, lower temperature |
| **Answer Relevance** | Does the answer address the question? | Better embeddings, re-ranking |
| **Context Precision** | Fraction of retrieved chunks that are useful | Hybrid search (BM25 + vector) |
| **Context Recall** | Were all needed chunks retrieved? | Larger top-k, finer chunking |

---

## 🗺️ Roadmap / Future Improvements

- [ ] **Hybrid search** — combine BM25 keyword search with Endee vector search
- [ ] **Re-ranking** — cross-encoder re-scoring of top-20 → top-5
- [ ] **PDF support** — `pypdf` integration for PDF ingestion
- [ ] **Multi-index** — separate indices per document collection
- [ ] **Streaming responses** — SSE for real-time answer generation
- [ ] **Evaluation harness** — automated RAGAS scoring

---

## 📜 License

Apache 2.0 — see [LICENSE](LICENSE)

---

## 🙏 Acknowledgements

- [Endee](https://github.com/endee-io/endee) — Vector database powering the retrieval layer
- [sentence-transformers](https://www.sbert.net/) — Local embedding model
- [FastAPI](https://fastapi.tiangolo.com/) — REST API framework
