# AI Research Assistant — RAG Pipeline

A document intelligence system built from scratch. Upload PDFs, ask questions, get answers grounded in the source material with page-level citations.

Built as first step of a structured AI engineering learning track — emphasis on understanding every layer rather than wrapping a framework.

---

## What it does

```
Upload PDF → parse → chunk → embed → store
                                        ↓
Ask question → embed → retrieve top-k → prompt LLM → grounded answer
```

Each step is an explicit, testable module.

---

## Stack

| Layer         | Choice                                    | Why                                               |
|---------------|-------------------------------------------|---------------------------------------------------|
| API framework | FastAPI                                   | async-native, auto docs, production standard      |
| PDF parsing   | PyMuPDF (`fitz`)                          | faster than pdfminer, handles complex layouts     |
| Chunking      | LangChain `RecursiveCharacterTextSplitter`| respects paragraph → sentence → word boundaries   |
| Embeddings    | OpenAI `text-embedding-3-small`           | better than ada-002, cheaper than 3-large         |
| Vector DB     | Chroma (→ pgvector)                       | zero infra for dev; pgvector swap coming          |
| LLM           | GPT-4o-mini / Claude                      | configurable |

---

## Project structure

```
rag-research-assistant/
├── app/
│   ├── main.py                  # FastAPI app, shared state         [coming]
│   ├── routes/
│   │   ├── ingest.py            # POST /ingest — upload & process   [coming]
│   │   └── query.py             # POST /query  — ask a question     [coming]
│   └── services/
│       ├── pdf_parser.py        # PDF → page-level text             ✅
│       ├── chunker.py           # text → overlapping Chunk objects  ✅
│       ├── embedder.py          # chunks → float vectors            ✅
│       ├── vector_store.py      # store + similarity search         ✅
│       └── retriever.py         # query pipeline + LLM call         [coming]
├── tests/
│   ├── test_pipeline.py         # parser + chunker tests            [coming]
│   └── test_embedder_vectorstore.py                                 [coming]
├── .env.example
└── requirements.txt             
```

---

## Services built so far

### `pdf_parser.py`

Two entry points — one for file paths (local dev), one for raw bytes (FastAPI `UploadFile`). Returns a `ParsedDocument` with pages kept separate so page numbers survive into chunk metadata.

```python
from app.services.pdf_parser import parse_pdf_from_bytes

doc = parse_pdf_from_bytes(file_bytes, filename="paper.pdf")
# doc.pages        -> list of cleaned strings, one per page
# doc.full_text    -> joined string
# doc.page_count   -> int
```

Key decisions: PyMuPDF over pdfminer (reading order, speed), page-level structure preserved (enables citation metadata downstream), typed `PDFParseError` so the API layer gets clean exceptions.

---

### `chunker.py`

Splits a `ParsedDocument` into overlapping `Chunk` objects. Uses `RecursiveCharacterTextSplitter` — splits on `\n\n` -> `\n` -> space → character in priority order, so semantic units stay together.


Every chunk carries `source`, `page`, `chunk_index` in its metadata — this travels through the vector DB and comes back on retrieval, enabling page-level citations in answers.

---

### `embedder.py`

Wraps OpenAI's embeddings API with batching (100 chunks per request) and exponential backoff retry on rate limits. One class owns both document embedding and query embedding — enforcing that the same model is always used for both.


Model: `text-embedding-3-small` (1536 dims). Chosen over ada-002 (better benchmarks, lower cost) and 3-large (unnecessary for this project).

---

### `vector_store.py`

Thin wrapper around a Chroma collection. Handles deduplication on insert (by `chunk_id`), cosine similarity search, per-source filtering, and source deletion for re-ingestion.

---

## Setup

```bash
git clone https://github.com/your-username/rag-research-assistant
cd rag-research-assistant

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install pymupdf langchain-text-splitters openai chromadb

cp .env.example .env
# add your OPENAI_API_KEY to .env
```

---

## Environment variables

```bash
# .env
OPENAI_API_KEY=sk-...
```

---

## Roadmap

- [x] PDF parsing with page metadata
- [x] Recursive text chunking with overlap
- [x] Embedding with batching + retry
- [x] Vector store (Chroma) with cosine similarity
- [ ] `retriever.py` — query pipeline + LLM call with grounded prompt
- [ ] `POST /ingest` — full ingest route wired to FastAPI
- [ ] `POST /query` — question answering endpoint
- [ ] Swap Chroma → pgvector for production persistence
- [ ] Streaming responses
- [ ] Simple frontend (file upload + chat UI)

---

## Engineering notes

**Why page-by-page chunking?** Chunking the full document as one string loses page provenance. Chunking page-by-page means every chunk carries an accurate `page` field — answers can say "from page 4" rather than just citing the filename.

**Why Chroma first, pgvector later?** Getting the pipeline right matters more than the storage backend in this first stage. Chroma runs in-process with zero infrastructure. Once the end-to-end flow is working and the interface is stable, switching to pgvector is a single-file change — the rest of the system never knows.