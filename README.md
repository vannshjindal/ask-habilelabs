# Ask Habilelabs

An internal Q&A bot that answers questions from Habilelabs case studies, capability decks and one public dataset, with a citation on every answer. Everything runs on a laptop: local LLM, local embeddings, local vector DB, no API keys.

What it does:

- Answers factual questions from the corpus and cites them as `[source:page]`.
- Says "I couldn't find that" instead of guessing when the answer isn't in the corpus.
- Calls a `get_project(project_id)` tool for project-specific questions (duration, team size, status, tech stack).
- Remembers the last 3 turns, so follow-ups like "How long did it take?" work.

## How it works

```
                        ┌──────────── ingest (once) ────────────┐
 data/corpus/*.pdf|pptx|docx|md ─► load per page ─► chunk 500 tokens ─► embed (bge-small) ─► Chroma
                        └───────────────────────────────────────┘

 question ─► retrieve top 20 from Chroma ─► rerank to top 5 (bge-reranker)
          ─► refusal gate: best score too low? → "I couldn't find that"
          ─► prompt = rules + last 3 turns + 5 chunks + question
          ─► Qwen 2.5 / Llama 3.1 via Ollama  ⇄  get_project tool (data/projects.json)
          ─► citation check (drop any [source:page] we never retrieved)
          ─► answer + citations + sources + tool calls
```

## Quick start

You need **Python 3.11** and **[Ollama](https://ollama.com)** installed and running.

```bash
make run
```

That one command creates `.venv`, installs `requirements.txt`, pulls the LLM (`ollama pull qwen2.5:3b`), indexes `data/corpus/` and opens the chat UI at http://localhost:8501. The first run also downloads the embedder and reranker (about 1.1 GB, mostly the reranker) into `.cache/`, and the LLM is about 2 GB.

On a faster laptop (M-series Mac or a GPU), use the bigger model:

```bash
LLM_MODEL=llama3.1:8b make run
```

### Without make (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
python -m ask_habilelabs.ingest --show 3
streamlit run streamlit_app.py
```

## Using it

**Chat UI:** `make demo`. Each answer has expanders showing the tool call and the retrieved chunks with their scores.

**REST API:** `make api`, then open http://localhost:8000/docs.

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What did we do for NBFC X?", "session_id": "demo"}'

curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How long did it take?", "session_id": "demo"}'   # same session = memory

curl -s localhost:8000/projects/HL-001                               # the mock projects API
```

| Endpoint | What it does |
|---|---|
| `POST /ask` | `{question, session_id}` → `{answer, refused, citations, sources, tool_calls, latency_ms}` |
| `GET /projects/{id}` | Mock projects API (same data the tool reads) |
| `DELETE /sessions/{id}` | Clears that session's memory |
| `GET /health` | Liveness check, shows the active model |

**Just retrieval:** `python -m ask_habilelabs.retriever "How should an app store config?"` prints the top 5 chunks with scores.

## Evals

```bash
make eval                               # rule-based checks
.venv/bin/python -m evals.run_evals --judge   # + LLM-as-judge column
```

`evals/golden_set.json` has 20 hand-written cases: 12 factual (easy/medium), 2 that must trigger the tool, 2 multi-turn memory cases, 4 out-of-scope that must be refused. A case passes only if every check applies: correct refuse/answer, expected source cited, expected tool called, expected keywords present. Results go to `evals/reports/eval_report.md` (and `.json`).

`python -m evals.retrieval_check` runs retrieval only (no LLM, a few seconds): it shows where the expected document ranks with and without the reranker, and the best reranker score for in-scope vs out-of-scope questions. Re-run it after changing the corpus and re-tune `MIN_RERANK_SCORE`.

Unit tests (no models or Ollama needed): `make test`.

## Project layout

```
ask_habilelabs/
  config.py        every setting, overridable by env var
  ingest.py        load files → chunk → embed → store       (python -m ask_habilelabs.ingest)
  models.py        tokenizer, embedder, reranker (loaded once)
  vector_store.py  Chroma collection
  retriever.py     query_topk() and retrieve() with reranking
  tools.py         get_project() tool + project lookup helpers
  memory.py        last-3-turns conversation buffer
  prompts.py       system prompt and templates
  agent.py         ask(): the whole query flow
  api.py           FastAPI app
streamlit_app.py   chat UI
data/corpus/       habilelabs/ (company docs) and public/twelve-factor/ (public dataset)
data/projects.json mock projects API data
evals/             golden_set.json, run_evals.py, retrieval_check.py, reports/
tests/             unit tests
docs/              agent design one-pager, project walkthrough
```

## Stack choices

| Part | Choice | Why |
|---|---|---|
| LLM | Qwen 2.5 3B via Ollama (Llama 3.1 8B optional) | Runs on CPU. 8B is too slow on an Intel Mac for a live demo and 20 evals. |
| Embedder | BAAI/bge-small-en-v1.5 | Small (384 dims), strong on retrieval benchmarks |
| Reranker | BAAI/bge-reranker-base | CPU-friendly cross-encoder. Its score also drives the refusal gate. |
| Runtime for both | fastembed (ONNX) | `sentence-transformers` needs PyTorch, and the last PyTorch build for Intel Macs (2.2.2) breaks with current `transformers`. fastembed runs the same BAAI models without torch. |
| Vector DB | Chroma (persistent, cosine) | Local, zero setup |
| Loaders | pypdf, python-pptx, python-docx | One page or slide per record, so citations point to a real page. `unstructured[pdf]` pulls in torch too. |
| Chunking | Own recursive splitter, 500 tokens, 50 overlap | Counted with the embedder's own tokenizer, so no chunk gets silently cut at bge's 512-token limit. |
| Agent loop | Plain Python + Ollama native tool calling | One tool, one decision. About 40 lines I can read top to bottom, no framework to fight. |
| API / UI | FastAPI + Streamlit | Both call the same `ask()` function |
| Public dataset | [The Twelve-Factor App](https://12factor.net) (MIT) | Real engineering guidance our teams use, small enough to check answers by hand |

No OpenAI, Anthropic, Pinecone, Cohere or LangSmith anywhere in `requirements.txt`.

## Configuration

All settings live in `ask_habilelabs/config.py` and can be overridden with environment variables: `LLM_MODEL`, `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`, `RETRIEVE_TOP_K`, `RERANK_TOP_K`, `MIN_RERANK_SCORE`, `MEMORY_TURNS`, `CORPUS_DIR`, `PROJECTS_FILE`.

## Adding documents

Drop PDFs, PPTX, DOCX or Markdown files into `data/corpus/habilelabs/` and run `make ingest`. Ingest wipes and rebuilds the index, so it never duplicates chunks. Add each project to `data/projects.json` so the tool knows about it.
