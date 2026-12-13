# Project walkthrough: how Ask Habilelabs works, file by file

Read this once with the code open next to it. By the end you should be able to explain any line, answer review questions, and run the demo without notes.

## The 30-second pitch

> "Ask Habilelabs is a local Q&A bot over our case studies, decks and the Twelve-Factor guide. You ask a question, it finds the five most relevant chunks, and a local LLM answers only from those chunks with a citation for every fact. If nothing relevant is found, it refuses instead of guessing. For project questions like duration or team size it calls a `get_project` tool, and it remembers the last three turns so follow-ups work. It's fully open source, runs on a laptop, and I measure it with a 20-question eval set."

## The big picture

There are two flows, and every file belongs to one of them (or both).

**Ingest flow** (run once, and again whenever documents change):
`data/corpus/` → `ingest.load_pages()` → `ingest.split_text()` → `models.embed_passages()` → `vector_store` (Chroma on disk)

**Query flow** (every question):
`streamlit_app.py` or `api.py` → `agent.ask()` → `retriever.retrieve()` → refusal gate → prompt from `prompts.py` + `memory.py` → Ollama LLM ⇄ `tools.get_project()` → citation check → answer

## File by file

### `config.py`: all the knobs
Every number that matters lives here, and each can be overridden with an environment variable (the twelve-factor "config in the environment" rule, which is also in our corpus). Know these four:

| Setting | Value | Why |
|---|---|---|
| `CHUNK_SIZE_TOKENS` | 500 | bge-small reads at most 512 tokens; anything longer is silently cut off |
| `CHUNK_OVERLAP_TOKENS` | 50 | ~10% overlap, so a sentence cut at a chunk boundary still appears whole in one of them |
| `RETRIEVE_TOP_K` → `RERANK_TOP_K` | 20 → 5 | cast a wide net cheaply, then pick carefully |
| `MIN_RERANK_SCORE` | -2.0 | below this, "we don't have this in the corpus" (see the refusal gate) |

### `ingest.py`: turning files into searchable chunks
1. **`load_pages(path)`** returns a list of `(page, text)` pairs. A PDF gives one per page and a deck one per slide. This is what makes `[case_study.pdf:3]` citations possible: page numbers are captured at load time and never lost.
2. **`split_text()`** is the recursive chunker. `_split_into_pieces()` tries to cut on the biggest boundary first (blank line = paragraph). Only if a piece is still over 500 tokens does it try a smaller one (newline, then sentence, then word). Then `split_text` packs pieces into chunks up to 500 tokens, and when it starts a new chunk it carries the last ~50 tokens over. That's the overlap.
3. **`ingest()`** embeds every chunk and stores it in Chroma with metadata `source`, `page`, `chunk_id`. It wipes the collection first (`reset=True`), so running it twice never duplicates anything.

Tokens are counted with the embedder's own tokenizer (`models.count_tokens`), not by counting words. "500 tokens" means 500 tokens to the model that reads them.

### `models.py`: the three local models
- **Tokenizer**: splits text into the model's tokens; used only to measure chunk size.
- **Embedder** (`bge-small-en-v1.5`) turns text into a vector of 384 numbers. Similar meaning gives nearby vectors. Queries get an extra instruction prefix (`BGE_QUERY_INSTRUCTION`) because that's how bge was trained: questions and documents are phrased differently, and the prefix helps match them.
- **Reranker** (`bge-reranker-base`) is a *cross-encoder*: it reads the question and a chunk *together* and outputs one relevance score. More accurate than comparing vectors, but too slow to run on every chunk. That's why it only reranks the top 20.

All three are wrapped in `@lru_cache`, so they load once per process, not once per question. They run on **fastembed** (ONNX), not PyTorch. That's the Intel Mac fix described in REFLECTION.md.

### `vector_store.py`: Chroma
Opens a persistent Chroma collection in `.chroma/` using cosine distance. `embedding_function=None` because we always pass our own vectors, so Chroma never downloads its own model.

### `retriever.py`: finding the right chunks
- **`query_topk(query, k)`**: embed the question, ask Chroma for the k nearest chunks. Chroma returns *distance*, and `1 - distance` turns it into similarity.
- **`retrieve(query)`**: `query_topk(k=20)`, score all 20 with the reranker, sort, keep the best 5.
- **`Chunk`** dataclass, whose `.citation` property gives `[source:page]`.

Measured on our eval set: vector search alone put the right document first for 8 of 13 questions, and with reranking it's 12 of 13. Reproduce it with `python -m evals.retrieval_check`.

### `tools.py`: the `get_project` tool
- **`get_project(project_id)`**: looks up `data/projects.json` by ID, name, client or alias (case-insensitive). Unknown ID returns an `error` plus the list of valid projects, so the model can recover.
- The **docstring and type hints are the tool's schema.** The Ollama client turns the function into a JSON tool definition automatically: name, description, and the `project_id: string` parameter with its description. Changing the docstring changes what the LLM sees.
- **`find_mentioned_project(text)`** is used by the refusal gate so we never refuse a question that names a real project.
- **`project_catalog()`** puts the list of project IDs in the system prompt, so the model knows that "NBFC X" means `HL-001`.
- **`TOOLS`** is the allow-list. The agent only runs functions in this dict.

### `memory.py`: short-term memory
A `deque(maxlen=6)` holds 3 turns of user + assistant messages. When a 4th turn is added, the oldest drops out automatically. `last_question()` is used to improve retrieval for follow-ups.

### `prompts.py`: what the LLM is told
The system prompt has 5 rules: answer only from context/tool, cite every fact, use the exact refusal sentence if the answer isn't there, call `get_project` for project questions, and keep it short. The user message puts the 5 chunks under `CONTEXT:`, each headed with its `[source:page]`, then the `QUESTION:`. The model copies the citation tags from those headers.

### `agent.py`: `ask()`, the heart of it
Read it top to bottom; the comments are numbered 1–5:

1. **Retrieve.** Search with `previous question + this question`. Without this, "How long did it take?" retrieves nothing useful.
2. **Refusal gate.** If the best reranker score < -2.0 and no known project is mentioned, return the refusal straight away. The LLM isn't called at all, so it can't hallucinate.
3. **Build messages:** `[system prompt] + [last 3 turns] + [context + question]`.
4. **Tool loop.** Call the LLM with `tools=[get_project]`. If the reply contains `tool_calls`, run each one through `_run_tool` (allow-list + catches bad arguments), append the result as a `role: "tool"` message, and call the LLM again. At most 3 rounds. `temperature: 0` keeps answers repeatable, which keeps evals stable.
5. **Citation check.** `_keep_valid_citations` removes any `[source:page]` that isn't one of the 5 chunks we actually sent. A model that invents a source gets caught here. If the model merges citations like `[a.md:1, b.md:2]`, they are split and each one is checked. Brackets without a colon, like `[sic]`, are left alone.

Finally `_finish()` saves the turn to memory, records latency and logs one line with the question, refused flag, top score, tools, citations and latency.

### `api.py`: the REST API
FastAPI app. `POST /ask` takes `{question, session_id}`. Sessions are a dict of `session_id → ConversationMemory`. Pydantic validates input (empty question → 422, over 1,000 characters → 422). If Ollama isn't running you get a clear 503 instead of a stack trace. `GET /projects/{id}` exposes the mock projects API, and `/docs` gives free Swagger docs.

### `streamlit_app.py`: the chat UI
Calls the same `ask()`. Keeps a `ConversationMemory` in `st.session_state` so it survives Streamlit's reruns. Expanders under each answer show the tool call and the retrieved chunks with scores, which is useful in a demo to *prove* the citations are real.

### `evals/`
- `golden_set.json` has 20 cases, each with `question`, optional `history` (earlier questions for memory tests) and `expected`: `refuse`, `source`, `tool`, `must_include`.
- `run_evals.py` runs every case in a fresh session, applies `check()`, and writes `reports/eval_report.md` + `.json`. Keywords match at the start of a word, so "one" doesn't pass on "someone". `--judge` adds an LLM-as-judge column.
- `retrieval_check.py` tests retrieval alone, without the LLM: reranker vs no reranker, and the score gap that sets the refusal threshold.

### `tests/test_core.py`
Fast unit tests that need no models or Ollama: chunk size and overlap, memory dropping old turns, tool lookup, citation removal, and the full `ask()` loop with a fake LLM that makes a tool call.

## Demo script (Day 5, ~5 minutes)

Open `make demo`, and keep the "Retrieved chunks" expander open as you go.

| # | Type | Question | Point out |
|---|---|---|---|
| 1 | Factual | How should a twelve-factor app store config? | Citation `[config.md:1]`; open the chunks expander to show it's real |
| 2 | Company | What did we do for NBFC X? | Cited case-study page |
| 3 | Memory + tool | How long did it take? | No project named, but memory resolves it; tool call expander shows `get_project` |
| 4 | Tool | What is the team size on project HL-001? | Structured JSON record from the tool |
| 5 | Refuse | Who won the 2018 FIFA World Cup? | Instant refusal; explain the reranker-score gate |

Then show `evals/reports/eval_report.md`: the pass rate, the by-category split, and one failure plus how you'd fix it.

## Questions reviewers are likely to ask

**Why not LangChain or LlamaIndex?** The brief allows "a simple function-calling loop". With one tool, the loop is ~40 lines and I can explain every one. I'd move to LangGraph when there are several tools or a human-approval step.

**Why fastembed instead of sentence-transformers?** Same BAAI models, but it runs on ONNX instead of PyTorch. PyTorch's last Intel Mac build (2.2.2) crashes with current `transformers`. It's also a smaller install and fast on CPU.

**What's the difference between the embedder and the reranker?** The embedder (bi-encoder) turns question and chunk into vectors *separately*, so chunk vectors can be precomputed and search is instant. The reranker (cross-encoder) reads them *together*: more accurate, but it has to run per pair at question time. So we use the cheap one for 20 candidates and the accurate one to choose 5.

**Why 500 tokens?** It fits bge-small's 512-token window, and it's big enough to hold a full section of a case study.

**Why is the refusal threshold -2.0?** The reranker gives logits, not probabilities. On the eval set every in-scope question scored ≥ -0.2 and every out-of-scope one ≤ -4.5, so -2.0 sits in the gap. It's configurable with `MIN_RERANK_SCORE` and should be re-checked when the corpus changes. Be upfront that it was tuned on the same questions it's scored on; a held-out set is the next step.

**How do follow-ups work?** Two places: the last 3 turns go into the prompt, so the LLM knows what "it" means, and the previous question is added to the search query, so retrieval finds the right chunks.

**How do you stop it making things up?** Three layers: the prompt rules, the refusal gate before the LLM, and the citation check after it.

**Why `temperature: 0`?** The same question gets the same answer, so eval results are repeatable and a change in pass rate means the code changed, not luck.

**What would you change for production?** Query rewriting for follow-ups, hybrid BM25 + vector search for exact IDs, Langfuse tracing, a real projects API called with the user's own token, Redis for session memory, and evals in CI. See REFLECTION.md and the one-pager.

## Glossary

- **Chunk**: a ~500-token piece of a document; the unit we search over and cite.
- **Embedding**: a list of numbers representing meaning; similar text gives similar vectors.
- **Cosine similarity**: how closely two vectors point the same way (1 = same direction).
- **Vector DB (Chroma)**: stores vectors and finds the nearest ones to a query vector fast.
- **Reranker / cross-encoder**: a model that scores (question, chunk) pairs directly.
- **RAG**: Retrieval-Augmented Generation: fetch relevant text, then have the LLM answer from it.
- **Tool calling**: the LLM replies with "call `get_project` with `HL-001`" instead of text; our code runs it and feeds back the result.
- **Golden set**: hand-written questions with known correct behaviour, used to measure the bot.
