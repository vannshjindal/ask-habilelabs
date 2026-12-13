# Reflection

## Results

<!-- Fill this in from evals/reports/eval_report.md after `make eval` on the real corpus. Use the real numbers. -->

- Eval pass rate: **__%** (__/20) with `qwen2.5:3b`
- By category: easy __, medium __, tool __, memory __, out_of_scope __
- Top 3 failures and what I changed: __

## What surprised me

**The setup was harder than the RAG part.** I'm on an Intel Mac. The recommended `sentence-transformers` install pulled PyTorch 2.2.2, which is the last build for Intel Macs, and the current `transformers` crashed on import with it. Then `chromadb` failed to install because the newest `bcrypt` has no prebuilt wheel for my machine. I moved the embedder and reranker to `fastembed`, which runs the same BAAI models on ONNX without torch, and pinned `bcrypt==4.3.0`. Lesson: pin your versions, and try a clean install on the weakest laptop in the team, not your own.

**The reranker earns its place.** With vector search alone, the right document was the top result for 8 of 13 in-scope eval questions. After reranking the top 20 with `bge-reranker-base`, it was 12 of 13. The cost is a ~1 GB model download and a bit of CPU time per question.

**The reranker score is a good "do I know this?" signal.** I didn't want a small 3B model to be the only thing deciding when to refuse. When I printed the best reranker score per question, every in-scope question scored -0.2 or higher and every out-of-scope one scored -4.5 or lower. So I added a refusal gate at -2.0 that answers "I couldn't find that" without calling the LLM at all. It's faster, and the model never gets the chance to make something up. One honest caveat: I tuned that threshold on the same 20 questions I score against, so it's probably a bit optimistic. With more time I'd hold out a separate set of questions to check it. `python -m evals.retrieval_check` reproduces both numbers in this section.

**Follow-ups break retrieval, not just the prompt.** "How long did it take?" contains nothing to search for. Prepending the previous question to the search query fixed it with one line of code.

**Chunk size is tied to the embedder.** bge-small reads at most 512 tokens and silently drops the rest. I count chunk size with the embedder's own tokenizer, so a "500-token chunk" really is 500 tokens for the model that embeds it.

## What I'd do differently

- Write the eval set on day 1, not day 5. It's what told me the refusal gate was needed.
- Compare the 3B and 8B models on the same eval set, on a machine that can run the 8B one at a usable speed.
- Keep the agent loop framework-free for as long as it has one tool. I could explain every line in review, which I couldn't have done with a framework's agent class.

## What I'd productionize

1. **Query rewriting** instead of gluing the previous question onto the search. A small LLM call that turns "How long did it take?" into "How long did the NBFC X lending project take?" is cleaner.
2. **Hybrid search (BM25 + vectors).** Project IDs like `HL-001` and client names are exact-match terms that embeddings handle poorly.
3. **Langfuse tracing** on every request (the log line in `agent.py` already records the fields I'd tag).
4. **Real projects API** behind `get_project`, called with the user's own token so the bot only shows projects they're allowed to see.
5. **Evals in CI**, so a prompt or chunking change can't merge if the pass rate drops.
