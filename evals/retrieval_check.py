"""Retrieval-only check over the golden set. No LLM needed, runs in seconds.

    python -m evals.retrieval_check

Answers two questions:
  1. Does the reranker help? Rank of the expected document with vector search only vs after reranking.
  2. Where should MIN_RERANK_SCORE sit? Best reranker score for in-scope vs out-of-scope questions.
     Re-run this whenever the corpus changes and re-tune the threshold.
"""

import json
from pathlib import Path

from ask_habilelabs.retriever import query_topk, retrieve


def rank(sources: list[str], wanted: str) -> int | None:
    return sources.index(wanted) + 1 if wanted in sources else None


def main() -> None:
    cases = json.loads((Path(__file__).parent / "golden_set.json").read_text())
    top1_vector = top1_reranked = with_source = 0
    in_scope_scores, out_of_scope_scores = [], []

    print(f"{'id':<4} {'best score':>10}  {'scope':<12} {'vector rank':>11} {'reranked rank':>13}")
    for case in cases:
        query = " ".join(case["history"][-1:] + [case["question"]])  # same search query the agent builds
        reranked = retrieve(query)
        best = reranked[0].score
        wanted = case["expected"].get("source")
        vector_rank = reranked_rank = None
        if wanted:
            vector_rank = rank([c.source for c in query_topk(query, k=5)], wanted)
            reranked_rank = rank([c.source for c in reranked], wanted)
            with_source += 1
            top1_vector += vector_rank == 1
            top1_reranked += reranked_rank == 1
        scope = "out_of_scope" if case["expected"]["refuse"] else ("in_scope" if wanted else "tool_only")
        if scope == "in_scope":
            in_scope_scores.append(best)
        elif scope == "out_of_scope":
            out_of_scope_scores.append(best)
        print(f"{case['id']:<4} {best:>10.2f}  {scope:<12} {vector_rank or '-':>11} {reranked_rank or '-':>13}")

    print(f"\nExpected document ranked #1: vector only {top1_vector}/{with_source}, reranked {top1_reranked}/{with_source}")
    print(f"Lowest in-scope score (questions with an expected document): {min(in_scope_scores):.2f}")
    print(f"Highest out-of-scope score:                                  {max(out_of_scope_scores):.2f}")
    print("tool_only questions can score low on purpose: the gate lets them through because they name a project.")


if __name__ == "__main__":
    main()
