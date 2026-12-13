"""Run the golden set through the bot and write a report.

    python -m evals.run_evals            # rule-based checks (the pass/fail score)
    python -m evals.run_evals --judge    # also ask the local LLM to grade each answer

A case passes when every check that applies to it passes:
  - refuse:       out-of-scope questions must be refused, in-scope ones must not
  - source:       the answer cites the expected document
  - tool:         the expected tool was called
  - must_include: each keyword appears in the answer (case-insensitive)
"""

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import ollama

from ask_habilelabs import config
from ask_habilelabs.agent import Answer, ask
from ask_habilelabs.memory import ConversationMemory

EVAL_DIR = Path(__file__).parent
REPORT_DIR = EVAL_DIR / "reports"

JUDGE_PROMPT = """You are grading a Q&A bot. Reply with one word: PASS or FAIL.
PASS means the answer is relevant to the question and agrees with the expected facts.

Question: {question}
Expected: {expected}
Answer: {answer}"""


def check(case: dict, result: Answer) -> list[str]:
    """Return the list of failed checks (empty list = pass)."""
    expected, answer = case["expected"], result.answer.lower()
    if expected["refuse"]:
        return [] if result.refused else ["should have refused"]

    failures = []
    if result.refused:
        failures.append("refused an in-scope question")
    if expected.get("source") and not any(expected["source"] in c for c in result.citations):
        failures.append(f"did not cite {expected['source']}")
    if expected.get("tool") and expected["tool"] not in [t["name"] for t in result.tool_calls]:
        failures.append(f"did not call {expected['tool']}")
    # Match keywords at the start of a word, so "one" doesn't match "someone" and "7" doesn't match "2017".
    failures += [
        f"missing '{word}'" for word in expected.get("must_include", [])
        if not re.search(rf"(?<![\w.]){re.escape(word.lower())}", answer)
    ]
    return failures


def judge(case: dict, result: Answer) -> str:
    prompt = JUDGE_PROMPT.format(question=case["question"], expected=json.dumps(case["expected"]), answer=result.answer)
    reply = ollama.chat(model=config.LLM_MODEL, messages=[{"role": "user", "content": prompt}], options={"temperature": 0})
    return "PASS" if "PASS" in reply.message.content.upper() else "FAIL"


def run(use_judge: bool) -> dict:
    cases = json.loads((EVAL_DIR / "golden_set.json").read_text())
    rows = []
    for case in cases:
        memory = ConversationMemory()  # every case starts a fresh session
        for earlier_question in case["history"]:
            ask(earlier_question, memory)
        result = ask(case["question"], memory)
        failures = check(case, result)
        rows.append({
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "passed": not failures,
            "failures": failures,
            "answer": result.answer,
            "citations": result.citations,
            "tools": [t["name"] for t in result.tool_calls],
            "latency_ms": result.latency_ms,
            "judge": judge(case, result) if use_judge else None,
        })
        print(f"{'PASS' if not failures else 'FAIL'}  {case['id']}  {case['question']}  {'; '.join(failures)}")

    by_category = defaultdict(lambda: [0, 0])
    for row in rows:
        by_category[row["category"]][0] += row["passed"]
        by_category[row["category"]][1] += 1

    return {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": config.LLM_MODEL,
        "pass_rate": sum(r["passed"] for r in rows) / len(rows),
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "by_category": {name: f"{p}/{t}" for name, (p, t) in by_category.items()},
        "rows": rows,
    }


def write_reports(report: dict) -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "eval_report.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# Eval report",
        "",
        f"- Run at: {report['run_at']}",
        f"- Model: `{report['model']}`",
        f"- **Pass rate: {report['pass_rate']:.0%} ({report['passed']}/{report['total']})**",
        f"- By category: {', '.join(f'{k} {v}' for k, v in report['by_category'].items())}",
        "",
        "| ID | Category | Question | Result | Why it failed | Tools | Citations | Judge | Latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['id']} | {r['category']} | {r['question']} | {'✅' if r['passed'] else '❌'} | "
            f"{'; '.join(r['failures'])} | {', '.join(r['tools'])} | {' '.join(r['citations'])} | "
            f"{r['judge'] or '-'} | {r['latency_ms'] / 1000:.1f}s |"
        )
    (REPORT_DIR / "eval_report.md").write_text("\n".join(lines) + "\n")
    print(f"\nPass rate: {report['pass_rate']:.0%}  ->  {REPORT_DIR / 'eval_report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", action="store_true", help="also grade answers with the local LLM")
    write_reports(run(parser.parse_args().judge))
