"""The query flow. One function, ask(), does the whole thing:

  question
    -> 1. retrieve (Chroma top 20 -> reranker top 5)
    -> 2. refusal gate (nothing relevant? refuse without calling the LLM)
    -> 3. build the prompt (system rules + last 3 turns + context + question)
    -> 4. LLM via Ollama, with the get_project tool available (tool-calling loop)
    -> 5. citation check (remove citations that point to chunks we never gave it)
    -> answer + citations + sources + tool calls
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field

import ollama

from ask_habilelabs import config
from ask_habilelabs.memory import ConversationMemory
from ask_habilelabs.prompts import REFUSAL, SYSTEM_PROMPT, USER_TEMPLATE, format_context
from ask_habilelabs.retriever import Chunk, retrieve
from ask_habilelabs.tools import TOOLS, find_mentioned_project, get_project, project_catalog

logger = logging.getLogger("ask_habilelabs")

MAX_TOOL_ROUNDS = 3  # stops a confused model from calling tools forever
BRACKETS = re.compile(r"\[([^\[\]]+)\]")  # anything in [...]; citations look like [source:page]
REFUSAL_MARKERS = ("couldn't find", "could not find", "rather not guess")


@dataclass
class Answer:
    answer: str
    refused: bool
    citations: list[str] = field(default_factory=list)
    sources: list[Chunk] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    latency_ms: int = 0


def ask(question: str, memory: ConversationMemory) -> Answer:
    started = time.perf_counter()

    # 1. Retrieve. For follow-ups like "How long did it take?" the question alone
    #    says nothing, so we search with the previous question glued in front.
    search_query = f"{memory.last_question()} {question}".strip()
    chunks = retrieve(search_query)

    # 2. Refusal gate. If even the best chunk is a poor match and no known project
    #    is mentioned, the answer is not in our corpus: refuse instead of guessing.
    best_score = chunks[0].score if chunks else float("-inf")
    if best_score < config.MIN_RERANK_SCORE and not find_mentioned_project(search_query):
        result = Answer(answer=REFUSAL, refused=True, sources=chunks)
        return _finish(question, memory, result, started)

    # 3. Prompt = system rules + short-term memory + this turn's context and question.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(refusal=REFUSAL, catalog=project_catalog())},
        *memory.messages(),
        {"role": "user", "content": USER_TEMPLATE.format(context=format_context(chunks), question=question)},
    ]

    # 4. LLM + tool-calling loop.
    tool_calls = []
    response = _chat(messages)
    for _ in range(MAX_TOOL_ROUNDS):
        if not response.message.tool_calls:
            break
        messages.append(response.message)
        for call in response.message.tool_calls:
            name, arguments = call.function.name, dict(call.function.arguments)
            output = _run_tool(name, arguments)
            tool_calls.append({"name": name, "arguments": arguments, "result": output})
            messages.append({"role": "tool", "content": json.dumps(output), "tool_name": name})
        response = _chat(messages)

    # 5. Citation check.
    text, citations = _keep_valid_citations(response.message.content.strip(), chunks, tool_calls)
    refused = any(marker in text.lower() for marker in REFUSAL_MARKERS)
    result = Answer(answer=text, refused=refused, citations=citations, sources=chunks, tool_calls=tool_calls)
    return _finish(question, memory, result, started)


def _chat(messages: list) -> ollama.ChatResponse:
    return ollama.chat(
        model=config.LLM_MODEL,
        messages=messages,
        tools=[get_project],
        options={"temperature": 0},  # same question -> same answer, which keeps evals stable
    )


def _run_tool(name: str, arguments: dict) -> dict:
    """Only run tools from our allow-list, and never let a bad call crash the request."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"Unknown tool '{name}'. Allowed: {list(TOOLS)}"}
    try:
        return tool(**arguments)
    except TypeError as exc:  # the model sent wrong or missing arguments
        return {"error": f"Bad arguments for {name}: {exc}"}


def _keep_valid_citations(text: str, chunks: list[Chunk], tool_calls: list[dict]) -> tuple[str, list[str]]:
    """Remove any [source:page] that is not one of the retrieved chunks (the model made it up).

    Small models sometimes merge citations, like [a.md:1, b.md:2]; those are split and checked one by one.
    """
    allowed = {(c.source, c.page) for c in chunks}
    valid: list[str] = []

    def check(match: re.Match) -> str:
        parts = [p.strip() for p in re.split(r"[;,]", match.group(1))]
        if not all(":" in p for p in parts):
            return match.group(0)  # ordinary brackets, not a citation
        kept = []
        for part in parts:
            source, page = (s.strip() for s in part.split(":", 1))
            if (source, page) in allowed or (source == "get_project" and tool_calls):
                kept.append(f"[{source}:{page}]")
            else:
                logger.warning("Dropped invented citation [%s]", part)
        valid.extend(c for c in kept if c not in valid)
        return " ".join(kept)

    return BRACKETS.sub(check, text), valid


def _finish(question: str, memory: ConversationMemory, result: Answer, started: float) -> Answer:
    result.latency_ms = int((time.perf_counter() - started) * 1000)
    memory.add_turn(question, result.answer)
    logger.info(
        "question=%r refused=%s top_score=%.2f tools=%s citations=%s latency_ms=%d",
        question, result.refused, result.sources[0].score if result.sources else float("nan"),
        [t["name"] for t in result.tool_calls], result.citations, result.latency_ms,
    )
    return result
