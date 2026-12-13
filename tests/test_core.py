"""Fast unit tests. No models, no Ollama needed: run with `make test`."""

from ask_habilelabs.agent import Answer, _keep_valid_citations
from ask_habilelabs.ingest import split_text
from ask_habilelabs.memory import ConversationMemory
from ask_habilelabs.retriever import Chunk
from ask_habilelabs.tools import find_mentioned_project, get_project


def count_words(text: str) -> int:  # stand-in tokenizer: 1 word = 1 token
    return len(text.split())


def test_split_text_respects_size_and_overlaps():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(10))
    chunks = split_text(text, count_words, chunk_size=100, overlap=40)
    assert len(chunks) > 1
    assert all(count_words(c) <= 100 for c in chunks)
    assert chunks[0].split("Paragraph")[-1] in chunks[1]  # last paragraph of chunk 1 repeats in chunk 2


def test_split_text_skips_empty_pages():
    assert split_text("   ", count_words, chunk_size=100, overlap=10) == []


def test_memory_keeps_only_last_three_turns():
    memory = ConversationMemory(max_turns=3)
    for i in range(5):
        memory.add_turn(f"q{i}", f"a{i}")
    assert [m["content"] for m in memory.messages()] == ["q2", "a2", "q3", "a3", "q4", "a4"]
    assert memory.last_question() == "q4"


def test_get_project_by_id_name_and_unknown():
    assert get_project("HL-001")["client"] == "NBFC X"
    assert get_project("nbfc x")["project_id"] == "HL-001"
    assert "error" in get_project("HL-999")
    assert find_mentioned_project("How long did the NBFC X work take?") == "HL-001"
    assert find_mentioned_project("Who won the World Cup?") is None


def test_invented_citations_are_removed():
    chunks = [Chunk(text="...", source="config.md", page="1", chunk_id="config.md:1:0", score=5.0)]
    text, citations = _keep_valid_citations("Use env vars [config.md:1] and YAML [made-up.pdf:9].", chunks, [])
    assert citations == ["[config.md:1]"]
    assert "made-up.pdf" not in text


def test_merged_citations_are_split_and_checked():
    chunks = [Chunk(text="...", source=s, page="1", chunk_id=f"{s}:1:0", score=5.0) for s in ("a.md", "b.md")]
    text, citations = _keep_valid_citations("Fact [a.md:1, b.md:1; fake.md:2]. Not a citation [sic].", chunks, [])
    assert citations == ["[a.md:1]", "[b.md:1]"]
    assert text == "Fact [a.md:1] [b.md:1]. Not a citation [sic]."


def test_eval_keywords_match_whole_words_only():
    from evals.run_evals import check

    case = {"expected": {"refuse": False, "must_include": ["one", "7"]}}
    good = Answer(answer="One codebase, team of 7 [x.md:1].", refused=False)
    bad = Answer(answer="Someone did it in 2017.", refused=False)
    assert check(case, good) == []
    assert check(case, bad) == ["missing 'one'", "missing '7'"]


def test_agent_runs_tool_and_remembers(monkeypatch):
    """The whole ask() flow with a fake LLM: tool call first, then a cited answer."""
    import ollama
    from ask_habilelabs import agent

    chunk = Chunk(text="NBFC X lending platform", source="nbfc.md", page="1", chunk_id="nbfc.md:1:0", score=4.0)
    tool_call = ollama.Message.ToolCall(
        function=ollama.Message.ToolCall.Function(name="get_project", arguments={"project_id": "HL-001"})
    )
    replies = iter([
        ollama.ChatResponse(message=ollama.Message(role="assistant", content="", tool_calls=[tool_call])),
        ollama.ChatResponse(message=ollama.Message(role="assistant", content="It took 6.5 months [get_project:HL-001].")),
    ])
    monkeypatch.setattr(agent, "retrieve", lambda query: [chunk])
    monkeypatch.setattr(agent, "_chat", lambda messages: next(replies))

    memory = ConversationMemory()
    result = agent.ask("How long did NBFC X take?", memory)

    assert result.tool_calls[0]["result"]["duration"] == "6.5 months"
    assert result.citations == ["[get_project:HL-001]"]
    assert not result.refused
    assert memory.last_question() == "How long did NBFC X take?"
