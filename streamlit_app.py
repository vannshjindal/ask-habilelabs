"""Chat UI. Run with `make demo`. It calls the same ask() function the API uses."""

import streamlit as st

from ask_habilelabs import config
from ask_habilelabs.agent import ask
from ask_habilelabs.memory import ConversationMemory

st.set_page_config(page_title="Ask Habilelabs", page_icon="💬")
st.title("Ask Habilelabs")
st.caption(f"Local RAG over Habilelabs material · LLM: {config.LLM_MODEL} · fully offline")

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
    st.session_state.history = []  # what we show on screen (memory only keeps the last 3 turns)

with st.sidebar:
    if st.button("New chat"):
        st.session_state.memory.clear()
        st.session_state.history = []
    st.markdown("**Try:**\n- What did we do for NBFC X?\n- How long did it take?\n- How should an app store config?\n- Who won the 2018 World Cup?")


def show(entry: dict) -> None:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        result = entry.get("result")
        if result is None:
            return
        for call in result.tool_calls:
            with st.expander(f"🔧 Tool call: {call['name']}({call['arguments']})"):
                st.json(call["result"])
        with st.expander(f"📄 Retrieved chunks ({result.latency_ms / 1000:.1f}s)"):
            for chunk in result.sources:
                st.markdown(f"**{chunk.citation}** · score {chunk.score:.2f}")
                st.text(chunk.text[:500])


for entry in st.session_state.history:
    show(entry)

if question := st.chat_input("Ask about Habilelabs projects, capabilities or the 12-factor guide"):
    user_entry = {"role": "user", "content": question}
    st.session_state.history.append(user_entry)
    show(user_entry)
    with st.spinner("Searching and thinking..."):
        try:
            result = ask(question, st.session_state.memory)
        except ConnectionError:
            st.error("Ollama is not running. Start the Ollama app or run `ollama serve`.")
            st.stop()
    bot_entry = {"role": "assistant", "content": result.answer, "result": result}
    st.session_state.history.append(bot_entry)
    show(bot_entry)
