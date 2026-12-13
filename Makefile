# One-command run:  make run   (= setup + ingest + demo)
PY := .venv/bin/python
LLM_MODEL ?= qwen2.5:3b
export LLM_MODEL

.PHONY: run setup ingest demo api eval test clean

run: setup ingest demo

setup:
	test -d .venv || python3.11 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt
	ollama pull $(LLM_MODEL)

ingest:
	$(PY) -m ask_habilelabs.ingest --show 3

demo:
	$(PY) -m streamlit run streamlit_app.py

api:
	$(PY) -m uvicorn ask_habilelabs.api:app --reload --port 8000

eval:
	$(PY) -m evals.run_evals

test:
	$(PY) -m pytest -q

clean:
	rm -rf .chroma
