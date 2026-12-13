"""REST API (FastAPI). Run with `make api`, then open http://localhost:8000/docs.

    curl -s localhost:8000/ask -H 'Content-Type: application/json' \
         -d '{"question": "What did we do for NBFC X?", "session_id": "demo"}'
"""

import logging

import ollama
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ask_habilelabs import config
from ask_habilelabs.agent import Answer, ask
from ask_habilelabs.memory import ConversationMemory
from ask_habilelabs.tools import get_project

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Ask Habilelabs", description="Cited Q&A over Habilelabs material, running fully local.")

# shortcut: memory lives in this process and is lost on restart; use Redis if this ever runs on a server
_sessions: dict[str, ConversationMemory] = {}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    session_id: str = Field(default="default", min_length=1, max_length=100)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": config.LLM_MODEL}


@app.post("/ask")
def ask_question(request: AskRequest) -> Answer:
    memory = _sessions.setdefault(request.session_id, ConversationMemory())
    try:
        return ask(request.question, memory)
    except ConnectionError:
        raise HTTPException(503, "Ollama is not running. Start the Ollama app or run `ollama serve`.")
    except ollama.ResponseError as exc:
        raise HTTPException(502, f"Ollama error: {exc.error}")


@app.delete("/sessions/{session_id}")
def reset_session(session_id: str) -> dict:
    _sessions.pop(session_id, None)
    return {"session_id": session_id, "cleared": True}


@app.get("/projects/{project_id}")
def read_project(project_id: str) -> dict:
    """The mock projects API, exposed directly so you can curl it."""
    project = get_project(project_id)
    if "error" in project:
        raise HTTPException(404, project["error"])
    return project
