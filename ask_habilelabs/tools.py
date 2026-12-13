"""Tools the LLM is allowed to call.

get_project() is a mock of an internal "projects API": it reads data/projects.json.
Swapping it for a real HTTP call later only changes the body of this function.
"""

import json
import re

from ask_habilelabs import config


def _load_projects() -> list[dict]:
    return json.loads(config.PROJECTS_FILE.read_text())


def _names(project: dict) -> list[str]:
    return [project["project_id"], project["name"], project["client"], *project.get("aliases", [])]


def get_project(project_id: str) -> dict:
    """Get the structured record of one Habilelabs project: client, duration, team size, tech stack, status and outcomes.

    Args:
        project_id: The project ID (for example "HL-001") or the client / project name (for example "NBFC X").
    """
    wanted = project_id.strip().lower()
    for project in _load_projects():
        if wanted in (name.lower() for name in _names(project)):
            return {key: value for key, value in project.items() if key != "aliases"}
    return {
        "error": f"No project found for '{project_id}'.",
        "known_projects": [f"{p['project_id']} ({p['name']})" for p in _load_projects()],
    }


def find_mentioned_project(text: str) -> str | None:
    """Return the project_id if the text names a known project, else None."""
    for project in _load_projects():
        for name in _names(project):
            if re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
                return project["project_id"]
    return None


def project_catalog() -> str:
    """One line per project, so the LLM knows which IDs exist."""
    return "\n".join(f"- {p['project_id']}: {p['name']} (client: {p['client']})" for p in _load_projects())


# The registry the agent uses to run a tool call by name.
TOOLS = {"get_project": get_project}
