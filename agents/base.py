"""Ce que les 4 agents du système multi-agent ont en commun.

Chaque agent a : un nom, un rôle, son propre LLM (modèle + quota), et un accès aux
ressources partagées de la mission (Workspace). Les agents ne s'appellent jamais
directement : ils lisent et écrivent l'état partagé du graphe, et s'adressent des
messages (handoff) que le graphe utilise pour choisir l'agent suivant.
"""
from dataclasses import dataclass, field

from core import config
from core.exceptions import MalformedLLMResponse
from core.logging import EventCallback
from services.browser.scraper import ScrapeSession
from services.extraction.llm import LLMClient


@dataclass
class Workspace:
    """Ressources partagées par les agents pendant une mission."""
    options: dict                       # réglages donnés par l'utilisateur (interface)
    session: ScrapeSession | None = None  # créée par le Navigateur quand la mission est connue
    cache: dict = field(default_factory=dict)  # ex : taux de change lus une seule fois


class BaseAgent:
    name = "Agent"
    icon = "🤖"

    def __init__(self, workspace: Workspace, on_event: EventCallback, model: str = config.MODEL):
        self.ws = workspace
        self.on_event = on_event
        self.llm = LLMClient(on_event, model=model)

    def message(self, to: str, content: str) -> dict:
        """Message adressé à un autre agent : affiché en direct et gardé dans l'état."""
        self.on_event("agent", f"{self.icon} {self.name} → {to} : {content}")
        return {"from": self.name, "to": to, "content": content}

    def ask(self, system: str, user: str, tool: dict, attempts: int = 2) -> dict | None:
        """Appel au LLM avec réponse structurée ; None si la réponse reste inutilisable."""
        for attempt in range(1, attempts + 1):
            try:
                return self.llm([{"role": "system", "content": system},
                                 {"role": "user", "content": user}], tool=tool)
            except MalformedLLMResponse as e:
                again = ", nouvel essai" if attempt < attempts else ""
                self.on_event("warning", f"{self.name} : réponse du modèle mal formée ({e}){again}.")
        return None


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Schéma d'un outil au format « function calling » (OpenAI / Groq)."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}
