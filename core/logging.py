"""Suivi de l'avancement : chaque module reçoit une fonction on_event(kind, text).

kind = "tool" (action), "text" (message d'un agent), "warning" (problème non bloquant)
ou "agent" (message d'un agent à un autre, système multi-agent).
"""
from typing import Callable

EventCallback = Callable[[str, str], None]

ICONS = {"tool": "🔧", "text": "🦙", "warning": "⚠️", "agent": "🤝"}


def print_event(kind: str, text: str) -> None:
    """on_event par défaut : affiche dans le terminal."""
    print(f"{ICONS.get(kind, '•')} {text}")
