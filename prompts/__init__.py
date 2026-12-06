"""Prompts des agents, rangés dans des fichiers .txt pour être lus et modifiés facilement."""
from functools import cache
from pathlib import Path


@cache
def load(name: str) -> str:
    """Texte du prompt prompts/<name>.txt (sans le retour à la ligne final)."""
    return (Path(__file__).parent / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n")
