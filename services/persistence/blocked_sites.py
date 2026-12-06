"""Mémoire des sites qui refusent les robots (erreur 401 ou 403), d'une exécution à l'autre.

Le comparateur ne leur donne plus de place dans sa liste de boutiques : il respecte leur refus
et garde ses visites pour les sites qui acceptent. Un site est réessayé après BLOCK_DAYS jours
(supprimer output/blocked_sites.json remet tout à zéro).
"""
import json
from datetime import date, timedelta

from core import config

PATH = config.OUTPUT_DIR / "blocked_sites.json"
BLOCK_DAYS = 30


def _read() -> dict[str, str]:
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load() -> set[str]:
    """Sites bloqués il y a moins de BLOCK_DAYS jours."""
    limit = (date.today() - timedelta(days=BLOCK_DAYS)).isoformat()
    return {site for site, day in _read().items() if str(day) >= limit}


def add(site: str) -> None:
    data = _read()
    data[site] = date.today().isoformat()
    try:
        PATH.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        pass  # la mémoire est un confort : son absence ne doit pas bloquer la mission
