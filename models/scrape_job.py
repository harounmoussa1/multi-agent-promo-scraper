"""Résultats d'une exécution et statistiques calculées par le code."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MultiAgentResult:
    """Résultat du système multi-agent (scraping d'un site ou comparaison de prix)."""
    mission: str                       # "scrape" ou "compare"
    items: list[dict]                  # produits (scrape) ou offres triées (compare)
    pages_visited: list[str]
    report: str                        # rapport rédigé par le Contrôleur qualité
    messages: list[dict]               # échanges entre agents : {"from", "to", "content"}
    currency: str | None = None        # devise d'affichage (compare)
    stats: dict = field(default_factory=dict)
    json_path: Path | None = None
    csv_path: Path | None = None
    errors: list[str] = field(default_factory=list)


def compute_stats(products: list[dict]) -> dict:
    """Statistiques calculées par le code (plus fiables que celles d'un LLM)."""
    priced = [p for p in products if p.get("price") is not None]
    rated = [p for p in products if p.get("rating") is not None]
    stats = {"count": len(products)}
    if priced:
        cheapest = min(priced, key=lambda p: p["price"])
        priciest = max(priced, key=lambda p: p["price"])
        stats["min_price"] = (cheapest["price"], cheapest["name"])
        stats["max_price"] = (priciest["price"], priciest["name"])
        stats["avg_price"] = round(sum(p["price"] for p in priced) / len(priced), 2)
        stats["currency"] = priced[0].get("currency") or ""
    if rated:
        best = max(rated, key=lambda p: (p["rating"], p.get("reviews_count") or 0))
        stats["best_rated"] = (best["name"], best["rating"], best.get("reviews_count"))
    return stats
