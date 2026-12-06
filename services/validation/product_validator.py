"""Validation des produits : format (Pydantic) + garde-fou anti-hallucination.

Le garde-fou compare chaque produit au texte des pages réellement lues :
le nom doit y être écrit, l'URL doit être le lien de CE produit, le prix celui affiché à côté.
"""
import json

from pydantic import ValidationError

from models.product import PRICE_RE, Product, _to_number


def as_product_list(value) -> list:
    """Le modèle envoie parfois la liste sous forme de texte JSON, ou un seul objet."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else []


def verify_product(p: Product, page_texts: list[str], price_map: dict[str, set[float]]) -> str | None:
    """Vérifie qu'un produit correspond vraiment à une page lue.
    Renvoie la raison du refus, ou None si tout est cohérent."""
    pages_with_name = [t for t in page_texts if p.name in t]
    if not pages_with_name:
        return "ce nom n'apparaît sur aucune page lue (produit inventé ?)"
    if not p.url:
        return None
    link = f"[{p.name}]({p.url})"
    text = next((t for t in pages_with_name if link in t), None)
    if text is None:  # le nom existe, mais pas avec ce lien
        if any(p.url in t for t in page_texts):
            return "cette URL est celle d'un autre produit"
        return f"l'URL {p.url} n'existe sur aucune page lue (URL inventée ?)"
    known = price_map.get(p.url)
    if p.price is not None and known:
        # prix trouvés dans la fiche HTML de ce produit (fiable quelle que soit la mise en page)
        if not any(abs(k - p.price) <= 0.01 for k in known):
            return f"le prix affiché pour ce produit est {', '.join(str(k) for k in sorted(known))}, pas {p.price}"
    elif p.price is not None:
        pos = text.find(link)
        end = pos + len(link)
        # distance entre chaque prix et le lien du produit (avant ou après lui)
        prices = [(max(pos - m.end(), m.start() - end, 0), _to_number(m.group()))
                  for m in PRICE_RE.finditer(text)]
        if prices:
            nearest = min(prices)[1]
            if nearest is not None and abs(nearest - p.price) > 0.01:
                return f"le prix affiché près de ce produit est {nearest}, pas {p.price}"
    return None


def validate_products(items: list, session, trusted: bool = False) -> tuple[dict, list[str]]:
    """Pydantic + garde-fou sur les pages lues par `session` (une ScrapeSession).
    trusted=True (JSON-LD, écrit par le site lui-même) : seulement Pydantic.
    Renvoie ({url ou nom: produit validé}, ["- nom : raison du refus", ...])."""
    new, rejected = {}, []
    for item in items:
        try:
            p = Product(**item) if isinstance(item, dict) else None
        except (ValidationError, TypeError):
            p = None
        if p is None:
            continue  # mal formé (pas de name...) : ignoré
        if not trusted and (problem := session.verify(p)):
            rejected.append(f"- {p.name} : {problem}")
            continue
        new[p.url or p.name] = p.model_dump()
    return new, rejected
