"""Extraction SANS LLM des produits décrits en JSON-LD (schema.org/Product).
Ces données sont écrites par le site pour les moteurs de recherche : fiables et gratuites."""
import html as html_lib
import json
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup


def _walk(data):
    """Parcourt récursivement un JSON-LD (listes, @graph, itemListElement...)."""
    if isinstance(data, list):
        for x in data:
            yield from _walk(x)
    elif isinstance(data, dict):
        yield data
        for v in data.values():
            if isinstance(v, (dict, list)):
                yield from _walk(v)


def _is_product(obj: dict) -> bool:
    t = obj.get("@type")
    return "Product" in (t if isinstance(t, list) else [t])


def _product_from_schema(obj: dict, page_url: str) -> dict:
    offers = obj.get("offers") or {}
    if isinstance(offers, list):
        offers = offers[0] if offers else {}
    rating = obj.get("aggregateRating") or {}
    if not isinstance(rating, dict):
        rating = {}
    availability = offers.get("availability")
    description = obj.get("description")
    if isinstance(description, str):
        description = re.sub(r"<[^>]+>", " ", html_lib.unescape(description))
        description = re.sub(r"\s+", " ", description).strip()[:300] or None
    category = obj.get("category")
    url = obj.get("url") or offers.get("url") or page_url
    return {
        "name": html_lib.unescape(str(obj.get("name", ""))).strip(),
        "price": offers.get("price") or offers.get("lowPrice"),
        "currency": offers.get("priceCurrency"),
        "rating": rating.get("ratingValue"),
        "reviews_count": rating.get("reviewCount") or rating.get("ratingCount"),
        "category": category if isinstance(category, str) else None,
        "description": description if isinstance(description, str) else None,
        "availability": str(availability).rsplit("/", 1)[-1] if availability else None,
        "url": urljoin(page_url, url) if isinstance(url, str) else page_url,
    }


def extract_jsonld(html: str, page_url: str) -> list[dict]:
    """Produits décrits dans les balises <script type="application/ld+json"> de la page.
    Ces données sont écrites par le site pour Google : fiables et gratuites."""
    soup = BeautifulSoup(html, "html.parser")
    products = {}
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or script.get_text() or "null", strict=False)
        except json.JSONDecodeError:
            continue
        for obj in _walk(data):
            if _is_product(obj) and obj.get("name"):
                p = _product_from_schema(obj, page_url)
                products.setdefault(p["url"] if p["url"] != page_url else p["name"], p)
    return list(products.values())
