"""Extraction SANS LLM du prix d'une fiche produit dans les balises meta (Open Graph)
ou microdata (itemprop="price"), quand la page n'a pas de JSON-LD."""
from bs4 import BeautifulSoup

from services.extraction.css import detect_currency


def extract_meta(html: str, page_url: str) -> list[dict]:
    """Prix d'une fiche produit lu dans les balises meta (Open Graph) ou microdata
    (itemprop="price"), quand la page n'a pas de JSON-LD."""
    soup = BeautifulSoup(html, "html.parser")

    def read(*selectors):
        for sel in selectors:
            el = soup.select_one(sel)
            if el is not None:
                value = el.get("content") or el.get_text(" ", strip=True)
                if value:
                    return value.strip()
        return None

    price = read('meta[property="product:price:amount"]', 'meta[property="og:price:amount"]',
                 '[itemprop="price"]')
    name = read('h1[itemprop="name"]', '[itemprop="name"]', 'meta[property="og:title"]', "h1")
    if not price or not name:
        return []
    currency = read('meta[property="product:price:currency"]', 'meta[property="og:price:currency"]',
                    '[itemprop="priceCurrency"]')
    availability = read('[itemprop="availability"]', 'meta[property="product:availability"]')
    return [{"name": name, "price": price, "currency": currency or detect_currency(price),
             "availability": availability.rsplit("/", 1)[-1] if availability else None,
             "url": page_url}]
