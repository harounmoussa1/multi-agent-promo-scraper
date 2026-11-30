"""Extraction de produits SANS LLM : données JSON-LD (schema.org) et sélecteurs CSS."""
import html as html_lib
import json
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Comment

from tools import ScrapeSession

# ---------- JSON-LD (schema.org/Product) ----------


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


# ---------- Sélecteurs CSS appris par le LLM ----------

_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "un": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5}
_CURRENCIES = [("€", "EUR"), ("£", "GBP"), ("$", "USD"), ("TND", "TND"), ("DT", "TND"),
               ("DZD", "DZD"), ("DA", "DZD"), ("MAD", "MAD"), ("DH", "MAD"), ("CHF", "CHF"),
               ("FCFA", "XOF"), ("XOF", "XOF"), ("EUR", "EUR"), ("USD", "USD"), ("GBP", "GBP")]


def detect_currency(text: str | None) -> str | None:
    if not text:
        return None
    for sign, code in _CURRENCIES:
        if sign.isalpha():
            if re.search(rf"(?<![A-Za-z]){sign}(?![A-Za-z])", text):
                return code
        elif sign in text:
            return code
    return None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _value(card, spec: str | None) -> str | None:
    """Lit un champ dans une carte produit. spec = "sélecteur" ou "sélecteur@attribut"."""
    if not spec:
        return None
    css, _, attr = spec.partition("@")
    try:
        el = card.select_one(css) if css.strip() else card
    except Exception:  # sélecteur CSS invalide
        return None
    if el is None:
        return None
    if attr:
        v = el.get(attr)
        return " ".join(v) if isinstance(v, list) else v
    return _clean(el.get_text(" ", strip=True)) or None


def _rating(text: str | None):
    """"4", "4.5 étoiles" ou "star-rating Three" -> nombre."""
    if not text:
        return None
    for word in re.findall(r"[A-Za-z]+", text):
        if word.lower() in _WORD_NUMBERS:
            return _WORD_NUMBERS[word.lower()]
    return text


def apply_selectors(html: str, page_url: str, sel: dict) -> list[dict]:
    """Applique les sélecteurs à une page : une carte = un produit."""
    soup = BeautifulSoup(html, "html.parser")
    try:
        cards = soup.select(sel["card"])
    except Exception:
        return []
    products = {}
    for card in cards:
        try:  # "a.title@href" : le lien lui-même suffit, on ignore l'attribut
            link_css = (sel.get("link") or "").partition("@")[0].strip()
            a = card.select_one(link_css) if link_css else None
        except Exception:
            a = None
        if a is not None and a.name != "a":
            a = a.find("a", href=True)
        a = a or card.find("a", href=True)
        if a is None or not a.get("href"):
            continue
        # même règle que html_to_text : le title contient souvent le nom complet
        name = _clean(a.get("title") or a.get_text(" ", strip=True))
        if not name:
            continue
        url = urljoin(page_url, a["href"])
        price_text = _value(card, sel.get("price"))
        products.setdefault(url, {
            "name": name,
            "price": price_text,
            "currency": detect_currency(price_text),
            "rating": _rating(_value(card, sel.get("rating"))),
            "reviews_count": _value(card, sel.get("reviews")),
            "description": _value(card, sel.get("description")),
            "availability": _value(card, sel.get("availability")),
            "url": url,
        })
    return list(products.values())


def compact_html(html: str, max_chars: int = 7000) -> str:
    """Extrait court du HTML, centré sur les premiers produits, pour l'envoyer au LLM :
    on garde la structure (balises, classes) mais pas le texte long ni les scripts."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "head", "header",
                     "footer", "form", "select", "button", "link", "meta"]):
        tag.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    keep = {"class", "id", "href", "title", "alt", "itemprop"}
    for el in soup.find_all(True):
        el.attrs = {k: v for k, v in el.attrs.items() if k in keep or k.startswith("data-")}
    for s in soup.find_all(string=True):
        if len(s) > 80:
            s.replace_with(s[:80] + "…")
    body = re.sub(r"\s+", " ", str(soup.body or soup))
    m = ScrapeSession._PRICE_RE.search(body)
    start = max(0, m.start() - 2500) if m else 0
    return body[start:start + max_chars]
