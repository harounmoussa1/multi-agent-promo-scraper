"""Outils du comparateur de prix, utilisés par les agents :
recherche des boutiques (Navigateur), lecture des offres par le LLM (Extracteur),
pertinence, devises et classement (Contrôleur qualité).

    produit ─▶ recherche web (Google via SerpAPI + moteurs gratuits, filtrée par pays)
            ─▶ extraction du prix : JSON-LD ─▶ balises meta/microdata ─▶ LLM
            ─▶ filtre de pertinence (bon produit, pas un accessoire)
            ─▶ conversion de devise ─▶ classement
"""
import json
import os
import re
import unicodedata
from functools import lru_cache
from urllib.parse import urlparse

import requests
from openai import OpenAI
from pydantic import ValidationError

import prompts
from core import config
from core.logging import EventCallback
from models.product import PRICE_RE, Product, _to_number

# Sites qui ne vendent rien (encyclopédies, réseaux sociaux, vidéos, forums...)
EXCLUDED_DOMAINS = (
    "wikipedia.org", "youtube.com", "facebook.com", "instagram.com", "tiktok.com", "x.com",
    "twitter.com", "reddit.com", "pinterest.", "linkedin.com", "quora.com", "support.apple.com",
    "gsmarena.com", "lesnumeriques.com", "01net.com", "frandroid.com", "clubic.com",
    "commentcamarche.net", "tomsguide", "techradar.com", "cnet.com", "theverge.com",
    "bing.com", "google.", "yahoo.", "duckduckgo.com", "brave.com",
)
# Mots qui désignent un accessoire et pas le produit lui-même
ACCESSORY_WORDS = {
    "coque", "etui", "housse", "case", "cover", "protection", "protege", "verre", "trempe",
    "film", "chargeur", "charger", "cable", "adaptateur", "adapter", "support", "bracelet",
    "skin", "sticker", "stylet", "pochette", "sacoche", "sleeve", "screen", "protector",
    "manette", "controller", "casque", "headset", "remplacement", "replacement", "piece", "pieces", "batterie", "ecran", "location",
}
# Indices d'un produit d'occasion (dans le nom ou l'URL de l'offre)
USED_WORDS = ("reconditionn", "refurb", "occasion", "seconde main", "used", "utilise", "comme neuf",
              "grade a", "recherche")
# Sites d'annonces entre particuliers ou de reconditionné : leurs offres ne sont pas du neuf
SECOND_HAND_SITES = ("leboncoin", "vinted", "back market", "backmarket", "certideal", "ebay", "rebuy",
                     "marketplace", "tayara", "avito", "ouedkniss")
STOPWORDS = {"de", "du", "des", "la", "le", "les", "pour", "avec", "et", "the", "for", "with", "and"}
# Articles (guides d'achat, tests, actualités) : ils citent des prix mais ne vendent rien
_ARTICLE_RE = re.compile(r"/(blog|guides?|news|actualites?|articles?|magazine|forum|avis|tests?|comparatif)s?/", re.I)
_KNOWN_TLDS = {c["tld"] for c in config.COUNTRIES.values() if c["tld"]}
MAX_OFFERS_PER_PAGE = 10  # un comparateur liste souvent une offre par vendeur


# ---------- 1. Recherche des boutiques ----------

def _site(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _tld(url: str) -> str:
    return _site(url).rsplit(".", 1)[-1]


def web_search(query: str, region: str, max_results: int) -> list[dict]:
    """Recherche web gratuite (sans clé). Les moteurs répondent de façon irrégulière
    (« No results found », erreurs réseau) : on en essaie plusieurs à la suite."""
    from ddgs import DDGS

    last_error = None
    for backend in ("auto", "yahoo", "google", "bing", "duckduckgo"):
        for reg in dict.fromkeys([region, "fr-fr"]):
            try:
                results = DDGS().text(query, region=reg, max_results=max_results, backend=backend)
            except Exception as e:  # ddgs lève ses propres erreurs (aucun résultat, réseau)
                last_error = e
                continue
            if results:
                return results
    if last_error and "No results" not in str(last_error):
        raise last_error
    return []


# Langue de Google par pays (le pays lui-même est passé avec gl=)
_GOOGLE_LANG = {"US": "en", "GB": "en", "DE": "de", "ES": "es", "IT": "it"}


def google_search(query: str, country: str = "") -> list[dict]:
    """Recherche Google classique (tout le web) via l'API SerpAPI (clé SERPAPI_API_KEY).
    1 crédit par appel (100 gratuits par mois) ; une même recherche relancée dans l'heure est gratuite."""
    params = {"engine": "google", "q": query, "api_key": os.getenv("SERPAPI_API_KEY"),
              "hl": _GOOGLE_LANG.get(country, "fr")}
    if country:
        params["gl"] = "uk" if country == "GB" else country.lower()
    r = requests.get(config.SERPAPI_URL, params=params, timeout=60)
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if data.get("error"):
        if "hasn't returned any results" in data["error"]:
            return []
        raise RuntimeError(data["error"])
    r.raise_for_status()
    # Même format que ddgs : {"href": ..., "title": ...}
    return [{"href": x.get("link"), "title": x.get("title")} for x in data.get("organic_results", [])]


def search_candidates(product: str, country: str = "", max_sites: int = config.PRICE_MAX_SITES,
                      use_google: bool = True, on_event: EventCallback | None = None,
                      exclude_sites: set[str] = frozenset(), attempt: int = 0) -> list[dict]:
    """Pages de boutiques qui parlent du produit (une seule page par site) : [{"url", "title"}].
    Google (si clé SerpAPI) d'abord, puis des moteurs gratuits pour compléter.
    attempt > 0 : nouvelle tentative, avec d'autres formulations (sinon mêmes résultats)."""
    cfg = config.COUNTRIES.get(country, config.COUNTRIES[""])
    found: dict[str, dict] = {}  # site -> {"url", "title"}
    # Chaque requête ne renvoie qu'une dizaine de liens : on varie pour trouver plus de boutiques
    queries = [f"{product} {cfg['query']}", f"{product} acheter", f"{product} pas cher",
               f"{product} meilleur prix", f"{product} en stock livraison",
               f"acheter {product} neuf boutique en ligne", f"{product} comparateur de prix"]
    shift = (attempt * 2) % len(queries)
    queries = queries[shift:] + queries[:shift]
    searches: list[tuple[str, str]] = []  # (requête, moteur)
    if use_google and os.getenv("SERPAPI_API_KEY"):
        searches.append((queries[0], "google"))  # 1 seul crédit SerpAPI par recherche
    searches += [(q, "ddgs") for q in queries]
    for query, engine in searches:
        if engine == "google":
            try:
                results = google_search(query, country)
            except (requests.RequestException, RuntimeError, ValueError) as e:
                if on_event:
                    on_event("warning", f"Recherche Google (SerpAPI) indisponible : {e}")
                continue
            if on_event:
                on_event("text", f"Google : {len(results)} résultats.")
        else:
            results = web_search(query, cfg["region"], max_sites * 3)
        for r in results:
            url = r.get("href") or ""
            site = _site(url)
            if not url.startswith("http") or site in found or site in exclude_sites:
                continue
            if any(d in site for d in EXCLUDED_DOMAINS) or _ARTICLE_RE.search(urlparse(url).path):
                continue
            # Pays choisi : on écarte les boutiques d'un AUTRE pays (.tn quand on cherche en France)
            if cfg["tld"] and _tld(url) in _KNOWN_TLDS and _tld(url) != cfg["tld"]:
                continue
            found[site] = {"url": re.sub(r"[?&]srsltid=[^&]*$", "", url),  # suivi Google
                           "title": (r.get("title") or "").strip()}
        if len(found) >= max_sites:
            break
    out = list(found.values())
    if cfg["tld"]:  # les boutiques du pays (.tn, .fr...) en premier
        out.sort(key=lambda c: _tld(c["url"]) != cfg["tld"])
    return out[:max_sites]


# ---------- 2. Extraction par le LLM (pages sans données structurées) ----------

LLM_PROMPT = prompts.load("price_offers")


_OFFER_RE = re.compile(r"\{[^{}]*\}")


def _llm_offers(client: OpenAI, model: str, product: str, page: dict) -> list[dict]:
    text = page["text"][: config.MAX_PAGE_CHARS + 1000]
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": LLM_PROMPT.format(
            product=product, url=page["url"], text=text)}],
        temperature=0.2,
        max_tokens=config.MAX_OUTPUT_TOKENS,  # un comparateur peut lister beaucoup d'offres
        reasoning_effort="low",
    )
    content = response.choices[0].message.content or ""
    start, end = content.find("{"), content.rfind("}")
    try:
        data = json.loads(content[start:end + 1]) if start >= 0 else {}
        offers = data.get("offers") if isinstance(data, dict) else None
    except json.JSONDecodeError:
        offers = None
    if not isinstance(offers, list):
        # réponse coupée : on garde les offres complètes
        offers = []
        for m in _OFFER_RE.finditer(content):
            try:
                offers.append(json.loads(m.group()))
            except json.JSONDecodeError:
                continue
    # Garde-fou anti-hallucination : le nom ET le prix doivent être écrits sur la page
    # (nom comparé sans tenir compte des majuscules, accents et espaces)
    page_prices = {n for m in PRICE_RE.finditer(text)
                   if (n := _to_number(m.group())) is not None}
    norm_text = _norm(text)
    kept = []
    for o in offers:
        if not isinstance(o, dict) or not o.get("name") or _norm(str(o["name"])) not in norm_text:
            continue
        price = _to_number(o.get("price"))
        if price is None or not any(abs(price - k) <= 0.01 for k in page_prices):
            continue
        seller = str(o.get("site") or "").strip()
        o["site"] = seller if seller and _norm(seller) in norm_text else None  # vendeur réellement cité
        o["source"] = "LLM"
        kept.append(o)
    return kept


# ---------- 3. Pertinence, devises, classement ----------

# Mots écrits de plusieurs façons : « PlayStation 5 » = « PS5 », « 128GB » = « 128 Go »
ALIASES = {"playstation": "ps", "gb": "go", "tb": "to", "gigaoctets": "go"}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)  # "128go" -> "128 go" ("a55" ne change pas)
    return " ".join(ALIASES.get(w, w) for w in text.split())


def is_relevant(name: str, product: str) -> bool:
    """Le nom de l'offre correspond-il au produit cherché (et pas à un accessoire) ?"""
    tokens = [t for t in _norm(product).split() if t not in STOPWORDS]
    words = set(_norm(name).split())
    compact = _norm(name).replace(" ", "")  # "128Go" doit correspondre à "128 go"
    if not tokens:
        return False
    if (words & ACCESSORY_WORDS) - set(tokens):
        return False
    matched = [t for t in tokens if t in words or t in compact]
    numbers = [t for t in tokens if any(c.isdigit() for c in t)]
    # Les nombres et références (15, 128, A55) doivent tous y être : un "iPhone 13" n'est pas un "iPhone 15"
    return all(n in matched for n in numbers) and len(matched) / len(tokens) >= 0.6


@lru_cache(maxsize=16)
def _rates(base: str) -> tuple[tuple[str, float], ...]:
    r = requests.get(config.EXCHANGE_RATES_URL.format(base=base), timeout=15)
    r.raise_for_status()
    return tuple(r.json()["rates"].items())


def get_rates(base: str) -> dict[str, float]:
    """Taux de change : 1 {base} = rates[code] {code}."""
    return dict(_rates(base))


def _guess_currency(url: str, country: str) -> str | None:
    """Devise d'une offre qui n'en indique pas : d'après le domaine, sinon le pays choisi."""
    tld = _tld(url)
    for cfg in config.COUNTRIES.values():
        if cfg["tld"] == tld:
            return cfg["currency"]
    return config.COUNTRIES[country]["currency"] if country else None


def _finalize(raw: list[dict], page_url: str, product: str, country: str,
              currency: str, rates: dict, new_only: bool) -> list[dict]:
    offers = []
    for o in raw:
        try:
            p = Product(**{k: o.get(k) for k in ("name", "price", "currency", "availability", "url")})
        except ValidationError:
            continue
        if p.price is None or p.price <= 0 or not is_relevant(p.name, product):
            continue
        cur = (p.currency or "").upper().strip() or _guess_currency(page_url, country)
        # Pays choisi : une offre dans une autre devise vient d'une boutique étrangère
        if country and cur and cur != config.COUNTRIES[country]["currency"]:
            continue
        converted = None
        if cur == currency:
            converted = p.price
        elif cur and rates.get(cur):
            converted = round(p.price / rates[cur], 2)
        site = o.get("site") or _site(p.url or page_url)
        used = (o.get("used") or any(s in _norm(site) for s in SECOND_HAND_SITES)
                or any(re.search(rf"\b{w}", _norm(f"{p.name} {p.url or page_url}"))
                       for w in USED_WORDS))
        if used and new_only:
            continue
        state = "reconditionné / occasion" if used else "neuf"
        offers.append({
            "name": p.name,
            f"prix ({currency})": converted,
            "prix affiché": p.price,
            "devise": cur,
            "site": site,
            "état": state,
            "disponibilité": p.availability,
            "source": o.get("source"),
            "url": p.url or page_url,
        })
    # Une page de liste peut contenir beaucoup de variantes : on garde les moins chères
    offers.sort(key=lambda x: (x[f"prix ({currency})"] is None, x[f"prix ({currency})"] or 0))
    return offers[:MAX_OFFERS_PER_PAGE]


# Disponibilité (JSON-LD schema.org ou texte du site) : en stock < inconnue < bientôt < rupture
_STOCK_LEVELS = [
    (0, ("instock", "enstock", "disponible", "available", "limitedavailability", "onlineonly",
         "instoreonly", "livraison", "expedie")),
    (2, ("preorder", "presale", "precommande", "bientot", "backorder", "surcommande", "arrivage")),
    (3, ("outofstock", "soldout", "discontinued", "rupture", "indisponible", "epuise",
         "nondisponible", "plusdisponible", "unavailable")),
]


def stock_level(availability: str | None) -> int:
    """0 = en stock, 1 = inconnu, 2 = bientôt / précommande, 3 = rupture."""
    text = _norm(availability or "").replace(" ", "")
    if not text:
        return 1
    for level, words in sorted(_STOCK_LEVELS, reverse=True):  # "indisponible" avant "disponible"
        if any(w in text for w in words):
            return level
    return 1


def _sort_key(currency: str):
    """En stock d'abord, puis du moins cher au plus cher."""
    def key(o):
        price = o[f"prix ({currency})"]
        return (stock_level(o.get("disponibilité")), price is None, price or 0)
    return key
