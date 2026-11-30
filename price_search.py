"""Comparateur de prix : l'utilisateur donne un produit, on trouve les boutiques qui le
vendent et on classe les offres du moins cher au plus cher, dans la devise choisie.

    produit ─▶ recherche web (DuckDuckGo, filtrée par pays)
            ─▶ visite des pages de boutiques (en parallèle, robots.txt respecté)
            ─▶ extraction du prix : JSON-LD ─▶ balises meta/microdata ─▶ LLM en dernier recours
            ─▶ filtre de pertinence (bon produit, pas un accessoire)
            ─▶ conversion de devise ─▶ classement
"""
import json
import os
import re
import statistics
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import openai
import requests
from bs4 import BeautifulSoup
from openai import OpenAI
from pydantic import ValidationError

import config
from agent import _export, describe_api_error
from extractors import detect_currency, extract_jsonld
from schemas import Product, _to_number
from tools import ScrapeSession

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
SECOND_HAND_SITES = ("leboncoin", "vinted", "back market", "backmarket", "certideal", "ebay",
                     "marketplace", "tayara", "avito", "ouedkniss")
STOPWORDS = {"de", "du", "des", "la", "le", "les", "pour", "avec", "et", "the", "for", "with", "and"}
# Articles (guides d'achat, tests, actualités) : ils citent des prix mais ne vendent rien
_ARTICLE_RE = re.compile(r"/(blog|guides?|news|actualites?|articles?|magazine|forum|avis|tests?|comparatif)s?/", re.I)
_KNOWN_TLDS = {c["tld"] for c in config.COUNTRIES.values() if c["tld"]}


@dataclass
class PriceResult:
    offers: list[dict]                 # triées : la moins chère d'abord
    pages: list[tuple[str, str]]       # (url, ce qui s'est passé)
    currency: str
    json_path: Path | None = None
    csv_path: Path | None = None
    errors: list[str] = field(default_factory=list)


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


def search_shops(product: str, country: str = "", max_sites: int = config.PRICE_MAX_SITES,
                 use_google: bool = True, on_event: Callable[[str, str], None] | None = None
                 ) -> list[str]:
    """URLs de pages de boutiques qui parlent du produit (une seule page par site).
    Google (si clé SerpAPI) d'abord, puis des moteurs gratuits pour compléter."""
    cfg = config.COUNTRIES.get(country, config.COUNTRIES[""])
    urls: dict[str, str] = {}  # site -> url
    # Chaque requête ne renvoie qu'une dizaine de liens : on varie pour trouver plus de boutiques
    queries = [f"{product} {cfg['query']}", f"{product} acheter", f"{product} pas cher",
               f"{product} meilleur prix", f"{product} en stock livraison"]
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
            if not url.startswith("http") or site in urls:
                continue
            if any(d in site for d in EXCLUDED_DOMAINS) or _ARTICLE_RE.search(urlparse(url).path):
                continue
            # Pays choisi : on écarte les boutiques d'un AUTRE pays (.tn quand on cherche en France)
            if cfg["tld"] and _tld(url) in _KNOWN_TLDS and _tld(url) != cfg["tld"]:
                continue
            urls[site] = re.sub(r"[?&]srsltid=[^&]*$", "", url)  # paramètre de suivi Google
        if len(urls) >= max_sites:
            break
    found = list(urls.values())
    if cfg["tld"]:  # les boutiques du pays (.tn, .fr...) en premier
        found.sort(key=lambda u: _tld(u) != cfg["tld"])
    return found[:max_sites]


# ---------- 2. Extraction des prix d'une page ----------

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


def _check_page(url: str, use_browser: bool, respect_robots: bool) -> dict:
    """Télécharge une page et extrait ses offres sans LLM. Tourne dans un thread."""
    session = ScrapeSession(max_pages=1, keep_history=False)
    page = {"url": url, "offers": [], "text": "", "status": ""}
    if respect_robots and not session._allowed_by_robots(url):
        page["status"] = "⛔ interdit par robots.txt"
        return page
    if err := session.load_page(url, use_browser=use_browser):
        code = re.search(r"\b([45]\d\d) (?:Client|Server) Error", err)
        page["status"] = (f"❌ le site refuse les robots (erreur {code.group(1)})" if code
                          else "❌ " + err.replace("Erreur lors du téléchargement : ", "")[:100])
        return page
    html = session.last_html
    page["text"] = session._page_texts[-1] if session._page_texts else ""
    for source, extractor in (("JSON-LD", extract_jsonld), ("meta", extract_meta)):
        offers = extractor(html, url)
        if any(o.get("price") not in (None, "") for o in offers):
            for o in offers:
                o["source"] = source
            page["offers"] = offers
            break
    return page


# ---------- 3. Extraction par le LLM (pages sans données structurées) ----------

LLM_PROMPT = """Voici le texte d'une page de boutique en ligne. Les liens sont au format [texte](url).
Produit recherché : « {product} »

Liste les offres de CE produit visibles dans le texte (pas les accessoires, pas les produits différents).
Recopie le nom exactement comme il est écrit, et le prix tel qu'affiché converti en nombre
(ex: "1 169,000 DT" -> 1169, "1 299,99 €" -> 1299.99). url = le lien du produit, ou "{url}" si
c'est la page elle-même. N'invente rien : s'il n'y a aucune offre, renvoie une liste vide.

Réponds UNIQUEMENT avec ce JSON :
{{"offers": [{{"name": "...", "price": 0, "currency": "EUR", "url": "...", "availability": "..."}}]}}

Texte de la page :
{text}"""


def _llm_offers(client: OpenAI, model: str, product: str, page: dict) -> list[dict]:
    text = page["text"][: config.MAX_PAGE_CHARS + 1000]
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": LLM_PROMPT.format(
            product=product, url=page["url"], text=text)}],
        temperature=0.2,
        max_tokens=1500,
        reasoning_effort="low",
    )
    content = response.choices[0].message.content or ""
    start, end = content.find("{"), content.rfind("}")
    try:
        data = json.loads(content[start:end + 1]) if start >= 0 else {}
    except json.JSONDecodeError:
        return []
    offers = data.get("offers") if isinstance(data, dict) else None
    if not isinstance(offers, list):
        return []
    # Garde-fou anti-hallucination : le nom ET le prix doivent être écrits sur la page
    page_prices = {n for m in ScrapeSession._PRICE_RE.finditer(text)
                   if (n := _to_number(m.group())) is not None}
    kept = []
    for o in offers:
        if not isinstance(o, dict) or not o.get("name") or o["name"] not in text:
            continue
        price = _to_number(o.get("price"))
        if price is None or not any(abs(price - k) <= 0.01 for k in page_prices):
            continue
        o["source"] = "LLM"
        kept.append(o)
    return kept


# ---------- 4. Pertinence, devises, classement ----------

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
    # Une page de liste peut contenir beaucoup de variantes : on garde les 5 moins chères
    offers.sort(key=lambda x: (x[f"prix ({currency})"] is None, x[f"prix ({currency})"] or 0))
    return offers[:5]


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


# ---------- Lancement ----------

def run_price_search(
    product: str,
    country: str = "",
    currency: str = "EUR",
    max_sites: int = config.PRICE_MAX_SITES,
    use_llm: bool = True,
    use_browser: bool = True,
    new_only: bool = False,
    respect_robots: bool = False,
    use_google: bool = True,
    on_event: Callable[[str, str], None] = lambda kind, text: print(f"[{kind}] {text}"),
) -> PriceResult:
    """Cherche le produit sur le web et renvoie les offres classées par prix.
    on_event(kind, text) reçoit l'avancement (kind = "tool", "text" ou "warning")."""
    result = PriceResult(offers=[], pages=[], currency=currency)
    product = product.strip()
    if not product:
        result.errors.append("Indique le produit à chercher.")
        return result

    on_event("tool", f"recherche web → « {product} » ({config.COUNTRIES[country]['name']})")
    try:
        urls = search_shops(product, country, max_sites, use_google, on_event)
    except Exception as e:  # ddgs lève ses propres erreurs (quota, réseau)
        result.errors.append(f"La recherche web a échoué : {e}")
        return result
    if not urls:
        result.errors.append("Aucune boutique trouvée pour ce produit.")
        return result
    on_event("text", f"{len(urls)} pages de boutiques trouvées : "
                     + ", ".join(_site(u) for u in urls))

    try:
        rates = get_rates(currency)
    except (requests.RequestException, KeyError, ValueError) as e:
        rates = {}
        on_event("warning", f"Taux de change indisponibles ({e}) : seuls les prix déjà en "
                            f"{currency} seront comparés.")

    # Pages téléchargées en parallèle (une par site : la politesse par site est respectée)
    pages = []
    with ThreadPoolExecutor(max_workers=config.PRICE_WORKERS) as pool:
        futures = [pool.submit(_check_page, u, use_browser, respect_robots) for u in urls]
        for f in as_completed(futures):
            page = f.result()
            pages.append(page)
            if page["status"]:
                on_event("warning", f"{_site(page['url'])} : {page['status']}")
            else:
                on_event("tool", f"lecture → {page['url']}")

    # LLM en dernier recours, page par page (quota Groq limité)
    llm_pages = [p for p in pages if not p["status"] and not p["offers"] and p["text"]]
    if use_llm and llm_pages and os.getenv("GROQ_API_KEY"):
        client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=config.GROQ_BASE_URL,
                        max_retries=2)
        model = config.MODEL
        for page in llm_pages:
            if not ScrapeSession._PRICE_RE.search(page["text"]):
                continue  # aucun prix sur la page : inutile de demander au LLM
            on_event("tool", f"extraction LLM → {_site(page['url'])}")
            for attempt in range(3):
                try:
                    page["offers"] = _llm_offers(client, model, product, page)
                    break
                except openai.RateLimitError as e:
                    if "per day" in str(e) and model != config.FALLBACK_MODEL:
                        model = config.FALLBACK_MODEL
                        on_event("warning", f"Quota du jour épuisé : passage au modèle {model}.")
                    elif attempt < 2:
                        on_event("warning", "Quota Groq atteint : pause de 30 s...")
                        time.sleep(30)
                    else:
                        on_event("warning", describe_api_error(e, model))
                except (openai.APIStatusError, openai.APIConnectionError) as e:
                    on_event("warning", describe_api_error(e, model))
                    break

    offers = []
    for page in pages:
        found = _finalize(page["offers"], page["url"], product, country, currency, rates,
                          new_only)
        offers += found
        if page["status"]:
            status = page["status"]
        elif found:
            status = f"✅ {len(found)} offre(s) ({found[0]['source']})"
        elif page["offers"]:
            status = "➖ aucune offre retenue (autre produit, accessoire ou autre pays)"
        else:
            status = "➖ aucun prix trouvé"
        result.pages.append((page["url"], status))

    # Prix anormalement bas (accessoire, prix « à partir de », mensualité) : écartés
    prices = [o[f"prix ({currency})"] for o in offers if o[f"prix ({currency})"]]
    if len(prices) >= 3:
        floor = statistics.median(prices) * 0.35
        dropped = [o for o in offers if (o[f"prix ({currency})"] or floor) < floor]
        if dropped:
            on_event("warning", f"{len(dropped)} offre(s) écartée(s) : prix trop bas pour être "
                                "le même produit (accessoire, mensualité...).")
            offers = [o for o in offers if o not in dropped]

    offers.sort(key=_sort_key(currency))
    result.offers = offers
    if offers:
        slug = re.sub(r"[^a-z0-9]+", "_", _norm(product))[:40] or "produit"
        result.json_path, result.csv_path = _export(offers, f"prix_{slug}")
    else:
        result.errors.append("Aucun prix trouvé pour ce produit sur les pages visitées. "
                             "Essaie un nom plus précis, un autre pays ou plus de sites.")
    return result
