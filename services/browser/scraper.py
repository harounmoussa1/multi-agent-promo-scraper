"""Session de scraping : lire une page (HTTP puis Playwright si besoin), la convertir en texte
et la découper en parties pour le LLM.

Chaque mission crée une ScrapeSession, partagée par les agents : elle compte les pages
visitées, garde le texte de la page en cours (pour le garde-fou) et applique les règles
de politesse (robots.txt, délai, domaine de départ, limite de pages).
"""
import re
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from core import config
from models.product import PRICE_RE, Product, _to_number
from services.browser import playwright_client
from services.browser.http_client import HttpClient
from services.validation.product_validator import verify_product



class ScrapeSession:
    def __init__(self, max_pages: int = config.DEFAULT_MAX_PAGES, start_url: str | None = None,
                 keep_history: bool = True):
        self.max_pages = max_pages
        # False pour un site entier : on ne garde en mémoire que la page courante
        # (sinon le garde-fou comparerait chaque produit au texte de centaines de pages)
        self.keep_history = keep_history
        self.last_url: str | None = None   # dernière page chargée et son HTML
        self.last_html: str = ""
        # L'agent reste sur le site de départ (pas de services externes)
        self.allowed_domain = urlparse(start_url).netloc if start_url else None
        self.pages_visited: list[str] = []
        self.http = HttpClient()
        self._page_texts: list[str] = []      # textes lus (pour vérifier les extractions)
        self._parts: dict[str, list[str]] = {}  # url -> parties de la page
        self._price_map: dict[str, set[float]] = {}  # url produit -> prix lus dans sa fiche HTML

    def load_page(self, url: str, use_browser: bool = True) -> str | None:
        """Télécharge la page, la convertit en texte et la découpe en parties
        (self._parts[url]). Renvoie un message d'erreur, ou None si tout va bien.
        use_browser=False : pas de rendu Playwright si la page semble chargée en JavaScript."""
        try:
            r = self.http.get(url)
            r.raise_for_status()
        except requests.RequestException as e:
            return f"Erreur lors du téléchargement : {e}"
        if r.encoding and r.encoding.lower() == "iso-8859-1":  # encodage par défaut souvent faux
            r.encoding = r.apparent_encoding
        html = r.text
        price_map: dict[str, set[float]] = {}
        text = self.html_to_text(html, url, price_map)
        if use_browser and not PRICE_RE.search(text):
            try:
                self.http.wait_politely(url)
                html = playwright_client.render(url)
                price_map = {}
                text = self.html_to_text(html, url, price_map)
            except Exception as e:  # Playwright lève plusieurs types d'erreurs
                text += f"\n[Le rendu JavaScript a échoué : {e}]"
        if not self.keep_history:
            self._page_texts.clear()
            self._price_map.clear()
            self._parts.clear()
        self.last_url, self.last_html = url, html
        self.pages_visited.append(url)
        self._page_texts.append(text)
        for link, prices in price_map.items():
            self._price_map.setdefault(link, set()).update(prices)
        self._parts[url] = self._split(text)
        return None

    @staticmethod
    def _split(text: str) -> list[str]:
        """Découpe le texte en parties de MAX_PAGE_CHARS, sur des fins de ligne,
        avec un petit chevauchement pour ne pas couper un produit en deux."""
        text = text[: config.MAX_TOTAL_PAGE_CHARS]
        size, overlap = config.MAX_PAGE_CHARS, 400
        parts, start = [], 0
        while start < len(text):
            end = len(text) if len(text) - start <= size else text.rfind("\n", start, start + size)
            if end <= start:
                end = start + size
            parts.append(text[start:end])
            if end >= len(text):
                break
            nl = text.find("\n", max(end - overlap, start + 1))
            start = nl + 1 if 0 <= nl < end else end
        return parts

    # ---------- garde-fou anti-hallucination (services/validation) ----------
    def verify(self, p: Product) -> str | None:
        """Raison du refus si le produit ne correspond pas aux pages lues, sinon None."""
        return verify_product(p, self._page_texts, self._price_map)

    # ---------- règles de politesse ----------
    def _check_before_visit(self, url: str) -> str | None:
        """Renvoie un message d'erreur si on ne doit pas visiter l'URL, sinon None."""
        if not url.startswith(("http://", "https://")):
            return "Erreur : l'URL doit commencer par http:// ou https://"
        if self.allowed_domain and urlparse(url).netloc != self.allowed_domain:
            return f"refusé : hors du site de départ ({self.allowed_domain})"
        if len(self.pages_visited) >= self.max_pages:
            return f"limite de {self.max_pages} pages atteinte"
        if url in self.pages_visited:
            return "page déjà lue"
        if not self.http.allowed_by_robots(url):
            return "interdit par le robots.txt du site"
        return None

    # ---------- nettoyage du HTML ----------
    @staticmethod
    def _map_prices(soup, base_url: str, price_map: dict) -> None:
        """Pour chaque prix, remonte le HTML jusqu'à la fiche produit qui le contient
        et note : url du produit -> prix. Sert au contrôle anti-hallucination."""
        for node in soup.find_all(string=True):
            s = str(node).replace(" ", " ").replace(" ", " ")
            prices = {n for m in PRICE_RE.finditer(s)
                      if (n := _to_number(m.group())) is not None}
            if not prices:
                continue
            el = node.parent
            while el is not None and el.name not in ("body", "html", "[document]"):
                hrefs = {urljoin(base_url, a["href"]) for a in el.find_all("a", href=True)
                         if not a["href"].startswith(("#", "javascript"))}
                if hrefs:
                    if len(hrefs) <= 3:  # une seule fiche produit (image, titre, bouton)
                        for h in hrefs:
                            price_map.setdefault(h, set()).update(prices)
                    break  # sinon c'est une liste entière : on ne sait pas, on laisse
                el = el.parent

    @staticmethod
    def html_to_text(html: str, base_url: str, price_map: dict | None = None) -> str:
        """Garde le texte visible et transforme les liens en [texte](url)."""
        soup = BeautifulSoup(html, "html.parser")
        # On enlève le bruit (menus du haut, pied de page...).
        # On garde <nav> : la pagination s'y trouve souvent.
        for tag in soup(["script", "style", "noscript", "svg", "iframe", "head", "header",
                         "footer", "form", "select", "button"]):
            tag.decompose()
        # Colonnes de filtres (marques, prix, tailles...) : beaucoup de texte, aucun produit
        total_links = len(soup.find_all("a")) or 1
        noise = re.compile(r"filter|facet|sidebar|left-column|right-column|newsletter|cookie", re.I)
        for el in soup.find_all(["aside", "div", "section", "ul"]):
            if el.decomposed:
                continue
            attrs = " ".join([el.get("id") or ""] + (el.get("class") or []))
            if el.name == "aside" or noise.search(attrs):
                if len(el.find_all("a")) < total_links / 2:  # sécurité : jamais la liste des produits
                    el.decompose()
        if price_map is not None:
            ScrapeSession._map_prices(soup, base_url, price_map)
        seen_links = set()
        for a in soup.find_all("a", href=True):
            url = urljoin(base_url, a["href"])
            label = a.get("title") or a.get_text(" ", strip=True)  # le title contient souvent le nom complet
            if not label:
                continue
            if url in seen_links:
                # 2e lien vers la même page (souvent la description) : texte court, sans l'url
                short = label if len(label) <= 150 else label[:150].rsplit(" ", 1)[0] + "…"
                a.replace_with(short)
            else:
                seen_links.add(url)
                a.replace_with(f"[{label}]({url})")
        # Les étoiles de notation sont souvent des icônes : on les rend lisibles
        for el in soup.find_all(attrs={"data-rating": True}):
            el.insert(0, f" note={el['data-rating']}/5 ")
        for el in soup.find_all("p", class_="star-rating"):
            words = [c for c in el["class"] if c != "star-rating"]
            el.insert(0, f" note={' '.join(words)} ")
        raw = soup.get_text("\n").replace(" ", " ").replace("\xa0", " ")
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        text = "\n".join(line for line in lines if line)
        if len(text) > config.MAX_TOTAL_PAGE_CHARS:
            text = text[: config.MAX_TOTAL_PAGE_CHARS] + "\n[... page tronquée ...]"
        return text
