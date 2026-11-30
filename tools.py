"""Outils que l'agent peut appeler : lire une page, lire une page JavaScript, enregistrer des produits.

Chaque exécution de l'agent crée une ScrapeSession : elle garde les produits trouvés,
compte les pages visitées et applique les règles de politesse (robots.txt, délai).
"""
import asyncio
import json
import re
import sys
import time
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from pydantic import ValidationError

import config
from schemas import PRODUCT_JSON_SCHEMA, Product, _to_number

# Playwright a besoin de cette boucle asyncio sous Windows (sinon erreur dans Streamlit)
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


# Description des outils envoyée au modèle (format "function calling")
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Ouvre une page web et renvoie son texte visible. Les liens "
                "apparaissent sous la forme [texte](url). Si le site charge ses produits "
                "en JavaScript, un vrai navigateur est utilisé automatiquement. "
                "Une longue page est découpée en parties : lis la suite avec part=2, 3..."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL complète de la page"},
                    "part": {"type": "integer", "description": "Partie de la page à lire (1 par défaut)"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_products",
            "description": (
                "Enregistre les produits extraits d'une page. Appelle cet outil après "
                "chaque page de produits lue. Les doublons sont ignorés."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "products": {"type": "array", "items": PRODUCT_JSON_SCHEMA,
                                 "description": "Liste des produits trouvés sur la page"},
                },
                "required": ["products"],
            },
        },
    },
]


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
        self.products: dict[str, Product] = {}  # clé = url ou nom (évite les doublons)
        self._robots: dict[str, RobotFileParser] = {}
        self._last_request: dict[str, float] = {}
        self.unsaved_page: str | None = None  # page lue dont les produits ne sont pas encore enregistrés
        self._page_texts: list[str] = []      # textes vus par l'agent (pour vérifier ses extractions)
        self._parts: dict[str, list[str]] = {}  # url -> parties de la page
        self._next_part: dict[str, int] = {}    # url -> prochaine partie à lire
        self._price_map: dict[str, set[float]] = {}  # url produit -> prix lus dans sa fiche HTML

    # ---------- appel d'un outil par son nom ----------
    def call_tool(self, name: str, args: dict) -> str:
        if name in ("fetch_page", "fetch_page_js"):  # ancien nom accepté au cas où
            try:
                part = int(args.get("part") or 1)
            except (TypeError, ValueError):
                part = 1
            return self.fetch_page(args.get("url", ""), part)
        if name == "save_products":
            return self.save_products(args.get("products", []))
        return f"Erreur : l'outil '{name}' n'existe pas. Outils disponibles : fetch_page, save_products."

    # ---------- les outils ----------
    def fetch_page(self, url: str, part: int = 1) -> str:
        """Télécharge la page ; si elle ne contient aucun prix (contenu chargé en
        JavaScript), on la rouvre dans un vrai navigateur avec Playwright.
        Une longue page est découpée en parties pour tenir dans le quota du modèle."""
        if part > 1:
            return self._read_part(url, max(part, 1))
        if err := self._check_before_visit(url):
            return err
        if err := self.load_page(url):
            return err
        return self._read_part(url, 1)

    def load_page(self, url: str, use_browser: bool = True) -> str | None:
        """Télécharge la page, la convertit en texte et la découpe en parties
        (self._parts[url]). Renvoie un message d'erreur, ou None si tout va bien.
        use_browser=False : pas de rendu Playwright si la page semble chargée en JavaScript."""
        try:
            self._wait_politely(url)
            r = requests.get(url, timeout=config.REQUEST_TIMEOUT_SECONDS,
                             headers={"User-Agent": config.USER_AGENT})
            r.raise_for_status()
        except requests.RequestException as e:
            return f"Erreur lors du téléchargement : {e}"
        if r.encoding and r.encoding.lower() == "iso-8859-1":  # encodage par défaut souvent faux
            r.encoding = r.apparent_encoding
        html = r.text
        price_map: dict[str, set[float]] = {}
        text = self.html_to_text(html, url, price_map)
        if use_browser and not self._PRICE_RE.search(text):
            try:
                html = self._render_with_browser(url)
                price_map = {}
                text = self.html_to_text(html, url, price_map)
            except Exception as e:  # Playwright lève plusieurs types d'erreurs
                text += f"\n[Le rendu JavaScript a échoué : {e}]"
        if not self.keep_history:
            self._page_texts.clear()
            self._price_map.clear()
            self._parts.clear()
            self._next_part.clear()
        self.last_url, self.last_html = url, html
        self.pages_visited.append(url)
        self._page_texts.append(text)
        for link, prices in price_map.items():
            self._price_map.setdefault(link, set()).update(prices)
        self._parts[url] = self._split(text)
        self._next_part[url] = 1
        return None

    def _read_part(self, url: str, part: int) -> str:
        parts = self._parts.get(url)
        if not parts:
            return "Erreur : ouvre d'abord cette page avec fetch_page (sans part)."
        if part > len(parts):
            return f"Cette page n'a que {len(parts)} partie(s). Passe à la page suivante ou termine."
        if self.unsaved_page and self.unsaved_page != f"{url} (partie {part})":
            return (f"Refusé : appelle d'abord save_products avec les produits de "
                    f"{self.unsaved_page} (déjà lue, son texte est plus haut ; liste vide "
                    "s'il n'y en a aucun).")
        self.unsaved_page = f"{url} (partie {part})" if len(parts) > 1 else url
        self._next_part[url] = part + 1
        header = f"[Partie {part}/{len(parts)} de la page]\n" if len(parts) > 1 else ""
        footer = ("\n\n---\nÉtape suivante : appelle save_products avec TOUS les produits "
                  "de ce texte, chacun avec son url.")
        if part < len(parts):
            footer += f" Ensuite, lis la suite avec fetch_page(url=\"{url}\", part={part + 1})."
        else:
            footer += " Ensuite seulement, ouvre une autre page."
        return header + parts[part - 1] + footer

    def pending_part(self) -> str | None:
        """Partie de page pas encore lue (pour relancer l'agent s'il s'arrête trop tôt)."""
        for url, parts in self._parts.items():
            nxt = self._next_part.get(url, 1)
            if nxt <= len(parts):
                return f'fetch_page(url="{url}", part={nxt})'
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

    def _render_with_browser(self, url: str) -> str:
        from playwright.sync_api import sync_playwright

        self._wait_politely(url)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=config.USER_AGENT)
            page.goto(url, wait_until="networkidle",
                      timeout=config.REQUEST_TIMEOUT_SECONDS * 1000)
            for _ in range(3):  # on descend pour déclencher le chargement des produits
                page.mouse.wheel(0, 4000)
                page.wait_for_timeout(500)
            html = page.content()
            browser.close()
        return html

    def save_products(self, products) -> str:
        if isinstance(products, str):  # Llama envoie parfois la liste sous forme de texte JSON
            try:
                products = json.loads(products)
            except json.JSONDecodeError:
                return "Erreur : 'products' doit être une liste d'objets JSON."
        if isinstance(products, dict):
            products = [products]
        previous_unsaved = self.unsaved_page or (self.pages_visited[-1] if self.pages_visited else None)
        self.unsaved_page = None
        added, invalid, rejected = 0, 0, []
        for item in products:
            try:
                p = Product(**item) if isinstance(item, dict) else None
            except ValidationError:
                p = None
            if p is None:
                invalid += 1
                continue
            if problem := self._verify(p):
                rejected.append(f"- {p.name} : {problem}")
                continue
            key = p.url or p.name
            if key not in self.products:
                added += 1
            self.products[key] = p
        msg = (f"{added} nouveaux produits enregistrés (total : {len(self.products)}, "
               f"pages visitées : {len(self.pages_visited)}/{self.max_pages}).")
        if invalid:
            msg += f" {invalid} produits ignorés car mal formés (le champ 'name' est obligatoire)."
        pending = self.pending_part()
        if not rejected and pending:
            msg += f" Lis maintenant la suite de la page : {pending}."
        elif not rejected and len(self.pages_visited) >= self.max_pages:
            msg += " Limite de pages atteinte : termine maintenant avec ton résumé, sans appeler d'outil."
        if rejected:
            self.unsaved_page = previous_unsaved
            msg += ("\nProduits REFUSÉS car ils ne correspondent pas au texte de la page. "
                    "Relis la page et renvoie-les corrigés avec save_products :\n" + "\n".join(rejected))
        return msg

    # ---------- garde-fou anti-hallucination ----------
    # Prix du type "$1,099.99", "£51.77", "12,50 €" ou "1 169,000 DT"
    # (espace simple entre les chiffres, jamais de retour à la ligne)
    _NUM = r"\d{1,3}(?:[ ,.]\d{3})+(?:[.,]\d{1,3})?|\d+(?:[.,]\d{1,3})?"
    _CUR = r"(?:€|\$|£|DT|TND|DA|DZD|MAD|DH|EUR|USD|GBP|CHF|FCFA|XOF)(?![A-Za-z])"
    _PRICE_RE = re.compile(rf"[$€£] ?(?:{_NUM})|(?:{_NUM}) ?{_CUR}")

    def _verify(self, p: Product) -> str | None:
        """Vérifie qu'un produit correspond vraiment à une page lue.
        Renvoie la raison du refus, ou None si tout est cohérent."""
        pages_with_name = [t for t in self._page_texts if p.name in t]
        if not pages_with_name:
            return "ce nom n'apparaît sur aucune page lue (produit inventé ?)"
        if not p.url:
            return None
        link = f"[{p.name}]({p.url})"
        text = next((t for t in pages_with_name if link in t), None)
        if text is None:  # le nom existe, mais pas avec ce lien
            if any(p.url in t for t in self._page_texts):
                return "cette URL est celle d'un autre produit"
            return f"l'URL {p.url} n'existe sur aucune page lue (URL inventée ?)"
        known = self._price_map.get(p.url)
        if p.price is not None and known:
            # prix trouvés dans la fiche HTML de ce produit (fiable quelle que soit la mise en page)
            if not any(abs(k - p.price) <= 0.01 for k in known):
                return f"le prix affiché pour ce produit est {', '.join(str(k) for k in sorted(known))}, pas {p.price}"
        elif p.price is not None:
            pos = text.find(link)
            end = pos + len(link)
            # distance entre chaque prix et le lien du produit (avant ou après lui)
            prices = [(max(pos - m.end(), m.start() - end, 0), _to_number(m.group()))
                      for m in self._PRICE_RE.finditer(text)]
            if prices:
                nearest = min(prices)[1]
                if nearest is not None and abs(nearest - p.price) > 0.01:
                    return f"le prix affiché près de ce produit est {nearest}, pas {p.price}"
        return None

    # ---------- règles de politesse ----------
    def _check_before_visit(self, url: str) -> str | None:
        """Renvoie un message d'erreur si on ne doit pas visiter l'URL, sinon None."""
        if not url.startswith(("http://", "https://")):
            return "Erreur : l'URL doit commencer par http:// ou https://"
        if self.allowed_domain and urlparse(url).netloc != self.allowed_domain:
            return (f"Refusé : tu dois rester sur le site {self.allowed_domain}. "
                    "Le texte que te renvoie fetch_page est complet, utilise-le.")
        if len(self.pages_visited) >= self.max_pages:
            return (f"Limite de {self.max_pages} pages atteinte. N'ouvre plus de pages : "
                    "enregistre ce qui ne l'est pas encore avec save_products, puis termine "
                    "en écrivant ton résumé (sans appeler d'outil).")
        if self.unsaved_page:
            return (f"Refusé : appelle d'abord save_products avec les produits de la page "
                    f"{self.unsaved_page} (déjà lue, son texte est plus haut dans la conversation ; "
                    "liste vide s'il n'y en a aucun), puis ouvre cette page.")
        if url in self.pages_visited:
            return ("Tu as déjà lu cette page : son texte est plus haut dans la conversation. "
                    "Passe à la page suivante ou termine.")
        if not self._allowed_by_robots(url):
            return "Interdit par le robots.txt du site : ne visite pas cette page."
        return None

    def _allowed_by_robots(self, url: str) -> bool:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self._robots:
            rp = RobotFileParser()
            try:
                r = requests.get(base + "/robots.txt", timeout=10,
                                 headers={"User-Agent": config.USER_AGENT})
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            self._robots[base] = rp
        return self._robots[base].can_fetch(config.USER_AGENT, url)

    def _wait_politely(self, url: str) -> None:
        domain = urlparse(url).netloc
        elapsed = time.time() - self._last_request.get(domain, 0)
        if elapsed < config.REQUEST_DELAY_SECONDS:
            time.sleep(config.REQUEST_DELAY_SECONDS - elapsed)
        self._last_request[domain] = time.time()

    # ---------- nettoyage du HTML ----------
    @staticmethod
    def _map_prices(soup, base_url: str, price_map: dict) -> None:
        """Pour chaque prix, remonte le HTML jusqu'à la fiche produit qui le contient
        et note : url du produit -> prix. Sert au contrôle anti-hallucination."""
        for node in soup.find_all(string=True):
            s = str(node).replace(" ", " ").replace(" ", " ")
            prices = {n for m in ScrapeSession._PRICE_RE.finditer(s)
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
