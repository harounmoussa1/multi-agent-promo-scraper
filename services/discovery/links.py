"""Liens d'une page (sans LLM) : normalisation des URL, liens du même site, sous-catégories."""
import re
from urllib.parse import parse_qsl, urldefrag, urlencode, urljoin, urlparse

from bs4 import BeautifulSoup

SKIP_EXT = re.compile(r"\.(jpe?g|png|gif|webp|svg|pdf|zip|css|js|xml|ico|mp4)$", re.I)
_PAGE_IN_PATH = re.compile(r"page[-_/]?\d+", re.I)


def canonical(url: str) -> str:
    """URL sans #ancre et sans ?page=1 (= la première page, déjà connue sans paramètre)."""
    url = urldefrag(url)[0]
    parsed = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(parsed.query) if not (k in ("page", "p") and v == "1")]
    return parsed._replace(query=urlencode(query)).geturl()


def path_prefix(url: str) -> str:
    """Dossier d'une URL : /a/b/index.html -> /a/b/ ; /a/b -> /a/b/"""
    path = urlparse(url).path or "/"
    if "." in path.rsplit("/", 1)[-1]:
        return path.rsplit("/", 1)[0] + "/"
    return path.rstrip("/") + "/"


def page_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Liens (texte, url absolue) du même site, sans doublons, dans l'ordre de la page."""
    domain = urlparse(base_url).netloc
    soup = BeautifulSoup(html, "html.parser")
    links, seen = [], set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("#", "javascript", "mailto:", "tel:")):
            continue
        url = canonical(urljoin(base_url, href))
        if urlparse(url).netloc != domain or SKIP_EXT.search(urlparse(url).path) or url in seen:
            continue
        seen.add(url)
        label = a.get("title") or a.get_text(" ", strip=True) or (a.img.get("alt", "") if a.img else "")
        links.append((re.sub(r"\s+", " ", label).strip()[:60], url))
    return links


def subcategory_links(links: list[tuple[str, str]], current: str) -> list[str]:
    """Liens "sous" la page courante : /computers -> /computers/laptops."""
    prefix = path_prefix(current)
    out = []
    for _, url in links:
        parsed = urlparse(url)
        if parsed.query or url == current:  # les ?tri=, ?filtre= multiplient les pages : on évite
            continue
        if _PAGE_IN_PATH.search(parsed.path):  # page-1.html, /page/2 : pagination, pas sous-catégorie
            continue
        if parsed.path.startswith(prefix) and parsed.path.rstrip("/") + "/" != prefix:
            out.append(url)
    return out
