"""Découverte des pages d'un site, sans LLM : sitemap, liens, pagination, sous-catégories."""
import gzip
import re
from urllib.parse import parse_qsl, urldefrag, urlencode, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import config
from tools import ScrapeSession

_SKIP_EXT = re.compile(r"\.(jpe?g|png|gif|webp|svg|pdf|zip|css|js|xml|ico|mp4)$", re.I)
_NAV_WORDS = ("next", "suivant", "»", "›", "→", ">")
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
        if urlparse(url).netloc != domain or _SKIP_EXT.search(urlparse(url).path) or url in seen:
            continue
        seen.add(url)
        label = a.get("title") or a.get_text(" ", strip=True) or (a.img.get("alt", "") if a.img else "")
        links.append((re.sub(r"\s+", " ", label).strip()[:60], url))
    return links


def pagination_links(links: list[tuple[str, str]], current: str) -> list[str]:
    """Liens vers les autres pages de la même liste (2, 3, suivant...)."""
    here = path_prefix(current)
    out = []
    for label, url in links:
        lab = label.lower()
        is_nav = lab.isdigit() or any(w == lab or lab.startswith(w + " ") or lab.endswith(" " + w)
                                      for w in _NAV_WORDS)
        if is_nav and url != current and (path_prefix(url) == here or "page" in url.lower()):
            out.append(url)
    return out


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


def sitemap_urls(session: ScrapeSession, start_url: str, limit: int = 5000) -> list[str]:
    """URLs listées dans le(s) sitemap(s) du site, limitées au chemin de l'URL de départ.
    Si le sitemap est un index, on privilégie les sous-sitemaps de produits."""
    parsed = urlparse(start_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    session._allowed_by_robots(start_url)  # lit et met en cache le robots.txt
    to_read = list(session._robots[base].site_maps() or []) or [base + "/sitemap.xml"]
    prefix = parsed.path.rstrip("/")
    urls, seen, reads = [], set(), 0
    while to_read and reads < 30 and len(urls) < limit:
        sitemap = to_read.pop(0)
        if sitemap in seen:
            continue
        seen.add(sitemap)
        reads += 1
        try:
            session._wait_politely(sitemap)
            r = requests.get(sitemap, timeout=config.REQUEST_TIMEOUT_SECONDS,
                             headers={"User-Agent": config.USER_AGENT})
            if r.status_code != 200:
                continue
            body = r.content
            if body[:2] == b"\x1f\x8b":  # sitemap compressé (.xml.gz)
                body = gzip.decompress(body)
            xml = body.decode("utf-8", errors="replace")
        except (requests.RequestException, OSError):
            continue
        locs = [loc.strip() for loc in re.findall(r"<loc>\s*(.*?)\s*</loc>", xml, re.S)]
        if "<sitemapindex" in xml:
            products = [u for u in locs if "product" in u.lower()]
            to_read.extend(products or locs)
            continue
        for u in locs:
            p = urlparse(u)
            if p.netloc == parsed.netloc and p.path.startswith(prefix) and not _SKIP_EXT.search(p.path):
                urls.append(canonical(u))
    return list(dict.fromkeys(urls))[:limit]
