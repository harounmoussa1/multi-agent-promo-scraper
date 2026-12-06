"""Pages d'un site listées dans son sitemap.xml (sans LLM)."""
import gzip
import re
from urllib.parse import urlparse

import requests

from services.browser.scraper import ScrapeSession
from services.discovery.links import SKIP_EXT, canonical


def sitemap_urls(session: ScrapeSession, start_url: str, limit: int = 5000) -> list[str]:
    """URLs listées dans le(s) sitemap(s) du site, limitées au chemin de l'URL de départ.
    Si le sitemap est un index, on privilégie les sous-sitemaps de produits."""
    parsed = urlparse(start_url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    to_read = list(session.http.robots(start_url).site_maps() or []) or [base + "/sitemap.xml"]
    prefix = parsed.path.rstrip("/")
    urls, seen, reads = [], set(), 0
    while to_read and reads < 30 and len(urls) < limit:
        sitemap = to_read.pop(0)
        if sitemap in seen:
            continue
        seen.add(sitemap)
        reads += 1
        try:
            r = session.http.get(sitemap)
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
            if p.netloc == parsed.netloc and p.path.startswith(prefix) and not SKIP_EXT.search(p.path):
                urls.append(canonical(u))
    return list(dict.fromkeys(urls))[:limit]
