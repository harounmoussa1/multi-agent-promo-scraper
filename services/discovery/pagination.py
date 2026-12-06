"""Pagination d'une page de liste (sans LLM) : liens 2, 3, suivant..."""
from services.discovery.links import path_prefix

_NAV_WORDS = ("next", "suivant", "»", "›", "→", ">")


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
