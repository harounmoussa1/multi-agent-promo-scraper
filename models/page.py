"""Une page à visiter, telle qu'elle circule dans les files d'attente des graphes."""
from typing import Literal, TypedDict


class PageItem(TypedDict):
    url: str
    kind: Literal["listing", "product", "shop"]  # liste de produits, fiche produit, page de boutique
    depth: int                                   # profondeur depuis la page de départ
