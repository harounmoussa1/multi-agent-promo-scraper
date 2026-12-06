"""État partagé entre les 4 agents (nœuds du graphe LangGraph).
Chaque agent renvoie seulement ce qu'il modifie ; les champs Annotated sont fusionnés."""
import operator
from typing import Annotated, TypedDict

from models.page import PageItem


def merge(old: dict, new: dict) -> dict:
    """Réducteur : les produits renvoyés par un nœud s'ajoutent aux précédents."""
    return {**old, **new}


def add_counts(old: dict, new: dict) -> dict:
    """Réducteur : additionne les compteurs (produits trouvés par méthode)."""
    out = dict(old)
    for k, v in new.items():
        out[k] = out.get(k, 0) + v
    return out


class MultiAgentState(TypedDict, total=False):
    """L'état partagé (« tableau noir ») des 4 agents."""
    request: str               # demande de l'utilisateur, en langage naturel
    options: dict              # url, pays, devise, limites... donnés par l'interface
    plan: dict                 # plan de l'Orchestrateur (mission, url ou produit, portée...)
    next_agent: str            # agent choisi par l'Orchestrateur
    instruction: str           # consigne de l'Orchestrateur pour cet agent
    retries: int               # nouvelles stratégies déjà demandées par l'Orchestrateur
    # Navigateur
    queue: list[PageItem]
    visited: list[str]
    current: PageItem | None   # page chargée, en cours d'extraction
    exhausted: bool            # plus aucune page à visiter (ou limite atteinte)
    shops_read: int            # boutiques lues pendant cette tentative (comparaison de prix)
    # Extracteur
    selectors: dict | None
    selectors_failed: bool
    candidates: list[dict]     # produits ou offres proposés, pas encore contrôlés
    method: str                # jsonld, meta, css ou llm
    # Contrôleur qualité
    feedback: str              # produits refusés, renvoyés à l'Extracteur
    corrections: int           # allers-retours de correction pour la page en cours
    products: Annotated[dict, merge]            # url (ou nom) -> produit ou offre validé
    stats: Annotated[dict, add_counts]          # produits validés par méthode
    report: str
    final: list[dict]          # résultat final (produits ou offres classées)
    export: dict               # chemins des fichiers JSON et CSV
    messages: Annotated[list[dict], operator.add]  # échanges entre agents
    errors: Annotated[list[str], operator.add]
