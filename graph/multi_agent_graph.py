"""Système multi-agent (LangGraph) : 4 agents spécialisés qui collaborent par un état partagé.

            ┌────────────── Orchestrateur ──────────────┐
            │ planifie · délègue · juge le bilan         │
            └──┬──────────────────────▲───────────┬──────┘
     mission / │                      │ plus de   │ terminé
     stratégie ▼                      │ pages     ▼
          Navigateur ───── page ────▶ Extracteur   Contrôleur qualité (rapport) ─▶ END
               ▲                        │    ▲
               │ page suivante          ▼    │ produits refusés : à corriger
               └──────────── Contrôleur qualité (contrôle)

Chaque agent a son rôle, son prompt, ses outils et son propre LLM. Après chaque tour,
l'agent indique à qui il passe la main (next_agent) et laisse un message dans l'état :
c'est ce champ que le graphe suit (pattern « superviseur + handoffs »).

Voir le graphe :  python -m graph.multi_agent_graph
"""
import openai
from langgraph.graph import END, START, StateGraph

from agents.base import Workspace
from agents.extractor import Extractor
from agents.navigator import Navigator
from agents.orchestrator import Orchestrator
from agents.quality_controller import QualityController
from core import config
from core.exceptions import describe_api_error
from core.logging import EventCallback, print_event
from graph.state import MultiAgentState
from models.scrape_job import MultiAgentResult

NODES = ["orchestrator", "navigator", "extractor", "quality_check", "quality_report"]


def build_multi_agent_graph(workspace: Workspace, on_event: EventCallback):
    orchestrator = Orchestrator(workspace, on_event)
    navigator = Navigator(workspace, on_event)
    extractor = Extractor(workspace, on_event)
    quality = QualityController(workspace, on_event)

    g = StateGraph(MultiAgentState)
    g.add_node("orchestrator", orchestrator.run)
    g.add_node("navigator", navigator.run)
    g.add_node("extractor", extractor.run)
    g.add_node("quality_check", quality.check)
    g.add_node("quality_report", quality.report)

    def handoff(state: MultiAgentState) -> str:
        nxt = state.get("next_agent", "end")
        return END if nxt == "end" else nxt

    g.add_edge(START, "orchestrator")
    # Qui peut passer la main à qui (les autres transitions sont impossibles)
    g.add_conditional_edges("orchestrator", handoff, ["navigator", "quality_report", END])
    g.add_conditional_edges("navigator", handoff, ["extractor", "orchestrator"])
    g.add_conditional_edges("extractor", handoff, ["quality_check"])
    g.add_conditional_edges("quality_check", handoff, ["extractor", "navigator"])
    g.add_conditional_edges("quality_report", handoff, [END])
    agents = {"orchestrator": orchestrator, "navigator": navigator,
              "extractor": extractor, "quality": quality}
    return g.compile(), agents


def run_multi_agent(
    request: str,
    url: str = "",
    country: str = "",
    currency: str | None = None,
    max_pages: int = config.DEFAULT_MAX_PAGES,
    max_sites: int = config.PRICE_MAX_SITES,
    use_llm: bool = True,
    use_browser: bool = False,
    new_only: bool = False,
    respect_robots: bool = False,
    use_google: bool = True,
    on_event: EventCallback = print_event,
) -> MultiAgentResult:
    """Lance la mission décrite par `request` (ex : « Récupère tous les laptops de ce site »
    avec url=..., ou « Où acheter un iPhone 15 128 Go le moins cher en Tunisie ? »)."""
    workspace = Workspace(options={
        "url": url.strip(), "country": country, "currency": currency, "max_pages": max_pages,
        "max_sites": max_sites, "use_llm": use_llm, "use_browser": use_browser,
        "new_only": new_only, "respect_robots": respect_robots, "use_google": use_google})
    graph, agents = build_multi_agent_graph(workspace, on_event)
    inputs = {"request": request, "products": {}, "stats": {}, "messages": [], "errors": [],
              "queue": [], "visited": []}
    state: dict = inputs
    errors: list[str] = []
    try:
        # stream_mode="values" : on garde l'état complet après chaque agent,
        # donc les résultats déjà validés survivent à une erreur de l'API
        for state in graph.stream(inputs, {"recursion_limit": max(max_pages, max_sites) * 12 + 100},
                                  stream_mode="values"):
            pass
    except (openai.APIStatusError, openai.APIConnectionError) as e:
        errors.append(describe_api_error(e, config.MODEL))

    plan = state.get("plan") or {}
    items = state.get("final")
    if items is None:  # la mission s'est arrêtée avant le rapport : résultats bruts
        items = list(state.get("products", {}).values())
    calls = {a.name: a.llm.calls for a in agents.values()}
    return MultiAgentResult(
        mission=plan.get("mission", "?"),
        items=items,
        pages_visited=state.get("visited", []),
        report=state.get("report", ""),
        messages=state.get("messages", []),
        currency=plan.get("currency"),
        stats={"par_methode": state.get("stats", {}), "appels_llm": calls},
        json_path=(state.get("export") or {}).get("json"),
        csv_path=(state.get("export") or {}).get("csv"),
        errors=state.get("errors", []) + errors,
    )


if __name__ == "__main__":
    graph, _ = build_multi_agent_graph(Workspace(options={}), print_event)
    print(graph.get_graph().draw_mermaid())
