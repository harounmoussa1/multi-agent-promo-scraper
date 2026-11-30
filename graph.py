"""Version LangGraph de l'agent : le code pilote la navigation, le LLM ne fait qu'extraire.

    START ─▶ fetch ─▶ extract ─▶ verify ─▶ advance ─▶ fetch ... ─▶ END
                         ▲          │
                         └──────────┘  produits refusés : correction (2 fois max)

- fetch   : télécharge la page (ou sa partie suivante)           -> code (tools.py)
- extract : lit UNE partie de page et renvoie les produits       -> LLM
- verify  : Pydantic + garde-fou anti-hallucination              -> code (_verify)
- advance : partie suivante, page suivante ou fin                -> code

Différences avec agent.py (boucle ReAct) :
- la boucle n'est plus écrite à la main : chaque étape est un nœud du graphe ;
- chaque appel au LLM ne contient qu'une partie de page (pas d'historique qui grossit,
  donc plus besoin d'"oublier" les vieilles pages) ;
- le LLM propose le lien de la page suivante, mais c'est le code qui décide d'y aller.

Voir le graphe :  python graph.py   (affiche un diagramme Mermaid)
"""
import json
import operator
import os
import time
from typing import Annotated, Callable, TypedDict

import openai
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import ValidationError

import config
from agent import ScrapeResult, _export, describe_api_error
from schemas import PRODUCT_JSON_SCHEMA, Product
from tools import ScrapeSession

MAX_ATTEMPTS = 3  # par partie de page : 1 extraction + 2 corrections

EXTRACT_PROMPT = """Tu extrais les produits d'un texte de page e-commerce.
Les liens sont écrits [texte](url).
- Donne TOUS les produits du texte : nom complet (texte du lien), prix en nombre
  (ex: "$1,099.99" -> price=1099.99, currency="USD" ; "1 169,000 DT" -> price=1169, currency="TND"),
  note, nombre d'avis, description courte, disponibilité, et l'url du lien du produit.
- next_page_url : l'url du lien vers la page suivante de la liste (pagination),
  seulement si la consigne demande plusieurs pages. Sinon, ne la donne pas.
- N'invente jamais rien : n'utilise que ce qui est écrit dans le texte.
Réponds uniquement en appelant l'outil report_page."""

REPORT_TOOL = {
    "type": "function",
    "function": {
        "name": "report_page",
        "description": "Renvoie les produits trouvés dans le texte et le lien de la page suivante.",
        "parameters": {
            "type": "object",
            "properties": {
                "products": {"type": "array", "items": PRODUCT_JSON_SCHEMA},
                "next_page_url": {"type": "string",
                                  "description": "url du lien vers la page suivante (pagination)"},
            },
            "required": ["products"],
        },
    },
}


def as_product_list(value) -> list:
    """Le modèle envoie parfois la liste sous forme de texte JSON, ou un seul objet."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else []


def merge(old: dict, new: dict) -> dict:
    """Réducteur LangGraph : les produits renvoyés par un nœud s'ajoutent aux précédents."""
    return {**old, **new}


class State(TypedDict, total=False):
    """L'état qui circule entre les nœuds. Chaque nœud renvoie seulement ce qu'il modifie."""
    task: str
    url: str                  # page en cours
    part: int                 # partie de la page en cours (1, 2...)
    n_parts: int
    text: str                 # texte de cette partie (vide = page illisible)
    candidates: list[dict]    # produits proposés par le LLM, pas encore vérifiés
    extract_ok: bool          # False = réponse du LLM mal formée
    next_url: str | None      # page suivante proposée par le LLM
    feedback: str             # raisons des refus, renvoyées au LLM pour correction
    attempts: int             # nombre d'appels au LLM pour cette partie
    done: bool
    products: Annotated[dict, merge]            # url (ou nom) -> produit validé
    errors: Annotated[list[str], operator.add]  # les erreurs s'accumulent


class Extractor:
    """Appelle le LLM de Groq en respectant le quota gratuit (tokens par minute)."""

    def __init__(self, on_event: Callable[[str, str], None]):
        self.client = OpenAI(api_key=os.getenv("GROQ_API_KEY"),
                             base_url=config.GROQ_BASE_URL, max_retries=2)
        self.model = config.MODEL
        self.on_event = on_event
        self.calls = 0  # nombre d'appels au LLM (pour les statistiques)
        self._usage: list[tuple[float, int]] = []  # (heure, tokens) de la dernière minute

    def _wait_for_quota(self, needed: int) -> None:
        while True:
            now = time.time()
            self._usage = [(t, n) for t, n in self._usage if now - t < 60]
            if not self._usage or sum(n for _, n in self._usage) + needed <= config.TOKENS_PER_MINUTE:
                self._usage.append((now, needed))
                return
            pause = 61 - (now - self._usage[0][0])
            self.on_event("warning", f"Pause de {pause:.0f} s pour respecter le quota Groq gratuit...")
            time.sleep(pause)

    def __call__(self, messages: list[dict], tool: dict = REPORT_TOOL) -> dict:
        """Oblige le modèle à appeler `tool` et renvoie ses arguments (dict).
        Lève ValueError si la réponse est mal formée."""
        needed = sum(len(m["content"]) for m in messages) // 4 + 800 + config.MAX_OUTPUT_TOKENS
        for attempt in range(4):
            self._wait_for_quota(needed)
            self.calls += 1
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=[tool],
                    tool_choice="required",  # le modèle DOIT répondre avec cet outil
                    temperature=config.TEMPERATURE,
                    max_tokens=config.MAX_OUTPUT_TOKENS,
                    reasoning_effort=config.REASONING_EFFORT,
                )
                break
            except openai.RateLimitError as e:
                if "per day" in str(e) and self.model != config.FALLBACK_MODEL and attempt < 3:
                    self.model = config.FALLBACK_MODEL  # chaque modèle Groq a son quota du jour
                    self.on_event("warning", f"Quota du jour épuisé : passage au modèle {self.model}.")
                    continue
                if attempt == 3 or "per day" in str(e):
                    raise
                self.on_event("warning", "Quota Groq atteint : pause de 30 s...")
                time.sleep(30)
            except openai.BadRequestError as e:
                malformed = ("tool_use_failed", "validation failed", "parse tool call")
                if any(k in str(e) for k in malformed):  # appel d'outil mal formé ou coupé
                    raise ValueError("appel d'outil mal formé") from e
                raise
        calls = response.choices[0].message.tool_calls
        if not calls:
            raise ValueError(f"le modèle n'a pas appelé {tool['function']['name']}")
        try:
            args = json.loads(calls[0].function.arguments or "{}")
        except json.JSONDecodeError as e:
            raise ValueError("arguments JSON invalides") from e
        if not isinstance(args, dict):
            raise ValueError("arguments JSON invalides")
        return args


def build_graph(session: ScrapeSession, extractor: Extractor, max_pages: int,
                on_event: Callable[[str, str], None]):
    """Construit le graphe. Les nœuds utilisent `session` (outils, garde-fous)
    et `extractor` (LLM) ; ils ne communiquent entre eux que par l'état."""

    # ---------- nœuds ----------
    def fetch(state: State) -> dict:
        url, part = state["url"], state["part"]
        if part == 1:
            if err := session._check_before_visit(url) or session.load_page(url):
                on_event("warning", f"{url} : {err}")
                return {"text": "", "errors": [f"{url} : {err}"]}
            on_event("tool", f"fetch_page → {url}")
        parts = session._parts[url]
        if len(parts) > 1:
            on_event("tool", f"lecture de la partie {part}/{len(parts)}")
        update = {"text": parts[part - 1], "n_parts": len(parts),
                  "feedback": "", "attempts": 0, "candidates": []}
        if part == 1:
            update["next_url"] = None
        return update

    def extract(state: State) -> dict:
        user = (f"Consigne : {state['task']}\n"
                f"Page : {state['url']} (partie {state['part']}/{state['n_parts']})\n\n"
                f"{state['text']}")
        if state.get("feedback"):
            user += "\n\n---\n" + state["feedback"]
        attempts = state.get("attempts", 0) + 1
        try:
            args = extractor([{"role": "system", "content": EXTRACT_PROMPT},
                              {"role": "user", "content": user}])
        except ValueError as e:
            on_event("warning", f"Réponse du modèle mal formée ({e}), nouvel essai...")
            return {"extract_ok": False, "attempts": attempts, "candidates": [],
                    "feedback": "Ta réponse précédente était mal formée ou trop longue. Renvoie "
                                "tous les produits avec un JSON valide, sans description."}
        products = as_product_list(args.get("products"))
        on_event("tool", f"extraction → {len(products)} produits proposés")
        return {"extract_ok": True, "attempts": attempts, "candidates": products,
                "next_url": args.get("next_page_url") or state.get("next_url")}

    def verify(state: State) -> dict:
        new, rejected = {}, []
        for item in state.get("candidates", []):
            try:
                p = Product(**item)
            except (ValidationError, TypeError):
                continue  # mal formé (pas de name...) : ignoré
            if problem := session._verify(p):
                rejected.append(f"- {p.name} : {problem}")
                continue
            new[p.url or p.name] = p.model_dump()
        total = len({**state.get("products", {}), **new})
        on_event("tool", f"vérification → {len(new)} acceptés, {len(rejected)} refusés (total : {total})")
        feedback = ""
        if rejected:
            on_event("warning", "Garde-fou :\n" + "\n".join(rejected))
            feedback = ("Ces produits de ta réponse précédente ont été REFUSÉS car ils ne correspondent "
                        "pas au texte. Renvoie uniquement ceux-là, corrigés (ou rien s'ils n'existent "
                        "pas dans le texte) :\n" + "\n".join(rejected))
        return {"products": new, "feedback": feedback, "candidates": []}

    def advance(state: State) -> dict:
        if state["part"] < state["n_parts"]:
            return {"part": state["part"] + 1}
        nxt = state.get("next_url")
        if not nxt:
            return {"done": True}
        if nxt in session.pages_visited:
            return {"done": True}
        if len(session.pages_visited) >= max_pages:
            on_event("warning", f"Limite de {max_pages} pages atteinte.")
            return {"done": True}
        if not any(f"]({nxt})" in t for t in session._page_texts):
            on_event("warning", f"Lien de page suivante absent de la page (inventé ?) : {nxt}")
            return {"done": True}
        return {"url": nxt, "part": 1}

    # ---------- routage (fonctions pures : elles lisent l'état et choisissent le nœud suivant) ----------
    def after_extract(state: State) -> str:
        if state["extract_ok"]:
            return "verify"
        return "extract" if state["attempts"] < MAX_ATTEMPTS else "advance"

    def after_verify(state: State) -> str:
        return "extract" if state["feedback"] and state["attempts"] < MAX_ATTEMPTS else "advance"

    g = StateGraph(State)
    g.add_node("fetch", fetch)
    g.add_node("extract", extract)
    g.add_node("verify", verify)
    g.add_node("advance", advance)
    g.add_edge(START, "fetch")
    g.add_conditional_edges("fetch", lambda s: "extract" if s["text"] else END, ["extract", END])
    g.add_conditional_edges("extract", after_extract, ["verify", "extract", "advance"])
    g.add_conditional_edges("verify", after_verify, ["extract", "advance"])
    g.add_conditional_edges("advance", lambda s: END if s.get("done") else "fetch", ["fetch", END])
    return g.compile()


def run_graph(
    task: str,
    start_url: str,
    max_pages: int = config.DEFAULT_MAX_PAGES,
    on_event: Callable[[str, str], None] = lambda kind, text: print(f"[{kind}] {text}"),
    output_name: str = "produits",
) -> ScrapeResult:
    """Même interface que agent.run_agent : main.py et app.py peuvent utiliser l'un ou l'autre."""
    session = ScrapeSession(max_pages=max_pages, start_url=start_url)
    extractor = Extractor(on_event)
    graph = build_graph(session, extractor, max_pages, on_event)
    inputs = {"task": task, "url": start_url, "part": 1, "products": {}, "errors": []}
    state: dict = inputs
    errors: list[str] = []
    try:
        # stream_mode="values" : on reçoit l'état complet après chaque nœud,
        # donc on garde les produits déjà validés même si une erreur arrive ensuite
        for state in graph.stream(inputs, {"recursion_limit": 1000}, stream_mode="values"):
            pass
    except (openai.APIStatusError, openai.APIConnectionError) as e:
        errors.append(describe_api_error(e, extractor.model))
    errors = state.get("errors", []) + errors

    products = list(state.get("products", {}).values())
    summary = (f"Pipeline LangGraph : {len(products)} produits vérifiés "
               f"sur {len(session.pages_visited)} page(s).")
    result = ScrapeResult(products=products, pages_visited=session.pages_visited,
                          summary=summary, errors=errors)
    if products:
        result.json_path, result.csv_path = _export(products, output_name)
    return result


if __name__ == "__main__":
    session = ScrapeSession(max_pages=1)
    graph = build_graph(session, Extractor(print), 1, print)
    print(graph.get_graph().draw_mermaid())
