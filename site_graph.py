"""Scraper TOUT un site à partir de son URL d'accueil (pipeline LangGraph).

    START → discover → pop ──(plus rien / limite)──▶ END
                        │ ▲
                        ▼ └──────────────────────────────────────────┐
                      fetch → extract_jsonld ──(trouvé)───────────────┤
                                 │ sinon (page de liste avec des prix) │
                                 ├─ sélecteurs connus ─▶ extract_css ─┤ (ok)
                                 ├─ pas encore appris ─▶ learn_selectors ─▶ extract_css
                                 └─ apprentissage raté ─▶ extract_llm ─┘
                                    (extract_css échoue → extract_llm)

Découverte (discover) :
  1. sitemap.xml : si ses pages ont des données JSON-LD de produits, aucun LLM n'est utilisé ;
  2. sinon le LLM lit les liens de la page d'accueil et choisit les catégories (1 appel) ;
     ensuite le code suit tout seul les sous-catégories et la pagination.
Extraction, de la moins chère à la plus chère :
  JSON-LD (gratuit) → sélecteurs CSS appris par le LLM (1 à 3 appels par site) → LLM page par page.

L'état est sauvegardé (checkpoint SQLite) : si l'exécution s'arrête (quota, coupure, limite
de pages), relancer avec la même URL et la même consigne reprend là où elle s'était arrêtée.

Voir le graphe :  python site_graph.py
"""
import hashlib
import json
import operator
from typing import Annotated, Callable, TypedDict
from urllib.parse import urljoin, urlparse

import openai
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

import config
from agent import ScrapeResult, _export, describe_api_error
from discovery import canonical, page_links, pagination_links, sitemap_urls, subcategory_links
from extractors import apply_selectors, compact_html
from extractors import extract_jsonld as jsonld_products
from graph import EXTRACT_PROMPT, Extractor, as_product_list, merge
from schemas import Product
from tools import ScrapeSession

MENU_PROMPT = """Tu analyses la page d'accueil d'un site e-commerce pour trouver où sont les produits.
On te donne la liste des liens de la page (texte | url).
Choisis les pages de LISTE de produits (catégories) qui, ensemble, couvrent les produits
demandés par la consigne :
- s'il existe une page qui liste tous les produits ("Tous les produits", "Boutique", "Catalogue"...),
  choisis-la seule ;
- sinon choisis les catégories principales : leurs sous-catégories et leur pagination
  seront suivies automatiquement ;
- ignore les fiches produit individuelles, le compte, le panier, le contact, le blog,
  l'aide et les pages légales.
Recopie les url exactement depuis la liste. Réponds uniquement en appelant l'outil report_categories."""

MENU_TOOL = {
    "type": "function",
    "function": {
        "name": "report_categories",
        "description": "Renvoie les url des pages de liste de produits à explorer.",
        "parameters": {
            "type": "object",
            "properties": {"category_urls": {"type": "array", "items": {"type": "string"}}},
            "required": ["category_urls"],
        },
    },
}

SELECTORS_PROMPT = """Tu écris un scraper. On te donne un extrait du HTML d'une page qui liste des produits.
Donne des sélecteurs CSS (syntaxe de BeautifulSoup .select) :
- card : l'élément qui contient UN produit (il se répète pour chaque produit) ;
- link : dans la carte, le lien <a> vers la fiche du produit (son texte ou son attribut title = le nom) ;
- price : dans la carte, l'élément qui contient le prix affiché ;
- rating, reviews, description, availability : facultatifs, dans la carte.
Pour lire un attribut au lieu du texte, écris "sélecteur@attribut"
(ex : "p[data-rating]@data-rating", "p.star-rating@class").
Réponds uniquement en appelant l'outil report_selectors."""

SELECTORS_TOOL = {
    "type": "function",
    "function": {
        "name": "report_selectors",
        "description": "Renvoie les sélecteurs CSS des cartes produit et de leurs champs.",
        "parameters": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in
                           ("card", "link", "price", "rating", "reviews", "description", "availability")},
            "required": ["card", "link", "price"],
        },
    },
}

MAX_MENU_CHARS = 12000  # liste de liens envoyée au LLM (~3 000 tokens)


def add_counts(old: dict, new: dict) -> dict:
    """Réducteur : additionne les compteurs (produits trouvés par méthode)."""
    out = dict(old)
    for k, v in new.items():
        out[k] = out.get(k, 0) + v
    return out


class SiteState(TypedDict, total=False):
    task: str
    start_url: str
    mode: str                  # "sitemap" ou "crawl"
    queue: list[dict]          # pages à visiter : {"url", "kind": "listing" | "product", "depth"}
    visited: list[str]
    current: dict | None       # page en cours (élément de la file)
    page_ok: bool              # la page en cours a pu être téléchargée
    has_prices: bool           # la page en cours affiche des prix
    step_ok: bool              # la dernière extraction a réussi
    selectors: dict | None     # sélecteurs CSS appris (un jeu par site)
    selectors_failed: bool
    products: Annotated[dict, merge]            # url (ou nom) -> produit validé
    stats: Annotated[dict, add_counts]          # nombre de produits trouvés par méthode
    errors: Annotated[list[str], operator.add]


def build_site_graph(session: ScrapeSession, extractor: Extractor,
                     on_event: Callable[[str, str], None]) -> StateGraph:

    # ---------- outils internes ----------
    def ensure_loaded(url: str) -> str | None:
        """Après une reprise, la page en cours n'est plus en mémoire : on la recharge."""
        return None if session.last_url == url else session.load_page(url)

    def keep_verified(items: list, method: str) -> tuple[dict, list[str]]:
        """Pydantic + garde-fou. Le JSON-LD est écrit par le site lui-même : pas de garde-fou."""
        new, rejected = {}, []
        for item in items:
            try:
                p = Product(**item)
            except (ValidationError, TypeError):
                continue
            if method != "jsonld" and (problem := session._verify(p)):
                rejected.append(f"- {p.name} : {problem}")
                continue
            new[p.url or p.name] = p.model_dump()
        return new, rejected

    def enqueue(state: SiteState, items: list[dict]) -> list[dict]:
        known = set(state.get("visited", [])) | {q["url"] for q in state.get("queue", [])}
        if state.get("current"):
            known.add(state["current"]["url"])
        queue = list(state.get("queue", []))
        for item in items:
            if item["url"] not in known:
                known.add(item["url"])
                queue.append(item)
        return queue

    # ---------- nœuds ----------
    def discover(state: SiteState) -> dict:
        start = state["start_url"]
        on_event("tool", "Recherche d'un sitemap...")
        urls = sitemap_urls(session, start)
        if urls:
            on_event("tool", f"sitemap → {len(urls)} URL")
            # 3 URL réparties dans la liste : mènent-elles à des fiches produit avec JSON-LD ?
            for u in dict.fromkeys(urls[i * len(urls) // 3] for i in range(min(3, len(urls)))):
                if session._check_before_visit(u) or session.load_page(u):
                    continue
                if jsonld_products(session.last_html, u):
                    on_event("text", "Le sitemap mène à des fiches produit avec JSON-LD : "
                                     "extraction sans LLM.")
                    return {"mode": "sitemap",
                            "queue": [{"url": x, "kind": "product", "depth": 0} for x in urls]}
            on_event("warning", "Pas de JSON-LD de produits sur les pages du sitemap : "
                                "exploration des menus.")
        else:
            on_event("tool", "Pas de sitemap utilisable : exploration des menus.")

        if err := session._check_before_visit(start) or session.load_page(start):
            on_event("warning", f"{start} : {err}")
            return {"mode": "crawl", "queue": [], "errors": [f"{start} : {err}"]}
        prefix = urlparse(start).path.rstrip("/")
        lines, size = [], 0
        for label, url in page_links(session.last_html, start):
            if urlparse(url).path.startswith(prefix):
                line = f"{label or '(sans texte)'} | {url}"
                size += len(line) + 1
                if size > MAX_MENU_CHARS:
                    break
                lines.append(line)
        known = {line.rsplit(" | ", 1)[1] for line in lines}
        chosen = []
        if lines:
            on_event("tool", f"Le LLM choisit les catégories parmi {len(lines)} liens...")
            try:
                args = extractor([{"role": "system", "content": MENU_PROMPT},
                                  {"role": "user", "content": f"Consigne : {state['task']}\n"
                                                              f"Site : {start}\n\nLiens :\n"
                                                              + "\n".join(lines)}],
                                 tool=MENU_TOOL)
                proposed = args.get("category_urls") or []
                proposed = [proposed] if isinstance(proposed, str) else proposed
                chosen = [u for u in dict.fromkeys(canonical(urljoin(start, str(x))) for x in proposed)
                          if u in known]
            except ValueError as e:
                on_event("warning", f"Réponse du modèle mal formée ({e}).")
        if not chosen:
            on_event("warning", "Aucune catégorie trouvée : la page d'accueil est traitée comme une liste.")
            return {"mode": "crawl", "queue": [{"url": start, "kind": "listing", "depth": 0}]}
        on_event("text", "Catégories choisies par le LLM :\n" + "\n".join(f"- {u}" for u in chosen))
        return {"mode": "crawl",
                "queue": [{"url": u, "kind": "listing", "depth": 0 if u == start else 1} for u in chosen]}

    def pop(state: SiteState) -> dict:
        queue = list(state.get("queue", []))
        if len(session.pages_visited) >= session.max_pages:
            if queue:
                on_event("warning", f"Limite de {session.max_pages} pages atteinte ({len(queue)} pages "
                                    "encore en file : relance avec une limite plus haute pour continuer).")
            return {"current": None}
        visited = set(state.get("visited", []))
        while queue:
            item = queue.pop(0)
            if item["url"] not in visited:
                return {"current": item, "queue": queue}
        return {"current": None, "queue": []}

    def fetch(state: SiteState) -> dict:
        item = state["current"]
        url = item["url"]
        visited = state.get("visited", []) + [url]
        if session.last_url != url:
            # déjà chargée pendant la découverte (test du sitemap) : on la recharge sans la refuser
            err = None if url in session.pages_visited else session._check_before_visit(url)
            if err := err or session.load_page(url):
                on_event("warning", f"{url} : {err}")
                return {"visited": visited, "page_ok": False, "errors": [f"{url} : {err}"]}
        on_event("tool", f"[{len(session.pages_visited)}/{session.max_pages}] {url}")
        text = session._page_texts[-1] if session._page_texts else ""
        update = {"visited": visited, "page_ok": True,
                  "has_prices": bool(ScrapeSession._PRICE_RE.search(text))}
        if item["kind"] == "listing":
            links = page_links(session.last_html, url)
            new = [{"url": u, "kind": "listing", "depth": item["depth"]}
                   for u in pagination_links(links, url)]
            if 1 <= item["depth"] < 3:  # pas depuis l'accueil (tout le site est "sous" l'accueil)
                new += [{"url": u, "kind": "listing", "depth": item["depth"] + 1}
                        for u in subcategory_links(links, url)]
            update["queue"] = enqueue(state, new)
        return update

    def extract_jsonld(state: SiteState) -> dict:
        url = state["current"]["url"]
        if err := ensure_loaded(url):
            return {"step_ok": False, "errors": [f"{url} : {err}"]}
        new, _ = keep_verified(jsonld_products(session.last_html, url), "jsonld")
        if new:
            on_event("tool", f"JSON-LD → {len(new)} produits")
        # sur une page de liste, 1 ou 2 produits en JSON-LD ne suffisent pas : on continue avec le CSS
        enough = len(new) >= (3 if state["current"]["kind"] == "listing" else 1)
        return {"products": new, "stats": {"jsonld": len(new)}, "step_ok": enough}

    def learn_selectors(state: SiteState) -> dict:
        url = state["current"]["url"]
        if err := ensure_loaded(url):
            return {"selectors_failed": True, "errors": [f"{url} : {err}"]}
        snippet = compact_html(session.last_html)
        feedback = ""
        for attempt in range(1, 4):
            on_event("tool", f"Le LLM apprend les sélecteurs CSS du site (essai {attempt}/3)...")
            try:
                sel = extractor([{"role": "system", "content": SELECTORS_PROMPT},
                                 {"role": "user", "content": f"Page : {url}\n\nExtrait du HTML :\n"
                                                             f"{snippet}{feedback}"}],
                                tool=SELECTORS_TOOL)
            except ValueError as e:
                feedback = f"\n\n---\nTa réponse précédente était mal formée ({e}) : réessaie."
                continue
            sel = {k: v for k, v in sel.items() if isinstance(v, str) and v.strip()}
            items = apply_selectors(session.last_html, url, sel) if sel.get("card") else []
            new, rejected = keep_verified(items, "css")
            priced = sum(1 for p in new.values() if p["price"] is not None)
            on_event("tool", f"test des sélecteurs → {len(items)} cartes, {len(new)} validées, "
                             f"{priced} avec un prix")
            if len(new) >= 2 and len(new) >= 0.8 * len(items) and priced >= 0.8 * len(new):
                on_event("text", "Sélecteurs appris : " + json.dumps(sel, ensure_ascii=False))
                return {"selectors": sel}
            feedback = (f"\n\n---\nAvec tes sélecteurs {json.dumps(sel, ensure_ascii=False)} : "
                        f"{len(items)} cartes trouvées, {len(new)} validées par le garde-fou, "
                        f"{priced} avec un prix."
                        + ("\nProblèmes :\n" + "\n".join(rejected[:5]) if rejected else "")
                        + "\nCorrige les sélecteurs.")
        on_event("warning", "Sélecteurs non fiables : extraction par le LLM page par page.")
        return {"selectors_failed": True}

    def extract_css(state: SiteState) -> dict:
        url = state["current"]["url"]
        if err := ensure_loaded(url):
            return {"step_ok": False, "errors": [f"{url} : {err}"]}
        new, rejected = keep_verified(apply_selectors(session.last_html, url, state["selectors"]), "css")
        ok = bool(new) and len(rejected) <= len(new)
        on_event("tool", f"sélecteurs CSS → {len(new)} produits"
                         + (f", {len(rejected)} refusés" if rejected else "")
                         + ("" if ok else " : la page ne suit pas le modèle, passage au LLM"))
        return {"products": new if ok else {}, "stats": {"css": len(new)} if ok else {}, "step_ok": ok}

    def extract_llm(state: SiteState) -> dict:
        url = state["current"]["url"]
        if err := ensure_loaded(url):
            return {"step_ok": False, "errors": [f"{url} : {err}"]}
        parts = session._parts.get(url) or []
        found = {}
        for i, text in enumerate(parts, 1):
            feedback = ""
            for _ in range(2):  # 1 extraction + 1 correction
                user = (f"Consigne : {state['task']}\nPage : {url} (partie {i}/{len(parts)})\n\n"
                        f"{text}{feedback}")
                try:
                    args = extractor([{"role": "system", "content": EXTRACT_PROMPT},
                                      {"role": "user", "content": user}])
                except ValueError as e:
                    feedback = (f"\n\n---\nTa réponse précédente était mal formée ({e}). Renvoie tous "
                                "les produits avec un JSON valide, sans description.")
                    continue
                new, rejected = keep_verified(as_product_list(args.get("products")), "llm")
                found.update(new)
                if not rejected:
                    break
                feedback = ("\n\n---\nCes produits ont été REFUSÉS car ils ne correspondent pas au texte. "
                            "Renvoie uniquement ceux-là, corrigés :\n" + "\n".join(rejected))
        on_event("tool", f"LLM → {len(found)} produits")
        return {"products": found, "stats": {"llm": len(found)}, "step_ok": bool(found)}

    # ---------- routage ----------
    def after_jsonld(state: SiteState) -> str:
        if state["step_ok"] or state["current"]["kind"] != "listing":
            return "pop"
        if not state.get("has_prices"):
            return "pop"  # aucune page de prix : page de catégorie sans produits, contact...
        if state.get("selectors"):
            return "extract_css"
        return "extract_llm" if state.get("selectors_failed") else "learn_selectors"

    g = StateGraph(SiteState)
    for name, node in [("discover", discover), ("pop", pop), ("fetch", fetch),
                       ("extract_jsonld", extract_jsonld), ("learn_selectors", learn_selectors),
                       ("extract_css", extract_css), ("extract_llm", extract_llm)]:
        g.add_node(name, node)
    g.add_edge(START, "discover")
    g.add_edge("discover", "pop")
    g.add_conditional_edges("pop", lambda s: "fetch" if s.get("current") else END, ["fetch", END])
    g.add_conditional_edges("fetch", lambda s: "extract_jsonld" if s["page_ok"] else "pop",
                            ["extract_jsonld", "pop"])
    g.add_conditional_edges("extract_jsonld", after_jsonld,
                            ["pop", "extract_css", "learn_selectors", "extract_llm"])
    g.add_conditional_edges("learn_selectors",
                            lambda s: "extract_css" if s.get("selectors") else "extract_llm",
                            ["extract_css", "extract_llm"])
    g.add_conditional_edges("extract_css", lambda s: "pop" if s["step_ok"] else "extract_llm",
                            ["pop", "extract_llm"])
    g.add_edge("extract_llm", "pop")
    return g


def keep_latest_checkpoint(saver: SqliteSaver, thread_id: str) -> None:
    """Supprime les anciens checkpoints d'une exécution (seul le dernier sert à reprendre).
    Sinon le fichier grossit à chaque étape : l'état complet (produits, file) y est réécrit.
    (SqliteSaver.prune n'est pas implémenté dans langgraph-checkpoint-sqlite.)"""
    with saver.lock, saver.conn:
        for table in ("checkpoints", "writes"):
            saver.conn.execute(
                f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_id < "
                "(SELECT MAX(checkpoint_id) FROM checkpoints WHERE thread_id = ?)",
                (thread_id, thread_id))


def run_site(
    task: str,
    start_url: str,
    max_pages: int = config.SITE_MAX_PAGES,
    on_event: Callable[[str, str], None] = lambda kind, text: print(f"[{kind}] {text}"),
    output_name: str = "site",
    resume: bool = True,
) -> ScrapeResult:
    """Scrape tout le site. Même résultat que run_agent / run_graph.
    resume=True : si une exécution précédente (même URL + même consigne) n'est pas finie,
    on la reprend au lieu de recommencer."""
    session = ScrapeSession(max_pages=max_pages, start_url=start_url, keep_history=False)
    extractor = Extractor(on_event)
    thread_id = hashlib.sha1(f"{start_url}|{task}".encode()).hexdigest()[:16]
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": max_pages * 10 + 100}
    errors: list[str] = []

    with SqliteSaver.from_conn_string(str(config.CHECKPOINT_DB)) as saver:
        graph = build_site_graph(session, extractor, on_event).compile(checkpointer=saver)
        previous = graph.get_state(cfg)
        inputs = {"task": task, "start_url": start_url, "queue": [], "visited": [],
                  "products": {}, "stats": {}, "errors": []}
        if resume and previous.values and (previous.next or previous.values.get("queue")):
            session.pages_visited = list(previous.values.get("visited", []))
            on_event("warning", f"Reprise de l'exécution précédente : "
                                f"{len(previous.values.get('products', {}))} produits, "
                                f"{len(session.pages_visited)} pages déjà visitées.")
            if not previous.next:  # finie à cause de la limite de pages : on repart de "pop"
                graph.update_state(cfg, {"errors": []}, as_node="discover")
            inputs = None
        else:
            saver.delete_thread(thread_id)
        try:
            for i, _ in enumerate(graph.stream(inputs, cfg, stream_mode="values", durability="sync")):
                if i % 50 == 49:
                    keep_latest_checkpoint(saver, thread_id)
        except (openai.APIStatusError, openai.APIConnectionError) as e:
            errors.append(describe_api_error(e, extractor.model)
                          + " Relance avec la même URL et la même consigne pour reprendre.")
        state = graph.get_state(cfg).values  # le dernier checkpoint fait foi
        keep_latest_checkpoint(saver, thread_id)

    products = list(state.get("products", {}).values())
    stats = state.get("stats", {})
    visited = state.get("visited", [])
    summary = (f"Site entier ({state.get('mode', '?')}) : {len(products)} produits uniques, "
               f"{len(visited)} pages visitées, {len(state.get('queue', []))} encore en file. "
               f"Trouvés par JSON-LD : {stats.get('jsonld', 0)}, sélecteurs CSS : {stats.get('css', 0)}, "
               f"LLM : {stats.get('llm', 0)}. Appels au LLM : {extractor.calls}.")
    result = ScrapeResult(products=products, pages_visited=visited, summary=summary,
                          errors=state.get("errors", []) + errors)
    if products:
        result.json_path, result.csv_path = _export(products, output_name)
    return result


if __name__ == "__main__":
    print(build_site_graph(ScrapeSession(), Extractor(print), print).compile().get_graph().draw_mermaid())
