"""Agent 2 — le Navigateur (exploration du site + recherche web).

Il décide QUELLES pages visiter :
- scraper un site : la page de départ et sa pagination, ou tout le site (sitemap, sinon
  le LLM choisit les catégories dans les menus ; le code suit ensuite sous-catégories et pagination) ;
- comparer des prix : il cherche sur le web, puis le LLM choisit les vraies boutiques.
Il charge ensuite les pages une par une et les confie à l'Extracteur.
"""
from urllib.parse import urljoin, urlparse

import prompts
from agents.base import BaseAgent, tool
from core import config
from services.browser.scraper import ScrapeSession
from services.discovery.links import canonical, page_links, subcategory_links
from services.discovery.pagination import pagination_links
from services.discovery.sitemap import sitemap_urls
from services.extraction.jsonld import extract_jsonld
from services.extraction.llm import MENU_PROMPT, MENU_TOOL
from services.persistence import blocked_sites
from services.price_comparison.price_search import _site, search_candidates

MAX_MENU_CHARS = 12000  # liste de liens envoyée au LLM (~3 000 tokens)

SHOPS_TOOL = tool("choose_shops", "Pages de boutiques à visiter.", {
    "urls": {"type": "array", "items": {"type": "string"}},
    "reason": {"type": "string"},
}, ["urls"])


class Navigator(BaseAgent):
    name = "Navigateur"
    icon = "🧭"

    def run(self, state: dict) -> dict:
        update: dict = {"messages": [], "errors": []}
        queue = list(state.get("queue", []))
        plan = state["plan"]
        if state.get("instruction"):  # nouvelle mission ou nouvelle stratégie de l'Orchestrateur
            if state["instruction"] == "whole_site":
                plan = update["plan"] = {**plan, "scope": "site"}
            planned = self._plan_pages(state, state["instruction"])
            update["errors"] += planned.pop("errors", [])
            update["messages"] += planned.pop("messages", [])
            queue = self._enqueue(state, queue, planned["items"])
            update["instruction"] = ""
            update["shops_read"] = 0  # nouveau budget de boutiques lues pour cette tentative

        visited = list(state.get("visited", []))
        session = self.ws.session
        shops_read = update.get("shops_read", state.get("shops_read", 0))
        max_sites = self.ws.options.get("max_sites", config.PRICE_MAX_SITES)
        while queue:
            if plan["mission"] == "scrape" and len(session.pages_visited) >= session.max_pages:
                self.on_event("warning", f"Limite de {session.max_pages} pages atteinte "
                                         f"({len(queue)} pages encore en file).")
                break
            if plan["mission"] == "compare" and shops_read >= max_sites:
                break  # assez de boutiques lues : les pages de réserve ne servent plus
            item = queue.pop(0)
            if item["url"] in visited:
                continue
            visited.append(item["url"])
            if err := self._load(item["url"], plan["mission"]):
                self.on_event("warning", f"{item['url']} : {err}")
                update["errors"].append(f"{item['url']} : {err}")
                continue
            self.on_event("tool", f"[{len(visited)}] {item['url']}")
            if plan["mission"] == "compare":
                update["shops_read"] = shops_read + 1
            if item["kind"] == "listing":
                queue = self._enqueue(state, queue, self._follow_links(item, plan), visited)
            return {**update, "queue": queue, "visited": visited, "current": item,
                    "corrections": 0, "feedback": "", "next_agent": "extractor"}

        update["messages"].append(self.message(
            "Orchestrateur", f"plus de page à visiter ({len(visited)} pages vues)."))
        return {**update, "queue": queue, "visited": visited, "current": None,
                "exhausted": True, "next_agent": "orchestrator"}

    # ---------- choisir les pages ----------
    def _plan_pages(self, state: dict, strategy: str) -> dict:
        plan = state["plan"]
        opts = self.ws.options
        if self.ws.session is None:
            if plan["mission"] == "scrape":
                self.ws.session = ScrapeSession(max_pages=opts.get("max_pages", config.DEFAULT_MAX_PAGES),
                                                start_url=plan["start_url"], keep_history=False)
            else:  # une page par boutique, sur des sites différents
                self.ws.session = ScrapeSession(max_pages=10_000, keep_history=False)
        if plan["mission"] == "compare":
            return self._choose_shops(state)
        start = plan["start_url"]
        if strategy == "start_as_listing" or (strategy == "start" and plan["scope"] == "listing"):
            return {"items": [{"url": start, "kind": "listing", "depth": 0}]}
        return self._discover(state, start)

    def _discover(self, state: dict, start: str) -> dict:
        """Tout le site : sitemap avec JSON-LD si possible, sinon catégories choisies par le LLM."""
        session = self.ws.session
        self.on_event("tool", "Recherche d'un sitemap...")
        urls = sitemap_urls(session, start)
        if urls:
            for u in dict.fromkeys(urls[i * len(urls) // 3] for i in range(min(3, len(urls)))):
                if session._check_before_visit(u) or session.load_page(u):
                    continue
                if extract_jsonld(session.last_html, u):
                    msg = self.message("Extracteur", f"le sitemap liste {len(urls)} fiches produit avec "
                                                     "JSON-LD : extraction sans LLM possible.")
                    return {"items": [{"url": x, "kind": "product", "depth": 0} for x in urls],
                            "messages": [msg]}
        if err := self._load(start, "scrape"):  # la page de départ a pu être déjà visitée (nouvelle stratégie)
            return {"items": [], "errors": [f"{start} : {err}"]}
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
            self.on_event("tool", f"Choix des catégories parmi {len(lines)} liens...")
            args = self.ask(MENU_PROMPT, f"Consigne : {state['plan']['task']}\nSite : {start}\n\n"
                                         "Liens :\n" + "\n".join(lines), MENU_TOOL) or {}
            proposed = args.get("category_urls") or []
            proposed = [proposed] if isinstance(proposed, str) else proposed
            chosen = [u for u in dict.fromkeys(canonical(urljoin(start, str(x))) for x in proposed)
                      if u in known]  # jamais d'URL inventée
        if not chosen:
            return {"items": [{"url": start, "kind": "listing", "depth": 0}],
                    "messages": [self.message("Extracteur", "aucune catégorie trouvée : "
                                                            "la page d'accueil est traitée comme une liste.")]}
        self.on_event("text", "Catégories choisies :\n" + "\n".join(f"- {u}" for u in chosen))
        return {"items": [{"url": u, "kind": "listing", "depth": 0 if u == start else 1} for u in chosen]}

    def _choose_shops(self, state: dict) -> dict:
        """Recherche web, puis le LLM classe les pages de vraies boutiques.
        On en garde deux fois plus que nécessaire : si une boutique refuse les robots,
        la suivante prend sa place (le Navigateur s'arrête après max_sites boutiques lues)."""
        plan, opts = state["plan"], self.ws.options
        max_sites = opts.get("max_sites", config.PRICE_MAX_SITES)
        blocked = blocked_sites.load()
        skip = {_site(u) for u in state.get("visited", [])} | blocked
        self.on_event("tool", f"recherche web → « {plan['product']} » ({config.COUNTRIES[plan['country']]['name']})"
                      + (f", {len(blocked)} site(s) qui refusent les robots ignorés" if blocked else ""))
        try:
            candidates = search_candidates(plan["product"], plan["country"], max_sites * 2,
                                           opts.get("use_google", True), self.on_event, skip,
                                           attempt=state.get("retries", 0))
        except Exception as e:  # ddgs lève ses propres erreurs (quota, réseau)
            return {"items": [], "errors": [f"La recherche web a échoué : {e}"]}
        if not candidates:
            return {"items": [], "errors": ["Aucune boutique trouvée pour ce produit."]}
        lines = [f"{i} | {_site(c['url'])} | {c['title'][:80]} | {c['url']}" for i, c in enumerate(candidates, 1)]
        args = self.ask(prompts.load("navigator_shops").format(product=plan["product"], max_sites=max_sites * 2),
                        "\n".join(lines), SHOPS_TOOL) or {}
        known = {c["url"] for c in candidates}
        chosen = [u for u in dict.fromkeys(str(x) for x in (args.get("urls") or [])) if u in known]
        if not chosen:  # pas de réponse utilisable : les premiers résultats
            chosen = [c["url"] for c in candidates]
        chosen = chosen[:max_sites * 2]
        msg = self.message("Extracteur", f"{len(chosen)} pages retenues sur {len(candidates)} résultats "
                                         f"(j'en lirai {max_sites} au plus) : " + ", ".join(_site(u) for u in chosen))
        return {"items": [{"url": u, "kind": "shop", "depth": 0} for u in chosen], "messages": [msg]}

    # ---------- visiter ----------
    def _load(self, url: str, mission: str) -> str | None:
        session, opts = self.ws.session, self.ws.options
        if mission == "compare":
            if opts.get("respect_robots") and not session.http.allowed_by_robots(url):
                return "interdit par robots.txt"
            err = session.load_page(url, use_browser=opts.get("use_browser", False))
            if err and any(f"{code} Client Error" in err for code in (401, 403)):
                blocked_sites.add(_site(url))  # il refuse les robots : on ne lui redonnera pas de place
                return f"{err.split(' for url')[0]} (site qui refuse les robots, mémorisé)"
            return err
        if session.last_url == url:  # déjà chargée pendant la découverte
            return None
        # déjà téléchargée pendant la découverte (test du sitemap) : on la recharge sans la refuser
        err = None if url in session.pages_visited else session._check_before_visit(url)
        return err or session.load_page(url)

    def _follow_links(self, item: dict, plan: dict) -> list[dict]:
        """Pagination toujours ; sous-catégories seulement quand on explore tout le site."""
        links = page_links(self.ws.session.last_html, item["url"])
        new = [{"url": u, "kind": "listing", "depth": item["depth"]}
               for u in pagination_links(links, item["url"])]
        if plan.get("scope") == "site" and 1 <= item["depth"] < 3:
            new += [{"url": u, "kind": "listing", "depth": item["depth"] + 1}
                    for u in subcategory_links(links, item["url"])]
        return new

    @staticmethod
    def _enqueue(state: dict, queue: list, items: list, visited: list | None = None) -> list:
        known = set(visited if visited is not None else state.get("visited", [])) | {q["url"] for q in queue}
        for item in items:
            if item["url"] not in known:
                known.add(item["url"])
                queue.append(item)
        return queue
