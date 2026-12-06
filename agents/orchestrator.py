"""Agent 1 — l'Orchestrateur (superviseur).

Il comprend la demande, choisit la mission (scraper un site ou comparer des prix),
délègue au Navigateur, puis juge le bilan quand il n'y a plus de pages : terminer,
ou demander une autre stratégie. Le code borne ses décisions (URL réelle, pays et
devise connus, nombre de nouvelles tentatives limité).
"""
import prompts
from agents.base import BaseAgent, tool
from core import config

PLAN_TOOL = tool("make_plan", "Plan de la mission.", {
    "mission": {"type": "string", "enum": ["scrape", "compare"]},
    "start_url": {"type": "string", "description": "URL de départ (mission scrape)"},
    "scope": {"type": "string", "enum": ["listing", "site"]},
    "product": {"type": "string", "description": "Produit à comparer (mission compare)"},
    "country": {"type": "string", "description": "Code pays (FR, TN...) ou chaîne vide"},
    "reason": {"type": "string"},
}, ["mission", "reason"])

DECIDE_TOOL = tool("decide", "Terminer la mission ou demander une autre stratégie.", {
    "action": {"type": "string", "enum": ["finish", "retry"]},
    "strategy": {"type": "string", "enum": ["whole_site", "start_as_listing", "more_shops"]},
    "reason": {"type": "string"},
}, ["action", "reason"])

# Stratégies de secours possibles selon la mission et le plan
STRATEGIES = {("scrape", "listing"): {"whole_site"},
              ("scrape", "site"): {"start_as_listing"},
              ("compare", None): {"more_shops"}}


class Orchestrator(BaseAgent):
    name = "Orchestrateur"
    icon = "🧠"

    def __init__(self, workspace, on_event):
        super().__init__(workspace, on_event, model=config.LIGHT_MODEL)  # tâches courtes

    def run(self, state: dict) -> dict:
        return self.review(state) if state.get("plan") else self.plan(state)

    # ---------- 1. planifier ----------
    def plan(self, state: dict) -> dict:
        opts = self.ws.options
        request = state["request"]
        user = (f"Demande : {request}\n"
                f"Options de l'interface : url={opts.get('url') or '(aucune)'}, "
                f"pays={opts.get('country') or '(non précisé)'}")
        args = self.ask(prompts.load("orchestrator_plan"), user, PLAN_TOOL) or {}
        plan = self._checked_plan(args, request)
        if not plan:
            return {"errors": ["Demande incomprise : donne une URL à scraper ou un produit à comparer."],
                    "next_agent": "end",
                    "messages": [self.message("Utilisateur", "je n'ai pas compris la demande.")]}
        if plan["mission"] == "scrape":
            todo = (f"scraper {plan['start_url']} "
                    + ("en explorant tout le site" if plan["scope"] == "site" else "en suivant la pagination"))
        else:
            where = config.COUNTRIES[plan["country"]]["name"]
            todo = f"trouver les boutiques qui vendent « {plan['product']} » ({where}, prix en {plan['currency']})"
        reason = f" ({args['reason']})" if args.get("reason") else ""
        return {"plan": plan, "retries": 0, "next_agent": "navigator", "instruction": "start",
                "messages": [self.message("Navigateur", f"mission : {todo}.{reason}")]}

    def _checked_plan(self, args: dict, request: str) -> dict | None:
        """Le LLM propose, le code vérifie : jamais d'URL inventée, pays et devise connus."""
        opts = self.ws.options
        url = (opts.get("url") or "").strip()
        proposed_url = str(args.get("start_url") or "").strip()
        if not url and proposed_url.startswith(("http://", "https://")) and proposed_url in request:
            url = proposed_url
        mission = args.get("mission")
        if mission not in ("scrape", "compare"):  # pas de réponse du LLM : règle simple
            mission = "scrape" if url else "compare"
        if mission == "scrape" and not url:
            mission = "compare"
        if mission == "scrape":
            scope = args.get("scope") if args.get("scope") in ("listing", "site") else "listing"
            return {"mission": "scrape", "start_url": url, "scope": scope, "task": request}
        product = str(args.get("product") or "").strip() or request.strip()
        if not product:
            return None
        country = opts.get("country") or ""
        if not country and str(args.get("country") or "").upper() in config.COUNTRIES:
            country = str(args["country"]).upper()
        currency = opts.get("currency") or config.COUNTRIES[country]["currency"]
        return {"mission": "compare", "product": product, "country": country,
                "currency": currency, "task": request}

    # ---------- 2. juger le bilan ----------
    def review(self, state: dict) -> dict:
        plan = state["plan"]
        session = self.ws.session
        n = len(state.get("products", {}))
        key = (plan["mission"], plan.get("scope"))
        allowed = STRATEGIES.get(key, set())
        limit_hit = (plan["mission"] == "scrape" and session is not None
                     and len(session.pages_visited) >= session.max_pages)
        if state.get("retries", 0) >= config.MULTI_MAX_RETRIES or limit_hit or not allowed:
            why = "limite de pages atteinte" if limit_hit else "plus de stratégie à essayer"
            return self._finish(f"{n} résultat(s) validé(s), {why} : rédige le rapport.")

        bilan = (f"Demande : {state['request']}\nMission : {plan}\n"
                 f"Pages visitées : {len(state.get('visited', []))}\n"
                 f"Résultats validés : {n} (par méthode : {state.get('stats', {})})\n"
                 f"Erreurs : {len(state.get('errors', []))}\n"
                 f"Stratégies possibles : {', '.join(sorted(allowed))}")
        args = self.ask(prompts.load("orchestrator_review"), bilan, DECIDE_TOOL) or {}
        reason = args.get("reason") or ""
        if args.get("action") == "retry" and args.get("strategy") in allowed:
            return {"retries": state.get("retries", 0) + 1, "next_agent": "navigator",
                    "instruction": args["strategy"], "exhausted": False,
                    "messages": [self.message("Navigateur", f"nouvelle stratégie « {args['strategy']} » : {reason}")]}
        return self._finish(f"{n} résultat(s) validé(s), mission terminée. {reason}".strip())

    def _finish(self, text: str) -> dict:
        return {"next_agent": "quality_report", "messages": [self.message("Contrôleur qualité", text)]}
