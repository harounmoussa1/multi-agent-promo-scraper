"""Agent 4 — le Contrôleur qualité (vérification + analyse).

Pendant la mission, il contrôle chaque lot de l'Extracteur avec le garde-fou du code
(Pydantic, nom/URL/prix présents sur la page) et lui renvoie les produits refusés à corriger.
À la fin, il analyse : prix aberrants écartés, offres d'un autre modèle repérées par le LLM,
classement, statistiques, export, et un rapport rédigé (chiffres calculés par le code).
"""
import json
import re
import statistics

import requests

import prompts
from agents.base import BaseAgent, tool
from core import config
from models.scrape_job import compute_stats
from services.persistence.exporter import export
from services.price_comparison.price_search import _finalize, _norm, _sort_key, get_rates
from services.validation.product_validator import validate_products

# Catégories que le LLM doit choisir pour chaque offre douteuse : seules les 4 premières
# sont écartées par le code (une variante non précisée par la recherche est gardée)
EXCLUDED_KINDS = {"autre_modele": "autre modèle", "autre_capacite": "autre capacité",
                  "pack_ou_lot": "pack ou lot", "accessoire": "accessoire ou pièce"}
REVIEW_TOOL = tool("review_offers", "Classe les offres douteuses.", {
    "offers": {"type": "array", "items": {"type": "object", "properties": {
        "number": {"type": "integer"},
        "kind": {"type": "string", "enum": [*EXCLUDED_KINDS, "variante_non_precisee"]}},
        "required": ["number", "kind"]}},
}, ["offers"])

WRITE_TOOL = tool("write_report", "Rapport final pour l'utilisateur.",
                  {"report": {"type": "string"}}, ["report"])


class QualityController(BaseAgent):
    name = "Contrôleur qualité"
    icon = "✅"

    def __init__(self, workspace, on_event):
        super().__init__(workspace, on_event, model=config.LIGHT_MODEL)  # tâches courtes

    # ---------- 1. contrôle de chaque lot ----------
    def check(self, state: dict) -> dict:
        if state["plan"]["mission"] == "compare":
            return self._check_offers(state)
        session = self.ws.session
        method = state.get("method", "none")
        new, rejected = validate_products(state.get("candidates", []), session, trusted=method == "jsonld")
        base = {"candidates": [], "next_agent": "navigator", "feedback": "", "corrections": 0}

        if method == "css" and not (new and len(rejected) <= len(new)):
            # la page ne suit pas le modèle appris : on ne garde rien et on demande une autre méthode
            return {**base, "feedback": "css", "next_agent": "extractor",
                    "messages": [self.message("Extracteur", f"sélecteurs CSS non fiables sur cette page "
                                                            f"({len(new)} validés, {len(rejected)} refusés) : "
                                                            "lis-la avec le LLM.")]}
        text = session._page_texts[-1] if session._page_texts else ""
        # Un nom absent de la page = produit inventé : rien à corriger. Sinon l'URL ou le prix est faux.
        correctable = [r for r in rejected if r[2:].rsplit(" : ", 1)[0] in text]
        out = {**base, "products": new, "stats": {method: len(new)} if new else {}}
        if rejected:
            self.on_event("warning", "Garde-fou :\n" + "\n".join(rejected))
        if method == "llm" and correctable and state.get("corrections", 0) < config.MULTI_MAX_CORRECTIONS:
            return {**out, "feedback": "\n".join(correctable), "next_agent": "extractor",
                    "corrections": state.get("corrections", 0) + 1,
                    "messages": [self.message("Extracteur", f"{len(new)} acceptés, {len(correctable)} à corriger "
                                                            "(URL ou prix différents de la page).")]}
        total = len({**state.get("products", {}), **new})
        return {**out, "messages": [self.message("Navigateur", f"{len(new)} acceptés, {len(rejected)} refusés "
                                                               f"(total : {total}). Page suivante.")]}

    def _check_offers(self, state: dict) -> dict:
        plan, opts = state["plan"], self.ws.options
        page = state["current"]
        offers = _finalize(state.get("candidates", []), page["url"], plan["product"], plan["country"],
                           plan["currency"], self._rates(plan["currency"]), opts.get("new_only", False))
        method = state.get("method", "none")
        kept = {f"{o['url']}|{o['name']}|{o['site']}": o for o in offers}
        dropped = len(state.get("candidates", [])) - len(offers)
        why = f", {dropped} écartée(s) (autre produit, accessoire, autre pays ou trop de variantes)" if dropped > 0 else ""
        return {"products": kept, "stats": {method: len(kept)} if kept else {}, "candidates": [],
                "next_agent": "navigator",
                "messages": [self.message("Navigateur", f"{len(kept)} offre(s) retenue(s){why}.")]}

    def _rates(self, currency: str) -> dict:
        if "rates" not in self.ws.cache:
            try:
                self.ws.cache["rates"] = get_rates(currency)
            except (requests.RequestException, KeyError, ValueError) as e:
                self.on_event("warning", f"Taux de change indisponibles ({e}) : seuls les prix déjà en "
                                         f"{currency} seront comparés.")
                self.ws.cache["rates"] = {}
        return self.ws.cache["rates"]

    # ---------- 2. analyse finale et rapport ----------
    def report(self, state: dict) -> dict:
        plan = state.get("plan") or {}
        items = list(state.get("products", {}).values())
        notes = []
        if plan.get("mission") == "compare":
            items, notes = self._analyse_offers(items, plan)
            col = f"prix ({plan['currency']})"
            prices = [o[col] for o in items if o[col] is not None]
            summary = {"mission": "comparaison de prix", "produit": plan["product"],
                       "offres": len(items), "devise": plan["currency"],
                       "moins_cher": ({"prix": min(prices), "site": min(items, key=lambda o: o[col] or 1e18)["site"]}
                                      if prices else None),
                       "plus_cher": max(prices) if prices else None}
            name = "multi_prix_" + (re.sub(r"[^a-z0-9]+", "_", _norm(plan["product"]))[:40] or "produit")
        else:
            s = compute_stats(items)
            stats = {}  # champs nommés : le LLM ne doit pas deviner ce que veut dire un tuple
            if "min_price" in s:
                stats.update({"devise": s["currency"], "prix_moyen": s["avg_price"],
                              "moins_cher": {"nom": s["min_price"][1], "prix": s["min_price"][0]},
                              "plus_cher": {"nom": s["max_price"][1], "prix": s["max_price"][0]}})
            if "best_rated" in s:
                stats["mieux_note"] = {"nom": s["best_rated"][0], "note_sur_5": s["best_rated"][1],
                                       "nombre_avis": s["best_rated"][2]}
            summary = {"mission": "scraping de site", "url": plan.get("start_url"),
                       "produits": len(items), "statistiques": stats}
            name = "multi_produits"
        summary.update({"pages_visitees": len(state.get("visited", [])),
                        "produits_par_methode": state.get("stats", {}),
                        "erreurs": len(state.get("errors", [])), "remarques": notes})
        json_path = csv_path = None
        if items:
            json_path, csv_path = export(items, name)
        args = self.ask(prompts.load("quality_report"),
                        json.dumps(summary, ensure_ascii=False, default=str), WRITE_TOOL) or {}
        report = str(args.get("report") or "").strip() or self._plain_report(summary)
        return {"final": items, "report": report, "next_agent": "end",
                "export": {"json": json_path, "csv": csv_path},
                "messages": [self.message("Orchestrateur", f"rapport prêt ({len(items)} résultat(s)).")]}

    def _analyse_offers(self, offers: list[dict], plan: dict) -> tuple[list[dict], list[str]]:
        col = f"prix ({plan['currency']})"
        notes = []
        # Même vendeur, même prix, même nom : une seule offre (vue sur deux comparateurs)
        unique = {}
        for o in offers:
            vendor = _norm(o["site"]).replace(" ", "").removesuffix("fr").removesuffix("com")
            unique.setdefault((vendor, o[col], _norm(o["name"])), o)
        if len(unique) < len(offers):
            notes.append(f"{len(offers) - len(unique)} doublon(s) retiré(s).")
            offers = list(unique.values())
        # Prix anormalement bas (accessoire, prix « à partir de », mensualité) : écartés
        prices = [o[col] for o in offers if o[col]]
        if len(prices) >= 3:
            floor = statistics.median(prices) * 0.35
            low = [o for o in offers if (o[col] or floor) < floor]
            if low:
                notes.append(f"{len(low)} offre(s) écartée(s) : prix trop bas pour être le même produit.")
                offers = [o for o in offers if o not in low]
        # Le LLM repère les offres d'un autre modèle (ex : « Pro » quand on cherche le modèle de base)
        if len(offers) >= 2:
            lines = [f"{i} | {o[col] if o[col] is not None else o['prix affiché']} | {o['site']} | {o['name']}"
                     for i, o in enumerate(offers, 1)]
            args = self.ask(prompts.load("quality_review").format(product=plan["product"]),
                            "\n".join(lines), REVIEW_TOOL) or {}
            out = {}
            for x in args.get("offers") or []:
                if (isinstance(x, dict) and isinstance(x.get("number"), int) and 1 <= x["number"] <= len(offers)
                        and x.get("kind") in EXCLUDED_KINDS):
                    out[x["number"] - 1] = EXCLUDED_KINDS[x["kind"]]
            if out:
                self.on_event("warning", "Offres écartées par le Contrôleur qualité :\n"
                              + "\n".join(f"- {offers[i]['name']} ({r})" for i, r in out.items()))
                notes.append(f"{len(out)} offre(s) écartée(s) : pas exactement le produit recherché.")
                offers = [o for i, o in enumerate(offers) if i not in out]
        offers.sort(key=_sort_key(plan["currency"]))
        return offers, notes

    @staticmethod
    def _plain_report(summary: dict) -> str:
        """Rapport sans LLM (si le modèle ne répond pas)."""
        return " ".join(f"{k} : {v}." for k, v in summary.items() if v not in (None, [], {}))
