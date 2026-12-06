"""Agent 3 — l'Extracteur.

Pour chaque page, il choisit la méthode la moins chère qui fonctionne :
JSON-LD (gratuit) → balises meta (comparateur) → sélecteurs CSS qu'il apprend une fois
par site avec le LLM → lecture de la page par le LLM.
Quand le Contrôleur qualité refuse des produits, il corrige sa réponse ou change de méthode.
"""
import json

import openai

from agents.base import BaseAgent
from core import config
from core.exceptions import describe_api_error
from models.product import PRICE_RE
from services.extraction.css import apply_selectors, compact_html
from services.extraction.jsonld import extract_jsonld
from services.extraction.llm import EXTRACT_PROMPT, REPORT_TOOL, SELECTORS_PROMPT, SELECTORS_TOOL
from services.extraction.meta import extract_meta
from services.price_comparison.price_search import _llm_offers
from services.validation.product_validator import as_product_list, validate_products

MAX_PRICE_PARTS = 3  # parties de page lues par le LLM au plus (comparaison de prix)
# Une page avec au moins autant de prix affichés liste plusieurs offres (comparateur, liste) :
# un seul prix en JSON-LD (souvent le « à partir de ») ne la résume pas.
MANY_PRICES = 4


class Extractor(BaseAgent):
    name = "Extracteur"
    icon = "🔍"

    def run(self, state: dict) -> dict:
        page = state["current"]
        if state["plan"]["mission"] == "compare":
            out = self._extract_offers(state, page)
        elif state.get("feedback"):
            out = self._correct(state, page)
        else:
            out = self._extract_products(state, page)
        n = len(out.get("candidates", []))
        label = {"jsonld": "JSON-LD", "meta": "balises meta", "css": "sélecteurs CSS",
                 "llm": "lecture par le LLM", "none": "aucune"}[out["method"]]
        out["messages"] = [self.message("Contrôleur qualité", f"{n} candidat(s) sur {page['url']} ({label}).")]
        out["next_agent"] = "quality_check"
        return out

    # ---------- scraper un site ----------
    def _extract_products(self, state: dict, page: dict) -> dict:
        session = self.ws.session
        url = page["url"]
        found = extract_jsonld(session.last_html, url)
        if len(found) >= (3 if page["kind"] == "listing" else 1):
            return {"candidates": found, "method": "jsonld"}
        text = session._page_texts[-1] if session._page_texts else ""
        if page["kind"] == "product" or not PRICE_RE.search(text):
            return {"candidates": [], "method": "none"}  # page sans prix (catégorie vide, contact...)
        selectors = state.get("selectors")
        update: dict = {}
        if not selectors and not state.get("selectors_failed"):
            selectors = self._learn_selectors(url)
            update = {"selectors": selectors, "selectors_failed": selectors is None}
        if selectors:
            return {**update, "candidates": apply_selectors(session.last_html, url, selectors), "method": "css"}
        return {**update, "candidates": self._read_with_llm(state, url), "method": "llm"}

    def _learn_selectors(self, url: str) -> dict | None:
        """Le LLM écrit des sélecteurs CSS ; l'Extracteur les teste lui-même (3 essais)."""
        session = self.ws.session
        snippet = compact_html(session.last_html)
        feedback = ""
        for attempt in range(1, 4):
            self.on_event("tool", f"Apprentissage des sélecteurs CSS du site (essai {attempt}/3)...")
            sel = self.ask(SELECTORS_PROMPT, f"Page : {url}\n\nExtrait du HTML :\n{snippet}{feedback}",
                           SELECTORS_TOOL, attempts=1)  # la boucle fait déjà les nouveaux essais
            if sel is None:
                feedback = "\n\n---\nTa réponse précédente était mal formée : réessaie."
                continue
            sel = {k: v for k, v in sel.items() if isinstance(v, str) and v.strip()}
            items = apply_selectors(session.last_html, url, sel) if sel.get("card") else []
            new, rejected = validate_products(items, session)
            priced = sum(1 for p in new.values() if p["price"] is not None)
            if len(new) >= 2 and len(new) >= 0.8 * len(items) and priced >= 0.8 * len(new):
                self.on_event("text", "Sélecteurs appris : " + json.dumps(sel, ensure_ascii=False))
                return sel
            feedback = (f"\n\n---\nAvec tes sélecteurs {json.dumps(sel, ensure_ascii=False)} : "
                        f"{len(items)} cartes trouvées, {len(new)} validées par le garde-fou, "
                        f"{priced} avec un prix."
                        + ("\nProblèmes :\n" + "\n".join(rejected[:5]) if rejected else "")
                        + "\nCorrige les sélecteurs.")
        self.on_event("warning", "Sélecteurs non fiables : lecture des pages par le LLM.")
        return None

    def _read_with_llm(self, state: dict, url: str, feedback: str = "",
                       only_parts_with: list[str] | None = None) -> list[dict]:
        parts = self.ws.session._parts.get(url) or []
        found = []
        for i, text in enumerate(parts, 1):
            if only_parts_with is not None and not any(name in text for name in only_parts_with):
                continue
            user = f"Consigne : {state['plan']['task']}\nPage : {url} (partie {i}/{len(parts)})\n\n{text}"
            if feedback:
                user += "\n\n---\n" + feedback
            args = self.ask(EXTRACT_PROMPT, user, REPORT_TOOL)
            if args is not None:
                found += as_product_list(args.get("products"))
        return found

    def _correct(self, state: dict, page: dict) -> dict:
        """Réponse au Contrôleur qualité : corriger les produits refusés, ou changer de méthode."""
        if state.get("method") == "css":  # les sélecteurs ne marchent pas sur cette page
            return {"candidates": self._read_with_llm(state, page["url"]), "method": "llm"}
        names = [line[2:].rsplit(" : ", 1)[0] for line in state["feedback"].splitlines() if line.startswith("- ")]
        feedback = ("Ces produits de ta réponse précédente ont été REFUSÉS car ils ne correspondent "
                    "pas au texte. Renvoie uniquement ceux-là, corrigés (ou rien s'ils n'existent pas "
                    "dans le texte) :\n" + state["feedback"])
        return {"candidates": self._read_with_llm(state, page["url"], feedback, names), "method": "llm"}

    # ---------- comparer des prix ----------
    def _extract_offers(self, state: dict, page: dict) -> dict:
        session = self.ws.session
        html, url = session.last_html, page["url"]
        structured, method = [], "none"
        for name, extract in (("jsonld", extract_jsonld), ("meta", extract_meta)):
            offers = extract(html, url)
            if any(o.get("price") not in (None, "") for o in offers):
                source = "JSON-LD" if name == "jsonld" else "meta"
                structured, method = [{**o, "source": source} for o in offers], name
                break
        text = session._page_texts[-1] if session._page_texts else ""
        if structured and (len(structured) > 1 or len(PRICE_RE.findall(text)) < MANY_PRICES):
            return {"candidates": structured, "method": method}
        # Les parties de la page qui affichent des prix (un comparateur en a souvent plusieurs)
        parts = [t for t in (session._parts.get(url) or []) if PRICE_RE.search(t)][:MAX_PRICE_PARTS]
        if not parts or not self.ws.options.get("use_llm", True):
            return {"candidates": structured, "method": method}
        if structured:
            self.on_event("text", "Un seul prix en données structurées, mais la page en affiche beaucoup : "
                                  "c'est sans doute un comparateur, je lis toutes ses offres.")
        offers = []
        for i, text in enumerate(parts, 1):
            self.on_event("tool", f"lecture de la page par le LLM ({i}/{len(parts)}) → {url}")
            try:
                self.llm._wait_for_quota(len(text) // 4 + 800 + config.MAX_OUTPUT_TOKENS)
                self.llm.calls += 1
                # _llm_offers garde seulement les offres dont le nom ET le prix sont écrits sur la page
                offers += _llm_offers(self.llm.client, self.llm.model, state["plan"]["product"],
                                      {"url": url, "text": text})
            except (openai.APIStatusError, openai.APIConnectionError) as e:
                self.on_event("warning", describe_api_error(e, self.llm.model))
                break
        return {"candidates": structured + offers, "method": "llm" if offers else method}

