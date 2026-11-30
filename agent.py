"""L'agent de scraping : Llama 3.3 70B (via Groq) + des outils, dans une boucle.

Boucle "ReAct" :
  1. le modèle lit la consigne et l'historique
  2. il choisit un outil (fetch_page ou save_products)
  3. on exécute l'outil en Python et on lui renvoie le résultat
  4. on recommence jusqu'à ce qu'il réponde sans appeler d'outil (= tâche finie)
"""
import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import openai
from openai import OpenAI

import config
from tools import TOOL_SCHEMAS, ScrapeSession

SYSTEM_PROMPT = """Tu es un agent de scraping spécialisé dans les sites e-commerce.

Ta méthode :
1. Ouvre l'URL de départ avec fetch_page (il gère aussi les sites en JavaScript).
   Chaque page ne s'ouvre qu'une fois : son texte reste ensuite dans la conversation.
2. Repère TOUS les produits de la page : nom, prix, note, nombre d'avis, description, URL.
   Utilise le nom complet (texte du lien) et donne le prix en nombre
   (ex: "$1,099.99" -> price=1099.99, currency="USD" ; "1 169,000 DT" -> price=1169, currency="TND").
   Une longue page est découpée en parties : enregistre chaque partie, puis lis la suivante (part=2...).
3. Appelle save_products avec les produits de la page, juste après l'avoir lue.
4. Si la consigne le demande, suis la pagination ou les catégories avec les liens [texte](url).
   N'ouvre pas la page de détail de chaque produit sauf si c'est nécessaire.
5. Respecte la limite de pages. Si un outil renvoie une erreur ou une interdiction, n'insiste pas.
6. Quand tu as fini, réponds SANS appeler d'outil avec un court résumé en français
   (2-3 phrases) de ce que tu as fait. Les statistiques sont calculées par le programme.

N'invente jamais de données : n'enregistre que ce qui est écrit sur la page.
Appelle les outils uniquement via le mécanisme d'appel de fonctions, jamais dans ton texte."""

OLD_PAGE_PLACEHOLDER = "[Page déjà lue et traitée : contenu retiré pour économiser la mémoire.]"
_LINK_RE = re.compile(r"\[([^\]]{1,40})\]\((https?://[^)]+)\)")
_NAV_WORDS = ("next", "suivant", "page", "»", "›", "→", ">")


def _shrink_page(content: str) -> str:
    """Remplace le texte d'une page par un résumé court qui garde la pagination."""
    if content.startswith(OLD_PAGE_PLACEHOLDER):
        return content
    nav = [f"[{label}]({url})" for label, url in _LINK_RE.findall(content)
           if label.strip().isdigit() or any(w in label.lower() for w in _NAV_WORDS)
           or "page=" in url]
    out = OLD_PAGE_PLACEHOLDER
    if nav:
        out += "\nLiens de pagination de cette page : " + " ".join(dict.fromkeys(nav))
    return out


@dataclass
class ScrapeResult:
    products: list[dict]
    pages_visited: list[str]
    summary: str
    json_path: Path | None = None
    csv_path: Path | None = None
    errors: list[str] = field(default_factory=list)


def compute_stats(products: list[dict]) -> dict:
    """Statistiques calculées par le code (plus fiables que celles d'un LLM)."""
    priced = [p for p in products if p.get("price") is not None]
    rated = [p for p in products if p.get("rating") is not None]
    stats = {"count": len(products)}
    if priced:
        cheapest = min(priced, key=lambda p: p["price"])
        priciest = max(priced, key=lambda p: p["price"])
        stats["min_price"] = (cheapest["price"], cheapest["name"])
        stats["max_price"] = (priciest["price"], priciest["name"])
        stats["avg_price"] = round(sum(p["price"] for p in priced) / len(priced), 2)
        stats["currency"] = priced[0].get("currency") or ""
    if rated:
        best = max(rated, key=lambda p: (p["rating"], p.get("reviews_count") or 0))
        stats["best_rated"] = (best["name"], best["rating"], best.get("reviews_count"))
    return stats


def _forget_old_pages(messages: list[dict]) -> None:
    """Remplace le texte des pages déjà traitées par un court message.

    Chaque requête renvoie tout l'historique au modèle : sans ça, on dépasse vite
    la limite de tokens par minute de Groq. Une page est "traitée" quand le modèle
    a appelé save_products après l'avoir lue : on n'efface que celles-là."""
    last_save = 0  # 0 = aucun save_products encore : on n'efface aucune page
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and any(
            tc["function"]["name"] == "save_products" for tc in m.get("tool_calls", [])
        ):
            last_save = i
    for m in messages[:last_save]:
        if m["role"] == "tool" and len(m["content"]) > 600:
            m["content"] = _shrink_page(m["content"])
    # Les anciens raisonnements prennent beaucoup de place : on garde seulement le dernier
    assistants = [m for m in messages if m["role"] == "assistant"]
    for m in assistants[:-1]:
        m.pop("reasoning", None)
    # Si c'est encore trop gros, on ne garde que la dernière page lue
    if _estimate_tokens(messages) > config.MAX_REQUEST_TOKENS:
        pages = [m for m in messages if m["role"] == "tool" and len(m["content"]) > 600
                 and not m["content"].startswith(OLD_PAGE_PLACEHOLDER)]
        for m in pages[:-1]:
            m["content"] = _shrink_page(m["content"])
        for m in assistants:
            m.pop("reasoning", None)


_OBJ_RE = re.compile(r"\{[^{}]*\}")


def _salvage_products(error: Exception, session: ScrapeSession) -> str | None:
    """Quand la réponse du modèle est coupée au milieu de save_products,
    Groq renvoie le texte généré : on enregistre les produits déjà complets."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
    text = body.get("failed_generation") if isinstance(body, dict) else None
    if not text or "save_products" not in text:
        return None
    products = []
    for m in _OBJ_RE.finditer(text):
        try:
            obj = json.loads(m.group())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name"):
            products.append(obj)
    if not products:
        return None
    still_unsaved = session.unsaved_page  # il reste des produits de ce texte à envoyer
    result = session.save_products(products)
    session.unsaved_page = session.unsaved_page or still_unsaved
    return result


def _estimate_tokens(messages: list[dict]) -> int:
    """Estimation grossière : ~4 caractères par token, + les schémas des outils."""
    chars = sum(len(m.get("content") or "") + len(m.get("reasoning") or "")
                + len(json.dumps(m.get("tool_calls", []))) for m in messages)
    return chars // 4 + 800


def describe_api_error(e: openai.OpenAIError, model: str) -> str:
    """Message clair pour une erreur de l'API Groq (partagé avec graph.py)."""
    if isinstance(e, openai.AuthenticationError):
        return "Clé API Groq invalide ou absente. Vérifie GROQ_API_KEY dans le fichier .env."
    if isinstance(e, openai.RateLimitError):
        if "per day" in str(e):
            wait = re.search(r"try again in ([\dhms.]+)", str(e))
            return (f"Quota JOURNALIER Groq épuisé pour {model}"
                    + (f" (réessaie dans {wait.group(1)})" if wait else "")
                    + ". Ou change de modèle dans .env (LLM_MODEL).")
        return ("Limite de requêtes Groq atteinte (offre gratuite). Attends une minute "
                "ou réduis le nombre de pages.")
    if isinstance(e, openai.APIStatusError):
        return f"Erreur de l'API Groq ({e.status_code}) : {e.message}"
    return "Impossible de joindre l'API Groq (connexion internet ?)."


def _export(products: list[dict], name: str) -> tuple[Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = config.OUTPUT_DIR / f"{name}_{stamp}.json"
    csv_path = config.OUTPUT_DIR / f"{name}_{stamp}.csv"
    json_path.write_text(json.dumps(products, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig : lisible dans Excel
        writer = csv.DictWriter(f, fieldnames=list(products[0].keys()))
        writer.writeheader()
        writer.writerows(products)
    return json_path, csv_path


def run_agent(
    task: str,
    start_url: str,
    max_pages: int = config.DEFAULT_MAX_PAGES,
    on_event: Callable[[str, str], None] = lambda kind, text: print(f"[{kind}] {text}"),
    output_name: str = "produits",
) -> ScrapeResult:
    """Lance l'agent. on_event(kind, text) reçoit l'avancement en direct
    (kind = "tool", "text" ou "warning")."""
    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url=config.GROQ_BASE_URL,
        max_retries=2,  # les pauses de quota sont gérées plus bas (wait_for_quota)
    )
    session = ScrapeSession(max_pages=max_pages, start_url=start_url)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"URL de départ : {start_url}\n"
                                    f"Limite : {max_pages} pages maximum.\n\n"
                                    f"Consigne : {task}"},
    ]
    summary, errors = "", []
    bad_calls, end_nudges = 0, 0
    max_steps = max_pages * 10 + 5  # garde-fou contre une boucle infinie (une page = plusieurs parties)

    model = config.MODEL
    usage_log: list[tuple[float, int]] = []  # (heure, tokens) des requêtes de la dernière minute

    def wait_for_quota(needed: int) -> None:
        """Régulateur de débit : pause si la requête ferait dépasser le quota par minute."""
        while True:
            now = time.time()
            usage_log[:] = [(t, n) for t, n in usage_log if now - t < 60]
            if not usage_log or sum(n for _, n in usage_log) + needed <= config.TOKENS_PER_MINUTE:
                return
            pause = 61 - (now - usage_log[0][0])
            on_event("warning", f"Pause de {pause:.0f} s pour respecter le quota Groq gratuit...")
            time.sleep(pause)

    try:
        for _ in range(max_steps):
            _forget_old_pages(messages)
            needed = _estimate_tokens(messages) + config.MAX_OUTPUT_TOKENS
            try:
                for attempt in range(4):
                    wait_for_quota(needed)
                    try:
                        response = client.chat.completions.create(
                            model=model,
                            messages=messages,
                            tools=TOOL_SCHEMAS,
                            tool_choice="auto",
                            parallel_tool_calls=False,  # un outil à la fois : plus simple et fiable
                            temperature=config.TEMPERATURE,
                            max_tokens=config.MAX_OUTPUT_TOKENS,
                            reasoning_effort=config.REASONING_EFFORT,
                        )
                        break
                    except openai.RateLimitError as e:
                        if "per day" in str(e) and model != config.FALLBACK_MODEL:
                            # Quota du jour épuisé : chaque modèle Groq a le sien, on change
                            model = config.FALLBACK_MODEL
                            usage_log.clear()
                            on_event("warning", f"Quota du jour épuisé : passage au modèle {model}.")
                            continue
                        if attempt == 3 or "per day" in str(e):  # quota du jour : inutile d'attendre
                            raise
                        on_event("warning", "Quota Groq atteint : pause de 30 s...")
                        time.sleep(30)
                usage_log.append((time.time(), needed))  # Groq réserve aussi max_tokens
            except openai.BadRequestError as e:
                # Le modèle génère parfois un appel d'outil mal formé
                # (ex: nom "fetch_page<|channel|>commentary") : Groq renvoie une erreur 400
                malformed = ("tool_use_failed", "validation failed", "parse tool call")
                if any(k in str(e) for k in malformed) and bad_calls < 3:
                    bad_calls += 1
                    # Réponse coupée en plein JSON ? On récupère les produits complets.
                    if saved := _salvage_products(e, session):
                        on_event("tool", "save_products (réponse coupée, produits complets récupérés)")
                        on_event("warning", saved)
                        messages.append({"role": "user", "content":
                                         "Ta réponse était trop longue et a été coupée. Les produits "
                                         f"complets ont été enregistrés : {saved} "
                                         "Envoie maintenant "
                                         "avec save_products UNIQUEMENT les produits restants de ce "
                                         "texte, 6 au maximum par appel, sans description."})
                        continue
                    on_event("warning", "Appel d'outil mal formé, nouvel essai...")
                    messages.append({"role": "user", "content":
                                     "Ton dernier appel d'outil était mal formé. Réessaie "
                                     "avec des arguments JSON valides."})
                    continue
                raise

            msg = response.choices[0].message
            assistant: dict = {"role": "assistant", "content": msg.content or ""}
            # gpt-oss raisonne avant d'agir : lui renvoyer son raisonnement évite
            # des appels d'outils mal formés au tour suivant
            if getattr(msg, "reasoning", None):
                assistant["reasoning"] = msg.reasoning
            if msg.tool_calls:
                assistant["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant)

            if msg.content and msg.content.strip():
                on_event("text", msg.content)

            if not msg.tool_calls:  # plus d'outil à appeler : l'agent veut s'arrêter
                # Contrôle de fin : une page lue mais pas enregistrée ? On le relance.
                if session.unsaved_page and end_nudges < 2:
                    end_nudges += 1
                    on_event("warning", "Page lue mais pas enregistrée : l'agent est relancé.")
                    messages.append({"role": "user", "content":
                                     f"Tu n'as pas encore enregistré les produits de la page "
                                     f"{session.unsaved_page}. Appelle save_products avec eux, "
                                     "puis termine."})
                    continue
                # Une longue page dont il reste des parties non lues ?
                if (pending := session.pending_part()) and end_nudges < 4:
                    end_nudges += 1
                    on_event("warning", "Il reste une partie de page à lire : l'agent est relancé.")
                    messages.append({"role": "user", "content":
                                     f"Il reste des produits sur cette page. Appelle {pending}, "
                                     "puis save_products."})
                    continue
                summary = msg.content or ""
                break

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                if not isinstance(args, dict):
                    result = "Erreur : arguments JSON invalides, réessaie."
                else:
                    if tc.function.name == "save_products":
                        n = len(args.get("products") or [])
                        on_event("tool", f"save_products → {n} produits")
                    else:
                        on_event("tool", f"{tc.function.name} → {args.get('url')}")
                    result = session.call_tool(tc.function.name, args)
                    if "REFUSÉS" in result:
                        on_event("warning", "Garde-fou : " + result.split("\n", 1)[1])
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        else:
            errors.append("L'agent a atteint le nombre maximum d'étapes sans terminer.")

    except (openai.APIStatusError, openai.APIConnectionError) as e:
        errors.append(describe_api_error(e, model))

    products = [p.model_dump() for p in session.products.values()]
    result = ScrapeResult(products=products, pages_visited=session.pages_visited,
                          summary=summary, errors=errors)
    if products:
        result.json_path, result.csv_path = _export(products, output_name)
    return result
