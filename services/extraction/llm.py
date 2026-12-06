"""Appels au LLM de Groq (API compatible OpenAI) : quota gratuit, modèle de secours, réponses
structurées par appel d'outil obligatoire.

Utilisé par les pipelines LangGraph et par les agents du système multi-agent :
chaque agent a son propre LLMClient (son modèle et son compteur de quota).
"""
import json
import os
import time

import openai
from openai import OpenAI

import prompts
from core import config
from core.exceptions import MalformedLLMResponse
from core.logging import EventCallback, print_event
from models.product import PRODUCT_JSON_SCHEMA

EXTRACT_PROMPT = prompts.load("product_extractor")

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

# Analyse de la page d'accueil : quelles pages listent les produits ?
MENU_PROMPT = prompts.load("page_analyzer")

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

# Apprentissage des sélecteurs CSS d'un site
SELECTORS_PROMPT = prompts.load("selector_learner")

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


class LLMClient:
    """Appelle le LLM de Groq en respectant le quota gratuit (tokens par minute)."""

    def __init__(self, on_event: EventCallback = print_event, model: str = config.MODEL):
        self.client = OpenAI(api_key=os.getenv("GROQ_API_KEY"),
                             base_url=config.GROQ_BASE_URL, max_retries=2)
        self.model = model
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
        Lève MalformedLLMResponse (un ValueError) si la réponse est mal formée."""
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
                    raise MalformedLLMResponse("appel d'outil mal formé") from e
                raise
        calls = response.choices[0].message.tool_calls
        if not calls:
            raise MalformedLLMResponse(f"le modèle n'a pas appelé {tool['function']['name']}")
        try:
            args = json.loads(calls[0].function.arguments or "{}")
        except json.JSONDecodeError as e:
            raise MalformedLLMResponse("arguments JSON invalides") from e
        if not isinstance(args, dict):
            raise MalformedLLMResponse("arguments JSON invalides")
        return args
