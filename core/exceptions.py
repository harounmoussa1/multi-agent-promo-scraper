"""Erreurs du projet et messages clairs pour les erreurs de l'API Groq."""
import re

import openai


class MalformedLLMResponse(ValueError):
    """Le modèle a renvoyé un appel d'outil mal formé, coupé ou absent."""


def describe_api_error(e: openai.OpenAIError, model: str) -> str:
    """Message clair pour une erreur de l'API Groq."""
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
