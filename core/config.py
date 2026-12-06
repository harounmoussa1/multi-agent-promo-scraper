"""Paramètres globaux du projet."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Modèle open-source hébergé chez Groq (API compatible OpenAI).
# Groq ne propose plus Llama 3.3 70B ; gpt-oss-120b est le meilleur modèle
# disponible chez eux pour appeler des outils. Liste : https://console.groq.com/docs/models
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
# Modèle de secours quand le quota du jour du modèle principal est épuisé
FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "openai/gpt-oss-20b")

# Politesse envers les sites scrapés
# User-Agent d'un navigateur Chrome classique (l'ancien, « ScrapingAgent-ProjetEtudiant/1.0 »,
# annonçait un robot et était refusé par plusieurs boutiques). Modifiable dans .env.
USER_AGENT = os.getenv("USER_AGENT", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                     "(KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36")
REQUEST_DELAY_SECONDS = 1.0   # pause entre deux requêtes sur le même site
REQUEST_TIMEOUT_SECONDS = 20
DEFAULT_MAX_PAGES = 5         # pages max visitées pour scraper un site

# Température recommandée pour gpt-oss (donne de meilleurs appels d'outils que 0)
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "1.0"))

# Groq gratuit : environ 8 000 tokens par requête et par minute pour gpt-oss-120b.
# Groq compte (taille de la requête + max_tokens) dans ce quota.
TOKENS_PER_MINUTE = int(os.getenv("TOKENS_PER_MINUTE", "8000"))
MAX_OUTPUT_TOKENS = 2500       # réponse max du modèle à chaque tour
# Raisonnement court de gpt-oss : laisse plus de place à la liste de produits
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "medium")
MAX_PAGE_CHARS = 5000          # taille d'une partie de page envoyée au modèle (~1 500 tokens)
MAX_TOTAL_PAGE_CHARS = 40000   # au-delà, la page est tronquée (environ 6 parties)

# Dossier de sortie (JSON + CSV), à la racine du projet
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Comparaison de prix
PRICE_MAX_SITES = 10           # nombre de pages de boutiques visitées par recherche
EXCHANGE_RATES_URL = "https://open.er-api.com/v6/latest/{base}"  # gratuit, sans clé
# Recherche Google via SerpAPI (clé SERPAPI_API_KEY dans .env, 100 recherches gratuites/mois)
SERPAPI_URL = "https://serpapi.com/search.json"
CURRENCIES = ["EUR", "USD", "GBP", "TND", "MAD", "DZD", "CAD", "CHF", "XOF"]
# Pays : région du moteur de recherche (DuckDuckGo), mot à ajouter à la requête,
# devise locale et extension de domaine des boutiques du pays
COUNTRIES = {
    "": {"name": "🌍 Tous les pays", "region": "wt-wt", "query": "prix", "currency": "EUR", "tld": None},
    "FR": {"name": "🇫🇷 France", "region": "fr-fr", "query": "prix", "currency": "EUR", "tld": "fr"},
    "BE": {"name": "🇧🇪 Belgique", "region": "be-fr", "query": "prix", "currency": "EUR", "tld": "be"},
    "CH": {"name": "🇨🇭 Suisse", "region": "ch-fr", "query": "prix", "currency": "CHF", "tld": "ch"},
    "CA": {"name": "🇨🇦 Canada", "region": "ca-fr", "query": "prix", "currency": "CAD", "tld": "ca"},
    "US": {"name": "🇺🇸 États-Unis", "region": "us-en", "query": "price", "currency": "USD", "tld": "us"},
    "GB": {"name": "🇬🇧 Royaume-Uni", "region": "uk-en", "query": "price", "currency": "GBP", "tld": "uk"},
    "DE": {"name": "🇩🇪 Allemagne", "region": "de-de", "query": "Preis", "currency": "EUR", "tld": "de"},
    "ES": {"name": "🇪🇸 Espagne", "region": "es-es", "query": "precio", "currency": "EUR", "tld": "es"},
    "IT": {"name": "🇮🇹 Italie", "region": "it-it", "query": "prezzo", "currency": "EUR", "tld": "it"},
    "TN": {"name": "🇹🇳 Tunisie", "region": "wt-wt", "query": "prix Tunisie", "currency": "TND", "tld": "tn"},
    "MA": {"name": "🇲🇦 Maroc", "region": "wt-wt", "query": "prix Maroc", "currency": "MAD", "tld": "ma"},
    "DZ": {"name": "🇩🇿 Algérie", "region": "wt-wt", "query": "prix Algérie", "currency": "DZD", "tld": "dz"},
    "SN": {"name": "🇸🇳 Sénégal", "region": "wt-wt", "query": "prix Sénégal", "currency": "XOF", "tld": "sn"},
}

# Système multi-agent (graph/multi_agent_graph.py)
# L'Orchestrateur et le Contrôleur qualité font des tâches courtes : un modèle plus léger
# suffit et son quota Groq est séparé de celui du modèle principal.
LIGHT_MODEL = os.getenv("LLM_LIGHT_MODEL", FALLBACK_MODEL)
MULTI_MAX_CORRECTIONS = 1      # allers-retours Contrôleur qualité -> Extracteur par page
MULTI_MAX_RETRIES = 1          # nouvelles stratégies demandées par l'Orchestrateur
