# 🤖 ScrapAgent — système multi-agent de scraping e-commerce

Projet du module **Intelligence Artificielle** (ENISo, 2026–2027).

On écrit une demande en langage naturel :

- « *Récupère tous les laptops avec leur prix et leur note* » + l'URL d'un site → **scraping du site** ;
- « *Où acheter une PS5 Slim le moins cher en France ?* » → **comparaison de prix** sur le web.

Quatre agents IA, basés sur des LLM open-source hébergés par **Groq** (`gpt-oss-120b` et `gpt-oss-20b`),
collaborent dans un graphe **LangGraph** pour planifier la mission, trouver les pages, extraire les produits
et les vérifier. On n'écrit **aucun sélecteur CSS** propre à un site : les agents comprennent la page eux-mêmes.
Résultats exportés en **JSON** et **CSV**.

## Les 4 agents

| Agent | Ce qu'il décide (LLM) | Ce que le code garantit |
|---|---|---|
| 🧠 **Orchestrateur** (`gpt-oss-20b`) | Comprend la demande : scraper un site (une liste ou tout le site) ou comparer des prix ; produit, pays. À la fin, juge le bilan : terminer ou demander une autre stratégie. | URL jamais inventée, pays/devise connus, 1 nouvelle stratégie au plus. |
| 🧭 **Navigateur** (`gpt-oss-120b`) | Choisit les catégories dans les menus d'un site, ou classe les vraies boutiques et comparateurs parmi les résultats de recherche web. | Seules les URL réellement présentes sont suivies ; pagination et sous-catégories suivies par le code ; robots.txt, politesse, limite de pages ; boutiques de réserve. |
| 🔍 **Extracteur** (`gpt-oss-120b`) | Apprend les sélecteurs CSS d'un site (1 fois), lit les pages sans données structurées, corrige ses erreurs. | Méthode la moins chère d'abord : JSON-LD → meta → CSS → LLM ; sélecteurs testés avant d'être adoptés. |
| ✅ **Contrôleur qualité** (`gpt-oss-20b`) | Classe les offres douteuses (autre modèle, pack, accessoire) ; rédige le rapport. | Garde-fou anti-hallucination ; renvoie les produits refusés à l'Extracteur ; doublons, prix aberrants, statistiques et classement calculés par le code. |

```
            ┌────────────── Orchestrateur ──────────────┐
            │ planifie · délègue · juge le bilan         │
            └──┬──────────────────────▲───────────┬──────┘
     mission / │                      │ plus de   │ terminé
     stratégie ▼                      │ pages     ▼
          Navigateur ───── page ────▶ Extracteur   Contrôleur qualité (rapport) ─▶ fin
               ▲                        │    ▲
               │ page suivante          ▼    │ produits refusés : à corriger
               └──────────── Contrôleur qualité (contrôle)
```

Chaque agent a son rôle, son prompt (`prompts/`), ses outils et son propre LLM (son modèle et son quota).
Les agents ne s'appellent jamais directement : ils lisent et écrivent un **état partagé** et se passent la main
par des **messages** (pattern « superviseur + handoffs »). Les échanges s'affichent en direct dans l'interface.

## Fiabilité : ce que le code contrôle (et pas le LLM)

Un LLM peut se tromper ou inventer. Pendant les tests, le modèle a par exemple **inventé des URLs** et
**décalé les prix d'un produit** sur la page. Les agents ne lui font donc pas confiance aveuglément :

| Garde-fou | Rôle |
|---|---|
| **Vérification anti-hallucination** | Chaque produit est comparé au texte de la page : le nom doit exister, l'URL doit être le lien de *ce* produit, le prix doit être celui affiché à côté. Sinon il est refusé et renvoyé à l'Extracteur pour correction. |
| Liens vérifiés | Une catégorie ou une boutique proposée par le LLM n'est visitée que si son URL figure vraiment dans la page ou les résultats de recherche. |
| Comparateurs | Une offre lue sur un comparateur n'est gardée que si son nom, son prix et son vendeur sont écrits sur la page. |
| Statistiques calculées par le code | Prix min/max/moyen, meilleur produit, classement : le rapport du LLM ne fait que recopier ces chiffres. |
| Reste sur le site | En mode scraping, seul le domaine de départ est visité. |

## Organisation du code

```
app/            streamlit_app.py (interface web), cli.py (terminal)
core/           config.py (paramètres), logging.py (suivi en direct), exceptions.py (erreurs Groq)
agents/         base.py (commun), orchestrator.py, navigator.py, extractor.py, quality_controller.py
graph/          state.py (état partagé), multi_agent_graph.py (le graphe des 4 agents)
services/
  browser/      scraper.py (lecture et découpage des pages), http_client.py (robots.txt, politesse),
                playwright_client.py (pages en JavaScript)
  extraction/   jsonld.py, meta.py, css.py (sans LLM), llm.py (client Groq, quota, outils LLM)
  discovery/    sitemap.py, links.py, pagination.py (sans LLM)
  validation/   product_validator.py (Pydantic + garde-fou anti-hallucination)
  price_comparison/ price_search.py (recherche web, pertinence, devises, classement)
  persistence/  exporter.py (JSON + CSV), blocked_sites.py (sites qui refusent les robots)
models/         product.py (Product, conversion des prix), page.py, scrape_job.py (résultat, statistiques)
prompts/        les prompts des agents, en fichiers .txt
tests/          unit/, integration/ (faux web + faux LLM), fixtures/
```

## Installation (Windows)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
copy .env.example .env      # puis mets ta clé Groq (gsk_...) dans .env
```

Optionnel : `SERPAPI_API_KEY` dans `.env` pour la recherche Google (100 recherches gratuites par mois) ;
sans elle, seuls les moteurs gratuits (DuckDuckGo, Bing, Yahoo) sont utilisés.

## Utilisation

Toujours depuis la racine du projet, **venv activé** (sinon : `No module named 'openai'`).

**Interface web :**
```powershell
streamlit run app/streamlit_app.py
```
Puis ouvrir http://localhost:8501 : on écrit la demande, les cartes des agents s'illuminent quand ils
travaillent, puis le rapport, les chiffres clés et le tableau s'affichent.

**Terminal :**
```powershell
python -m app.cli "Récupère tous les laptops avec leur prix et leur note" --url https://webscraper.io/test-sites/e-commerce/static/computers/laptops --pages 3
python -m app.cli "Où acheter une PS5 Slim le moins cher ?" --country FR --sites 14
```
Options : `--pages N` (scraping), `--sites N` (boutiques lues), `--country`, `--currency`, `--neuf`
(sans occasion), `--robots`, `--no-google`, `--navigateur` (pages en JavaScript, plus lent).

**Tests** (sans réseau ni quota Groq : le web et le LLM sont simulés) :
```powershell
python -m unittest discover -s tests -t .
```

## Les deux missions

**Scraper un site.** L'Orchestrateur décide s'il faut suivre seulement la pagination de la page donnée,
ou explorer tout le site. Dans ce cas, le Navigateur lit le `sitemap.xml` (s'il mène à des fiches produit
avec JSON-LD, aucun LLM n'est nécessaire) ou demande au LLM de choisir les catégories dans les menus.
L'Extracteur apprend ensuite les sélecteurs CSS du site sur une page et les réutilise sur toutes les autres.

**Comparer des prix.** Le Navigateur cherche le produit sur le web (filtré par pays) et classe les pages
de boutiques et de comparateurs. Il en retient deux fois plus que nécessaire : si une boutique refuse les
robots, la suivante prend sa place, et ce refus est mémorisé (`output/blocked_sites.json`, 30 jours).
L'Extracteur lit le prix (JSON-LD → meta → LLM) ; sur un comparateur, il lit toutes les offres, une par vendeur.
Le Contrôleur qualité garde le bon produit (pas un accessoire, pas un autre modèle), convertit les devises
(taux du jour, open.er-api.com) et classe les offres : en stock d'abord, puis du moins cher au plus cher.

## Résultats mesurés

| Mission | Résultat |
|---|---|
| Scraper les laptops de webscraper.io, 2 pages | 12/12 produits, sélecteurs CSS appris en 1 essai, 3 appels au LLM |
| Scraper les laptops de webscraper.io, 5 pages | 30/30 produits, 3 appels au LLM |
| « Où acheter une PS5 Slim ? » (France, 14 boutiques) | 14 offres validées (2 avant la lecture complète des comparateurs et les boutiques de réserve) |

## Limites de l'offre gratuite Groq

- **~8 000 tokens par minute** : les agents font des pauses automatiques.
- **Quota par jour et par modèle** : quand il est épuisé, un agent passe automatiquement sur `gpt-oss-20b`.
- L'Orchestrateur et le Contrôleur qualité utilisent `gpt-oss-20b` : son quota est séparé de celui de `gpt-oss-120b`.

## Scraping responsable

- `robots.txt` vérifié avant chaque page en mode scraping (option `--robots` pour la comparaison).
- Pause d'une seconde entre deux requêtes sur le même site ; nombre de pages limité.
- Les sites qui refusent les robots (erreur 403) ne sont pas contournés : ils sont mémorisés et évités.
- Pas de collecte de données personnelles. Sur un vrai site, lire les conditions d'utilisation.

[webscraper.io/test-sites/e-commerce](https://webscraper.io/test-sites/e-commerce/static) est une boutique
fictive faite pour s'entraîner au scraping (version HTML `/static` et JavaScript `/ajax`).

## Pistes d'amélioration

- Plusieurs Extracteurs en parallèle (une catégorie chacun), coordonnés par l'Orchestrateur.
- Mémoire (SQLite) pour suivre l'évolution des prix dans le temps, avec alerte quand un prix baisse.
- API FastAPI (`app/api.py`) pour lancer les missions depuis d'autres applications.
