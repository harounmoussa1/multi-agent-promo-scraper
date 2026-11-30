# 🕷️ Agent IA de scraping e-commerce

Projet AI Agents : un agent autonome, basé sur un **LLM open-source hébergé par Groq**
(`gpt-oss-120b` par défaut), qui navigue sur un site e-commerce, extrait les produits
(nom, prix, note, avis, description, URL) et les exporte en **JSON** et **CSV**.

Contrairement à un scraper classique, on n'écrit **aucun sélecteur CSS** propre au site :
l'agent lit la page, comprend où sont les produits et décide lui-même quelle page
visiter ensuite (pagination, catégories).

## Architecture

```
            ┌──────────────────────────────────────────┐
 Consigne ─▶│            AGENT (LLM via Groq)          │
 + URL      │  raisonne → choisit un outil → observe   │◀──┐
            └──────────────┬───────────────────────────┘   │
                           │ appel d'outil                 │ résultat
              ┌────────────┴─────────────┐                 │
              ▼                          ▼                 │
       fetch_page(url)          save_products([...])       │
       requests + BS4           validation Pydantic        │
       → Playwright si le       + GARDE-FOU anti-          │
         site est en JS           hallucination            │
              └────────────┬─────────────┘─────────────────┘
                           ▼
                output/produits_*.json / .csv
```

Boucle de l'agent (pattern **ReAct** : raisonner puis agir) :
1. Le modèle reçoit la consigne et l'URL de départ.
2. Il demande un outil via le *function calling* ; notre code exécute la fonction Python.
3. Le résultat (texte de la page) lui est renvoyé, il décide de la suite.
4. On recommence jusqu'à ce qu'il réponde sans demander d'outil : la tâche est finie.

| Fichier | Rôle |
|---|---|
| `agent.py` | Prompt système, boucle de l'agent, mémoire, régulation du quota, export, statistiques |
| `tools.py` | Outils + schémas JSON : lecture de page (rendu JS auto), enregistrement, garde-fou, robots.txt |
| `schemas.py` | Modèle `Product` (Pydantic) et conversion des prix/notes |
| `graph.py` | Variante LangGraph : le code pilote la navigation, le LLM extrait seulement |
| `site_graph.py` | Mode « tout le site » (LangGraph) : découverte, extraction en cascade, reprise |
| `discovery.py` | Sitemap, liens, pagination, sous-catégories (sans LLM) |
| `extractors.py` | Extraction sans LLM : JSON-LD (schema.org) et sélecteurs CSS |
| `config.py` | Paramètres (modèles, quotas, délai, limite de pages, sites d'exemple) |
| `main.py` | Lancement en ligne de commande |
| `app.py` | Interface web Streamlit |

## Fiabilité : ce que le code contrôle (et pas le LLM)

Un LLM peut se tromper ou inventer. Pendant les tests, le modèle a par exemple **inventé des URLs**
et **décalé les prix d'un produit** sur la page. L'agent ne fait donc pas confiance aveuglément au modèle :

| Garde-fou | Rôle |
|---|---|
| **Vérification anti-hallucination** | Chaque produit enregistré est comparé au texte de la page : le nom doit exister, l'URL doit être le lien de *ce* produit, le prix doit être celui affiché à côté. Sinon il est refusé et l'agent doit le corriger. |
| Une page à la fois | L'agent doit enregistrer les produits d'une page avant d'en ouvrir une autre. |
| Contrôle de fin | Si l'agent veut s'arrêter avec une page non enregistrée, il est relancé. |
| Statistiques calculées par le code | Prix min/max/moyen et meilleur produit ne viennent pas du LLM (il se trompait dans ses résumés). |
| Reste sur le site | L'agent ne peut visiter que le domaine de départ. |
| Mémoire courte | Le texte des pages déjà traitées est oublié (on garde leurs liens de pagination) pour rester dans le quota. |

**Résultat mesuré** sur 3 pages de laptops (18 produits) : 100 % des produits enregistrés sont exacts
(nom, prix, note, avis, URL vérifiés contre le site) ; selon le modèle, 12 à 18 produits sont récupérés.

## Installation (Windows)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
copy .env.example .env      # puis mets ta clé Groq (gsk_...) dans .env
```

## Utilisation

**Interface web :**
```powershell
streamlit run app.py
```
Puis ouvrir http://localhost:8501

**Terminal :**
```powershell
python main.py
python main.py --url https://webscraper.io/test-sites/e-commerce/static/phones/touch --pages 2 --task "Récupère tous les téléphones"
```

## Mode « tout le site »

On donne l'URL d'**accueil** et l'agent récupère tous les produits du site
(interface : interrupteur « 🌐 Scraper tout le site » ; terminal : `--site`).

```powershell
python main.py --site --url https://webscraper.io/test-sites/e-commerce/static --task "Récupère tous les produits"
```

1. **Découverte** : s'il existe un `sitemap.xml` dont les pages contiennent des données JSON-LD
   de produits, on l'utilise (aucun LLM). Sinon le LLM lit les liens de la page d'accueil et choisit
   les catégories (1 appel) ; le code suit ensuite tout seul les sous-catégories et la pagination.
2. **Extraction en cascade**, de la moins chère à la plus chère :
   JSON-LD (gratuit, exact) → **sélecteurs CSS appris par le LLM** sur une page puis appliqués à
   toutes les autres (1 à 3 appels par site) → LLM page par page en dernier recours.
3. **Garde-fou** : les sélecteurs ne sont adoptés que si leurs produits passent la vérification
   anti-hallucination ; chaque page est ensuite revérifiée.
4. **Reprise** : l'état est sauvegardé (`output/checkpoints.sqlite`). Relancer avec la même URL et la
   même consigne reprend là où l'exécution s'était arrêtée (quota, coupure, limite de pages).

**Résultats mesurés** : boutique webscraper.io complète = 147/147 produits, 28 pages, **2 appels au LLM**
(~1 min 40, dont 1 min de pause de quota) ; books.toscrape.com = 260 livres sur 14 pages, 2 appels au LLM.

## Comparateur de prix

L'utilisateur entre un produit, choisit un pays (optionnel, aide la recherche) et une monnaie :
l'agent trouve les boutiques et classe les offres de la moins chère à la plus chère
(interface : mode « 🔎 Comparateur de prix » ; terminal : `--search`).

```powershell
python main.py --search "iPhone 15 128 Go" --country FR --currency EUR
python main.py --search "Samsung Galaxy A55" --country TN --currency TND --neuf
```

1. **Recherche globale sur le web** : Google via SerpAPI si `SERPAPI_API_KEY` est dans `.env`
   (1 crédit par recherche, 100 gratuits par mois), complétée par des moteurs gratuits
   (DuckDuckGo/Bing/Yahoo via `ddgs`, sans clé), filtrée par pays.
2. **Lecture des pages des boutiques** trouvées, en parallèle.
3. **Extraction du prix** en cascade : JSON-LD → balises meta/microdata → LLM (Groq) en dernier recours,
   avec vérification que le nom et le prix sont bien écrits sur la page.
4. **Filtre de pertinence** : même modèle et même capacité (« iPhone 13 » ≠ « iPhone 15 »), pas d'accessoires
   (coque, chargeur...), prix anormalement bas écartés, occasion/reconditionné signalé.
5. **Conversion de devise** avec les taux du jour (open.er-api.com, gratuit), puis classement :
   offres en stock d'abord, puis disponibilité inconnue, précommande / bientôt, rupture ; du moins cher
   au plus cher dans chaque groupe.

Options : `--sites N` (pages visitées), `--neuf` (sans occasion), `--robots` (respecter le robots.txt,
ignoré par défaut dans ce mode), `--no-google` (moteurs gratuits seulement). Résultats exportés dans `output/prix_*.json/.csv`.

## Limites de l'offre gratuite Groq

- **~8 000 tokens par minute** : l'agent fait des pauses automatiques, comptez **~2 minutes par page**.
- **200 000 tokens par jour et par modèle** (~4 exécutions de 3 pages) : quand c'est épuisé,
  l'agent passe automatiquement sur `gpt-oss-20b` (moins fiable : il oublie plus de produits).
- Groq ne propose plus Llama 3.3 70B ; `gpt-oss-120b` est le meilleur modèle disponible pour appeler des outils.

## Sites d'exemple

[webscraper.io/test-sites/e-commerce](https://webscraper.io/test-sites/e-commerce/static) est une
boutique fictive faite pour s'entraîner au scraping (ordinateurs, téléphones, tablettes).
Elle existe en version HTML (`/static`) et en version JavaScript (`/ajax`), ce qui montre
le passage automatique au navigateur Playwright. [books.toscrape.com](https://books.toscrape.com) est aussi disponible.

## Scraping responsable

- Vérification automatique du `robots.txt` avant chaque page.
- Pause d'une seconde entre deux requêtes sur le même site.
- Nombre de pages limité par exécution.
- Pas de collecte de données personnelles.
- Sur un vrai site, lire les conditions d'utilisation avant de scraper.

## Pistes d'amélioration

- Multi-agents : un agent planificateur qui répartit les catégories entre plusieurs extracteurs.
- Mémoire (SQLite) pour suivre l'évolution des prix dans le temps.
- Comparateur de prix entre plusieurs boutiques.
- Planification (tâche quotidienne) avec alerte quand un prix baisse.
