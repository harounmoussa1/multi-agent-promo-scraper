"""Lancer l'agent depuis le terminal.

Exemples :
    python main.py
    python main.py --url https://webscraper.io/test-sites/e-commerce/static/computers/laptops --pages 3
    python main.py --task "Trouve les 5 téléphones les moins chers" --url https://webscraper.io/test-sites/e-commerce/static/phones/touch
    python main.py --site --url https://webscraper.io/test-sites/e-commerce/static --task "Récupère tous les produits"

Comparateur de prix :
    python main.py --search "iPhone 15 128 Go" --country FR --currency EUR
    python main.py --search "Samsung Galaxy A55" --country TN --currency TND --sites 15
"""
import argparse
import sys

import config
from agent import compute_stats, run_agent

sys.stdout.reconfigure(encoding="utf-8")  # accents et émojis dans le terminal Windows

DEFAULT_URL = "https://webscraper.io/test-sites/e-commerce/static/computers/laptops"
DEFAULT_TASK = (
    "Récupère tous les laptops (nom, prix, note, nombre d'avis, description, URL) "
    "en suivant la pagination."
)

ICONS = {"tool": "🔧", "text": "🦙", "warning": "⚠️"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent IA de scraping e-commerce")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL de départ")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Consigne pour l'agent")
    parser.add_argument("--pages", type=int, default=None,
                        help="Nombre max de pages à visiter (5 par défaut, 200 avec --site)")
    parser.add_argument("--engine", choices=["agent", "graph"], default="agent",
                        help="agent = boucle ReAct (agent.py), graph = pipeline LangGraph (graph.py)")
    parser.add_argument("--site", action="store_true",
                        help="Scraper tout le site à partir de --url (site_graph.py)")
    parser.add_argument("--restart", action="store_true",
                        help="Avec --site : ne pas reprendre l'exécution précédente")
    parser.add_argument("--search", help="Comparateur de prix : produit à chercher sur le web")
    parser.add_argument("--country", default="", choices=list(config.COUNTRIES),
                        help="Avec --search : code pays (FR, TN, MA, US...) pour cibler la recherche")
    parser.add_argument("--currency", default=None, choices=config.CURRENCIES,
                        help="Avec --search : devise d'affichage (par défaut celle du pays)")
    parser.add_argument("--sites", type=int, default=config.PRICE_MAX_SITES,
                        help="Avec --search : nombre de sites à visiter")
    parser.add_argument("--neuf", action="store_true",
                        help="Avec --search : écarter les offres reconditionnées ou d'occasion")
    parser.add_argument("--robots", action="store_true",
                        help="Avec --search : lire et respecter le robots.txt des sites")
    parser.add_argument("--no-google", action="store_true",
                        help="Avec --search : moteurs gratuits seulement, sans Google (SerpAPI)")
    args = parser.parse_args()

    if args.search:
        search_prices(args)
        return

    if args.site:
        from site_graph import run_site

        def run(**kw):
            return run_site(resume=not args.restart, **kw)
        args.engine = "site entier"
    elif args.engine == "graph":
        from graph import run_graph as run
    else:
        run = run_agent

    print(f"🚀 Démarrage de l'agent ({args.engine}) sur {args.url}\n")
    result = run(
        task=args.task,
        start_url=args.url,
        max_pages=args.pages or (config.SITE_MAX_PAGES if args.site else 5),
        on_event=lambda kind, text: print(f"{ICONS.get(kind, '•')} {text}\n"),
    )

    print("=" * 60)
    for err in result.errors:
        print(f"❌ {err}")
    print(f"✅ {len(result.products)} produits extraits, {len(result.pages_visited)} pages visitées")
    s = compute_stats(result.products)
    if "min_price" in s:
        cur = s["currency"]
        print(f"💰 Moins cher : {s['min_price'][1]} ({s['min_price'][0]} {cur})")
        print(f"💎 Plus cher  : {s['max_price'][1]} ({s['max_price'][0]} {cur})")
        print(f"📈 Prix moyen : {s['avg_price']} {cur}")
    if "best_rated" in s:
        name, rating, reviews = s["best_rated"]
        print(f"⭐ Mieux noté : {name} ({rating}/5, {reviews} avis)")
    if result.json_path:
        print(f"📄 JSON : {result.json_path}")
        print(f"📊 CSV  : {result.csv_path}")


def search_prices(args) -> None:
    from price_search import run_price_search

    currency = args.currency or config.COUNTRIES[args.country]["currency"]
    print(f"🔎 Recherche du meilleur prix pour « {args.search} »\n")
    res = run_price_search(args.search, country=args.country, currency=currency,
                           max_sites=args.sites, new_only=args.neuf,
                           respect_robots=args.robots, use_google=not args.no_google,
                           on_event=lambda kind, text: print(f"{ICONS.get(kind, '•')} {text}"))
    print("\n" + "=" * 60)
    for err in res.errors:
        print(f"❌ {err}")
    col = f"prix ({currency})"
    for i, o in enumerate(res.offers, 1):
        price = f"{o[col]:>10,.2f} {currency}" if o[col] is not None else f"{o['prix affiché']} {o['devise'] or '?'}"
        shown = f"  (affiché : {o['prix affiché']} {o['devise']})" if o["devise"] != currency else ""
        print(f"{'🏆' if i == 1 else f'{i:>2}.'} {price}  {o['site']:<22} {o['name'][:55]}{shown}")
        if o["état"] != "neuf":
            print(f"     ♻️  {o['état']}")
        print(f"     {o['url']}")
    if res.json_path:
        print(f"\n📄 JSON : {res.json_path}")
        print(f"📊 CSV  : {res.csv_path}")


if __name__ == "__main__":
    main()
