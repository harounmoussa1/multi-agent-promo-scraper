"""Lancer le système multi-agent depuis le terminal (depuis la racine du projet, venv activé).

La demande est écrite en langage naturel ; l'Orchestrateur choisit la mission.

Scraper un site (donner son URL) :
    python -m app.cli "Récupère tous les laptops avec leur prix et leur note" --url https://webscraper.io/test-sites/e-commerce/static/computers/laptops --pages 3

Comparer des prix :
    python -m app.cli "Où acheter une PS5 Slim le moins cher ?" --country FR --sites 14
    python -m app.cli "Samsung Galaxy A55 au meilleur prix" --country TN --currency TND --neuf
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # « python app/cli.py » marche aussi

from core import config  # noqa: E402
from core.logging import ICONS  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # accents et émojis dans le terminal Windows


def main() -> None:
    parser = argparse.ArgumentParser(description="ScrapAgent : système multi-agent de scraping e-commerce")
    parser.add_argument("demande", help="Ce que tu veux, en langage naturel")
    parser.add_argument("--url", default="", help="URL du site à scraper (sinon : comparaison de prix)")
    parser.add_argument("--pages", type=int, default=config.DEFAULT_MAX_PAGES,
                        help=f"Scraping : pages maximum ({config.DEFAULT_MAX_PAGES} par défaut)")
    parser.add_argument("--sites", type=int, default=config.PRICE_MAX_SITES,
                        help=f"Comparaison : boutiques lues au maximum ({config.PRICE_MAX_SITES} par défaut)")
    parser.add_argument("--country", default="", choices=list(config.COUNTRIES),
                        help="Comparaison : code pays (FR, TN, MA, US...) ; sinon déduit de la demande")
    parser.add_argument("--currency", default=None, choices=config.CURRENCIES,
                        help="Comparaison : devise d'affichage (par défaut celle du pays)")
    parser.add_argument("--neuf", action="store_true", help="Comparaison : écarter l'occasion et le reconditionné")
    parser.add_argument("--robots", action="store_true", help="Comparaison : respecter aussi le robots.txt")
    parser.add_argument("--no-google", action="store_true", help="Moteurs gratuits seulement, sans Google (SerpAPI)")
    parser.add_argument("--navigateur", action="store_true",
                        help="Ouvrir un navigateur pour les pages chargées en JavaScript (plus lent)")
    args = parser.parse_args()

    from graph.multi_agent_graph import run_multi_agent

    print(f"🤖 Système multi-agent : « {args.demande} »\n")
    res = run_multi_agent(args.demande, url=args.url, country=args.country, currency=args.currency,
                          max_pages=args.pages, max_sites=args.sites, new_only=args.neuf,
                          respect_robots=args.robots, use_google=not args.no_google,
                          use_browser=args.navigateur,
                          on_event=lambda kind, text: print(f"{ICONS.get(kind, '•')} {text}"))

    print("\n" + "=" * 60)
    for err in res.errors:
        print(f"❌ {err}")
    print(f"✅ {len(res.items)} résultat(s), {len(res.pages_visited)} pages visitées")
    print(f"🤖 Appels au LLM par agent : {res.stats['appels_llm']}")
    if res.mission == "compare":
        col = f"prix ({res.currency})"
        for i, o in enumerate(res.items[:10], 1):
            price = f"{o[col]:>10,.2f} {res.currency}" if o[col] is not None else f"{o['prix affiché']} {o['devise'] or '?'}"
            print(f"{'🏆' if i == 1 else f'{i:>2}.'} {price}  {o['site']:<22} {o['name'][:55]}")
    if res.report:
        print(f"\n📝 {res.report}")
    if res.json_path:
        print(f"\n📄 JSON : {res.json_path}")
        print(f"📊 CSV  : {res.csv_path}")


if __name__ == "__main__":
    main()
