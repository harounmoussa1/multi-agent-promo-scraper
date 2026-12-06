"""Tests d'intégration du système multi-agent : les 4 agents collaborent de bout en bout,
avec un faux web et un faux LLM (aucun appel réseau, aucun quota Groq)."""
import re
import unittest
from unittest import mock

from tests.fakes import FakeLLM, fake_web, fixture, shop_page

from graph.multi_agent_graph import run_multi_agent  # noqa: E402  (après tests.fakes : clé API factice)

PAGE1, PAGE2 = "http://shop.test/laptops", "http://shop.test/laptops?page=2"
SITE = {PAGE1: fixture("listing_page1.html"), PAGE2: fixture("listing_page2.html")}
GOOD_SELECTORS = {"card": "div.product", "link": "a.title", "price": "h4.price",
                  "rating": "p[data-rating]@data-rating", "description": "p.description"}


def quiet(kind, text):
    pass


def agents_who_spoke(res) -> set[str]:
    return {m["from"] for m in res.messages}


class ScrapeMissionTest(unittest.TestCase):
    def test_css_path_follows_pagination(self):
        """Orchestrateur → Navigateur (pagination) → Extracteur (sélecteurs CSS appris)
        → Contrôleur qualité, puis bilan de l'Orchestrateur et rapport."""
        llm = FakeLLM({
            "make_plan": lambda u: {"mission": "scrape", "start_url": PAGE1, "scope": "listing",
                                    "reason": "l'utilisateur donne une page de liste"},
            "report_selectors": lambda u: GOOD_SELECTORS,
            "decide": lambda u: {"action": "finish", "reason": "tous les laptops sont là"},
            "write_report": lambda u: {"report": "5 laptops récupérés sur 2 pages."},
        })
        with fake_web(SITE), llm.patch(), mock.patch("agents.quality_controller.export",
                                                     return_value=(None, None)):
            res = run_multi_agent("Récupère tous les laptops", url=PAGE1, max_pages=5, on_event=quiet)

        self.assertEqual(res.mission, "scrape")
        self.assertEqual(sorted(p["name"] for p in res.items),
                         ["Laptop Alpha 14", "Laptop Beta 15", "Laptop Delta 13",
                          "Laptop Epsilon 17", "Laptop Gamma 16"])
        self.assertEqual(res.pages_visited, [PAGE1, PAGE2])
        self.assertEqual(res.stats["par_methode"], {"css": 5})
        self.assertEqual(llm.tools_called().count("report_selectors"), 1)  # appris une seule fois
        self.assertIn("decide", llm.tools_called())                        # bilan de l'Orchestrateur
        self.assertEqual(agents_who_spoke(res),
                         {"Orchestrateur", "Navigateur", "Extracteur", "Contrôleur qualité"})
        self.assertEqual(res.report, "5 laptops récupérés sur 2 pages.")
        self.assertEqual(res.errors, [])

    def test_retry_whole_site_reuses_start_page(self):
        """L'Orchestrateur demande d'explorer tout le site : le Navigateur doit pouvoir
        rouvrir la page de départ déjà visitée (bug trouvé en test réel)."""
        decisions = iter([{"action": "retry", "strategy": "whole_site", "reason": "peu de produits"}])
        llm = FakeLLM({
            "make_plan": lambda u: {"mission": "scrape", "start_url": PAGE1, "scope": "listing", "reason": "."},
            "report_selectors": lambda u: GOOD_SELECTORS,
            "decide": lambda u: next(decisions),
            "report_categories": lambda u: {"category_urls": ["http://shop.test/inventee"]},
            "write_report": lambda u: {"report": "ok"},
        })
        with fake_web(SITE), llm.patch(), mock.patch("agents.quality_controller.export",
                                                     return_value=(None, None)):
            res = run_multi_agent("Récupère les laptops", url=PAGE1, max_pages=5, on_event=quiet)

        self.assertIn("report_categories", llm.tools_called())  # la page de départ a été relue
        self.assertEqual(res.errors, [])
        self.assertEqual(len(res.items), 5)
        self.assertNotIn("http://shop.test/inventee", res.pages_visited)  # URL inventée ignorée

    def test_quality_controller_sends_wrong_price_back(self):
        """Sélecteurs impossibles à apprendre → lecture par le LLM. Le Contrôleur qualité
        refuse un prix décalé et un produit inventé, l'Extracteur corrige le prix."""
        def report_page(user):
            if "REFUSÉS" in user:  # correction demandée par le Contrôleur qualité
                return {"products": [{"name": "Laptop Beta 15", "price": 699.0,
                                      "url": "http://shop.test/laptops/2"}]}
            return {"products": [
                {"name": "Laptop Alpha 14", "price": 499.99, "url": "http://shop.test/laptops/1"},
                {"name": "Laptop Beta 15", "price": 899.5, "url": "http://shop.test/laptops/2"},
                {"name": "Laptop Omega", "price": 10, "url": "http://shop.test/laptops/9"},
            ]}

        llm = FakeLLM({
            "make_plan": lambda u: {"mission": "scrape", "start_url": PAGE1, "scope": "listing", "reason": "."},
            "report_selectors": lambda u: {"card": "div.introuvable", "link": "a", "price": "span"},
            "report_page": report_page,
            "write_report": lambda u: {"report": "ok"},
        })
        with fake_web(SITE), llm.patch(), mock.patch("agents.quality_controller.export",
                                                     return_value=(None, None)):
            res = run_multi_agent("Récupère les laptops", url=PAGE1, max_pages=1, on_event=quiet)

        prices = {p["name"]: p["price"] for p in res.items}
        self.assertEqual(prices, {"Laptop Alpha 14": 499.99, "Laptop Beta 15": 699.0})
        self.assertEqual(llm.tools_called().count("report_selectors"), 3)  # 3 essais puis abandon
        self.assertEqual(llm.tools_called().count("report_page"), 2)       # extraction + correction
        self.assertNotIn("decide", llm.tools_called())  # limite de pages : fin sans demander au LLM
        to_extractor = [m["content"] for m in res.messages
                        if m["from"] == "Contrôleur qualité" and m["to"] == "Extracteur"]
        self.assertTrue(any("à corriger" in c for c in to_extractor))


class CompareMissionTest(unittest.TestCase):
    def test_compare_prices(self):
        """Le Navigateur choisit les boutiques, l'Extracteur lit le JSON-LD, le Contrôleur
        qualité écarte une autre version du produit et classe les offres."""
        shops = {
            "http://shop1.test/ps5": shop_page("PS5 Slim Console", "http://shop1.test/ps5", "479.99"),
            "http://shop2.test/ps5": shop_page("PS5 Slim Console", "http://shop2.test/ps5", "449.00"),
            "http://shop3.test/ps5": shop_page("PS5 Slim Console Digital Edition", "http://shop3.test/ps5", "399.00"),
        }
        candidates = [{"url": u, "title": "PS5 Slim"} for u in shops] + [
            {"url": "http://blog.test/test-ps5", "title": "Test de la PS5 Slim"}]

        def review(user):
            n = next(int(m.group(1)) for m in re.finditer(r"^(\d+) \|.*Digital", user, re.M))
            return {"offers": [{"number": n, "kind": "pack_ou_lot"}]}

        llm = FakeLLM({
            "make_plan": lambda u: {"mission": "compare", "product": "PS5 Slim", "country": "FR", "reason": "."},
            "choose_shops": lambda u: {"urls": list(shops)},  # le blog n'est pas retenu
            "decide": lambda u: {"action": "finish", "reason": "assez d'offres"},
            "review_offers": review,
            "write_report": lambda u: {"report": "Meilleur prix : 449 € chez shop2.test."},
        })
        with fake_web(shops), llm.patch(), \
                mock.patch("agents.navigator.search_candidates", return_value=candidates), \
                mock.patch("agents.quality_controller.get_rates", return_value={"EUR": 1.0}), \
                mock.patch("agents.quality_controller.export", return_value=(None, None)):
            res = run_multi_agent("Où acheter une PS5 Slim le moins cher en France ?", on_event=quiet)

        self.assertEqual(res.mission, "compare")
        self.assertEqual(res.currency, "EUR")
        self.assertEqual([(o["site"], o["prix (EUR)"]) for o in res.items],
                         [("shop2.test", 449.0), ("shop1.test", 479.99)])
        self.assertNotIn("http://blog.test/test-ps5", res.pages_visited)
        self.assertEqual(agents_who_spoke(res),
                         {"Orchestrateur", "Navigateur", "Extracteur", "Contrôleur qualité"})


class MoreOffersTest(unittest.TestCase):
    """Cas trouvés en test réel : boutiques qui refusent les robots, comparateurs mal lus."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        self.blocked_file = mock.patch("services.persistence.blocked_sites.PATH",
                                       Path(self.tmp.name) / "blocked.json")
        self.blocked_file.start()

    def tearDown(self):
        self.blocked_file.stop()
        self.tmp.cleanup()

    def run_compare(self, pages, candidates, llm_offers=None, max_sites=2):
        llm = FakeLLM({
            "make_plan": lambda u: {"mission": "compare", "product": "PS5 Slim", "country": "FR", "reason": "."},
            "choose_shops": lambda u: {"urls": [c["url"] for c in candidates]},
            "decide": lambda u: {"action": "finish", "reason": "."},
            "review_offers": lambda u: {"offers": []},
            "write_report": lambda u: {"report": "ok"},
        })
        with fake_web(pages), llm.patch(), \
                mock.patch("agents.navigator.search_candidates", return_value=candidates), \
                mock.patch("agents.extractor._llm_offers", side_effect=llm_offers or (lambda *a: [])), \
                mock.patch("agents.quality_controller.get_rates", return_value={"EUR": 1.0}), \
                mock.patch("agents.quality_controller.export", return_value=(None, None)):
            return run_multi_agent("PS5 Slim", max_sites=max_sites, on_event=quiet)

    def test_blocked_shop_is_replaced_and_remembered(self):
        from services.persistence import blocked_sites

        ok1 = shop_page("PS5 Slim Console", "http://shop1.test/ps5", "479.99")
        ok2 = shop_page("PS5 Slim Console", "http://shop2.test/ps5", "449.00")
        urls = ["http://bloque.test/ps5", "http://shop1.test/ps5", "http://shop2.test/ps5"]
        pages = {urls[0]: 403, urls[1]: ok1, urls[2]: ok2}
        res = self.run_compare(pages, [{"url": u, "title": "PS5 Slim"} for u in urls])

        self.assertEqual(sorted(o["site"] for o in res.items), ["shop1.test", "shop2.test"])  # 2 boutiques lues
        self.assertIn("bloque.test", blocked_sites.load())

    def test_comparator_with_single_jsonld_price_is_read_entirely(self):
        url = "http://comparateur.test/ps5"
        html = shop_page("PS5 Slim Console", url, "449.00").replace(
            "</body>", "<p>Amazon 449,00 €</p><p>Boulanger 469,00 €</p><p>Darty 479,00 €</p>"
                       "<p>Leclerc 499,00 €</p></body>")
        seen = []

        def llm_offers(client, model, product, page):
            seen.append(page["url"])
            return [{"name": "PS5 Slim Console", "price": p, "currency": "EUR", "site": s, "url": url,
                     "source": "LLM"} for s, p in (("Boulanger", 469.0), ("Darty", 479.0))]

        res = self.run_compare({url: html}, [{"url": url, "title": "PS5 Slim"}], llm_offers, max_sites=1)
        self.assertEqual(seen, [url])  # lu par le LLM malgré le JSON-LD
        self.assertEqual(sorted(o["prix (EUR)"] for o in res.items), [449.0, 469.0, 479.0])


if __name__ == "__main__":
    unittest.main()
