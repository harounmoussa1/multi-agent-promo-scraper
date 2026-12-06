"""Tests unitaires des services (sans réseau ni LLM).  python -m unittest discover tests"""
import unittest

from models.product import Product, _to_number
from services.browser.scraper import ScrapeSession
from services.discovery.links import canonical, page_links, subcategory_links
from services.discovery.pagination import pagination_links
from services.extraction.css import apply_selectors, detect_currency
from services.extraction.jsonld import extract_jsonld
from services.extraction.meta import extract_meta
from services.validation.product_validator import as_product_list, verify_product
from tests.fakes import fixture, shop_page

BASE = "http://shop.test/laptops"
SELECTORS = {"card": "div.product", "link": "a.title", "price": "h4.price",
             "rating": "p[data-rating]@data-rating", "description": "p.description"}


class ProductTest(unittest.TestCase):
    def test_price_formats(self):
        self.assertEqual(_to_number("$1,099.99"), 1099.99)
        self.assertEqual(_to_number("1 169,000 DT"), 1169.0)
        self.assertEqual(_to_number("12,50 €"), 12.5)
        self.assertEqual(_to_number("1.099,99"), 1099.99)
        self.assertIsNone(_to_number("gratuit"))

    def test_product_converts_text_numbers(self):
        p = Product(name="X", price="$499.99", rating="4", reviews_count="12 avis")
        self.assertEqual((p.price, p.rating, p.reviews_count), (499.99, 4.0, 12))


class ValidatorTest(unittest.TestCase):
    def setUp(self):
        self.price_map = {}
        self.text = ScrapeSession.html_to_text(fixture("listing_page1.html"), BASE, self.price_map)

    def check(self, **kw):
        return verify_product(Product(**kw), [self.text], self.price_map)

    def test_real_product_is_accepted(self):
        self.assertIsNone(self.check(name="Laptop Beta 15", price=699.0, url="http://shop.test/laptops/2"))

    def test_invented_name_is_refused(self):
        self.assertIn("inventé", self.check(name="Laptop Omega", price=10, url="http://shop.test/laptops/9"))

    def test_url_of_another_product_is_refused(self):
        self.assertIn("autre produit", self.check(name="Laptop Beta 15", price=699.0,
                                                  url="http://shop.test/laptops/1"))

    def test_shifted_price_is_refused(self):
        self.assertIn("699.0", self.check(name="Laptop Beta 15", price=499.99, url="http://shop.test/laptops/2"))

    def test_as_product_list(self):
        self.assertEqual(as_product_list('[{"name": "a"}]'), [{"name": "a"}])
        self.assertEqual(as_product_list({"name": "a"}), [{"name": "a"}])
        self.assertEqual(as_product_list("pas du json"), [])


class ExtractionTest(unittest.TestCase):
    def test_css_selectors(self):
        items = apply_selectors(fixture("listing_page1.html"), BASE, SELECTORS)
        self.assertEqual([i["name"] for i in items], ["Laptop Alpha 14", "Laptop Beta 15", "Laptop Gamma 16"])
        self.assertEqual(items[0]["url"], "http://shop.test/laptops/1")
        self.assertEqual(Product(**items[2]).price, 899.5)
        self.assertEqual(items[1]["currency"], "USD")

    def test_jsonld(self):
        html = shop_page("PS5 Slim", "http://shop1.test/ps5", "449.99")
        [p] = extract_jsonld(html, "http://shop1.test/ps5")
        self.assertEqual((p["name"], p["price"], p["currency"], p["availability"]),
                         ("PS5 Slim", "449.99", "EUR", "InStock"))

    def test_meta(self):
        html = ('<html><head><meta property="og:title" content="Casque X">'
                '<meta property="product:price:amount" content="59.90">'
                '<meta property="product:price:currency" content="EUR"></head></html>')
        [p] = extract_meta(html, "http://shop.test/casque")
        self.assertEqual((p["name"], p["price"], p["currency"]), ("Casque X", "59.90", "EUR"))

    def test_detect_currency(self):
        self.assertEqual(detect_currency("1 169,000 DT"), "TND")
        self.assertEqual(detect_currency("£51.77"), "GBP")
        self.assertIsNone(detect_currency("1299"))


class ComparatorOffersTest(unittest.TestCase):
    """Extraction LLM d'une page de comparateur : une offre par vendeur, toujours vérifiée."""

    def test_guard_on_comparator_page(self):
        from types import SimpleNamespace as NS

        from services.price_comparison.price_search import _llm_offers

        text = ("Console PS5 Slim : comparer les prix\n"
                "Amazon 449,99 € [Voir](https://amazon.test/ps5)\n"
                "Boulanger 479,00 € [Voir](https://boulanger.test/ps5)")
        answer = ('{"offers": ['
                  '{"name": "console ps5  slim", "price": 449.99, "site": "Amazon", "url": "https://amazon.test/ps5"},'
                  '{"name": "Console PS5 Slim", "price": 479, "site": "Darty", "url": "https://boulanger.test/ps5"},'
                  '{"name": "Console PS5 Slim", "price": 399, "site": "Auchan", "url": "x"},'
                  '{"name": "Console PS5 Pro", "price": 449.99, "site": "Amazon", "url": "y"}]}')
        client = NS(chat=NS(completions=NS(create=lambda **kw: NS(
            choices=[NS(message=NS(content=answer))]))))
        offers = _llm_offers(client, "m", "PS5 Slim", {"url": "https://comparateur.test", "text": text})
        self.assertEqual([(o["price"], o["site"]) for o in offers],
                         [(449.99, "Amazon"),   # nom accepté malgré la casse et les espaces
                          (479, None)])         # « Darty » n'est pas sur la page : vendeur effacé
        # 399 € n'est écrit nulle part et « PS5 Pro » n'est pas sur la page : offres rejetées


class DiscoveryTest(unittest.TestCase):
    def test_canonical_drops_page_1_and_anchor(self):
        self.assertEqual(canonical("http://shop.test/laptops?page=1#top"), "http://shop.test/laptops")

    def test_pagination(self):
        links = page_links(fixture("listing_page1.html"), BASE)
        self.assertEqual(pagination_links(links, BASE), ["http://shop.test/laptops?page=2"])

    def test_subcategories(self):
        links = [("Laptops", "http://shop.test/computers/laptops"), ("Accueil", "http://shop.test/"),
                 ("Page 2", "http://shop.test/computers/page-2")]
        self.assertEqual(subcategory_links(links, "http://shop.test/computers"),
                         ["http://shop.test/computers/laptops"])


if __name__ == "__main__":
    unittest.main()
