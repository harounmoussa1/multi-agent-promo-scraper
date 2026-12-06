"""Faux web et faux LLM pour tester les agents sans réseau ni quota Groq."""
import os
from pathlib import Path
from unittest import mock
from urllib.robotparser import RobotFileParser

os.environ.setdefault("GROQ_API_KEY", "test")  # le client OpenAI exige une clé, jamais utilisée ici

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def shop_page(name: str, url: str, price: str) -> str:
    return (fixture("shop_jsonld.html").replace("{name}", name)
            .replace("{url}", url).replace("{price}", price))


class FakeResponse:
    def __init__(self, text: str, status: int = 200):
        self.text = text
        self.content = text.encode("utf-8")
        self.status_code = status
        self.encoding = "utf-8"
        self.apparent_encoding = "utf-8"

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code} Client Error")


def fake_web(pages: dict[str, str | int]):
    """Remplace le client HTTP : `pages` = {url: html, ou code d'erreur HTTP}.
    Robots.txt : tout est permis."""
    def get(self, url):
        page = pages.get(url, 404)
        return FakeResponse("", page) if isinstance(page, int) else FakeResponse(page)

    def robots(self, url):
        rp = RobotFileParser()
        rp.parse([])
        return rp

    return mock.patch.multiple("services.browser.http_client.HttpClient", get=get, robots=robots)


class FakeLLM:
    """Remplace LLMClient.__call__ : chaque outil a sa fonction de réponse.
    Garde la liste des appels (nom de l'outil, dernier message) pour les vérifications."""

    def __init__(self, handlers: dict):
        self.handlers = handlers
        self.calls: list[tuple[str, str]] = []

    def patch(self):
        fake = self

        def call(client_self, messages, tool=None):
            name = tool["function"]["name"]
            user = messages[-1]["content"]
            fake.calls.append((name, user))
            client_self.calls += 1
            return fake.handlers[name](user)

        return mock.patch("services.extraction.llm.LLMClient.__call__", call)

    def tools_called(self) -> list[str]:
        return [name for name, _ in self.calls]
