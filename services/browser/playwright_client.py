"""Rendu d'une page chargée en JavaScript avec un vrai navigateur (Playwright, Chromium)."""
import asyncio
import sys

from core import config

# Playwright a besoin de cette boucle asyncio sous Windows (sinon erreur dans Streamlit)
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


def render(url: str) -> str:
    """Ouvre la page, descend pour déclencher le chargement des produits et renvoie le HTML."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent=config.USER_AGENT)
        page.goto(url, wait_until="networkidle", timeout=config.REQUEST_TIMEOUT_SECONDS * 1000)
        for _ in range(3):
            page.mouse.wheel(0, 4000)
            page.wait_for_timeout(500)
        html = page.content()
        browser.close()
    return html
