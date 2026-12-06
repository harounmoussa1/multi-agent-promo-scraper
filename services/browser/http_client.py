"""Client HTTP poli : User-Agent, pause entre deux requêtes sur un même site, robots.txt."""
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from core import config


class HttpClient:
    def __init__(self):
        self._robots: dict[str, RobotFileParser] = {}  # "https://site" -> robots.txt lu
        self._last_request: dict[str, float] = {}      # domaine -> heure de la dernière requête

    def wait_politely(self, url: str) -> None:
        domain = urlparse(url).netloc
        elapsed = time.time() - self._last_request.get(domain, 0)
        if elapsed < config.REQUEST_DELAY_SECONDS:
            time.sleep(config.REQUEST_DELAY_SECONDS - elapsed)
        self._last_request[domain] = time.time()

    def get(self, url: str) -> requests.Response:
        """GET avec pause de politesse. Lève requests.RequestException en cas d'échec réseau."""
        self.wait_politely(url)
        return requests.get(url, timeout=config.REQUEST_TIMEOUT_SECONDS,
                            headers={"User-Agent": config.USER_AGENT})

    def robots(self, url: str) -> RobotFileParser:
        """robots.txt du site de `url` (lu une seule fois, puis gardé en cache)."""
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self._robots:
            rp = RobotFileParser()
            try:
                r = requests.get(base + "/robots.txt", timeout=10,
                                 headers={"User-Agent": config.USER_AGENT})
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            self._robots[base] = rp
        return self._robots[base]

    def allowed_by_robots(self, url: str) -> bool:
        return self.robots(url).can_fetch(config.USER_AGENT, url)
