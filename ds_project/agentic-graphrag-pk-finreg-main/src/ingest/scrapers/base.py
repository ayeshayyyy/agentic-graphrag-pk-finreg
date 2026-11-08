"""Shared scraper client and adapter interface.

The access rules in PROJECT_PLAN.md section 3 are enforced here, so that no adapter can
skip them: honest User-Agent, robots.txt, per-host rate limits, and a hard stop on any
refusal. There is deliberately no option for spoofing a browser or retrying a refusal.
"""

from __future__ import annotations

import time
import urllib.robotparser
from abc import ABC, abstractmethod
from collections.abc import Iterator
from urllib.parse import urlsplit

import requests

from contracts import Candidate

USER_AGENT = "agentic-graphrag-pk-finreg/0.1 (academic research project; polite document collector)"
DEFAULT_MIN_DELAY = 3.0
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
REFUSAL_STATUSES = {401, 403, 429, 451}
RETRYABLE_STATUSES = {500, 502, 503, 504}
CHALLENGE_MARKERS = (b"cf-chl", b"challenge-platform")


class AccessBlocked(Exception):
    """The site refused automated access. Stop and report; never work around it."""


class PoliteClient:
    def __init__(
        self,
        user_agent: str = USER_AGENT,
        min_delay: float = DEFAULT_MIN_DELAY,
        timeout: float = 60.0,
        max_retries: int = 3,
        session: requests.Session | None = None,
        sleep=time.sleep,
        clock=time.monotonic,
    ) -> None:
        self.user_agent = user_agent
        self.min_delay = min_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self._sleep = sleep
        self._clock = clock
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def _wait_turn(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            remaining = self.min_delay - (self._clock() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request[host] = self._clock()

    def _load_robots(self, scheme: str, host: str) -> urllib.robotparser.RobotFileParser | None:
        """Return parsed rules, or None when the site publishes no robots file."""
        if host in self._robots:
            return self._robots[host]
        url = f"{scheme}://{host}/robots.txt"
        self._wait_turn(host)
        response = self.session.get(url, timeout=self.timeout)
        if response.status_code in REFUSAL_STATUSES:
            raise AccessBlocked(f"{url} returned HTTP {response.status_code}")
        parser = None
        if response.status_code == 200:
            parser = urllib.robotparser.RobotFileParser()
            parser.parse(response.text.splitlines())
        self._robots[host] = parser
        return parser

    def check_allowed(self, url: str) -> None:
        parts = urlsplit(url)
        rules = self._load_robots(parts.scheme, parts.netloc)
        if rules is not None and not rules.can_fetch(self.user_agent, url):
            raise AccessBlocked(f"robots.txt disallows {url}")

    def get(self, url: str, stream: bool = False) -> requests.Response:
        """GET a URL under the access rules. Raises AccessBlocked on any refusal."""
        self.check_allowed(url)
        host = urlsplit(url).netloc
        for attempt in range(self.max_retries + 1):
            self._wait_turn(host)
            try:
                response = self.session.get(url, timeout=self.timeout, stream=stream)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.max_retries:
                    raise
                self._sleep(self.min_delay * 2**attempt)
                continue
            if response.status_code in REFUSAL_STATUSES:
                raise AccessBlocked(f"{url} returned HTTP {response.status_code}")
            if response.headers.get("cf-mitigated"):
                raise AccessBlocked(f"{url} returned a Cloudflare challenge")
            if response.status_code in RETRYABLE_STATUSES and attempt < self.max_retries:
                self._sleep(self.min_delay * 2**attempt)
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("unreachable")

    def get_html(self, url: str) -> str:
        response = self.get(url)
        if any(marker in response.content[:20000] for marker in CHALLENGE_MARKERS):
            raise AccessBlocked(f"{url} returned a challenge page")
        return response.text

    def download(self, url: str) -> bytes:
        response = self.get(url, stream=True)
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                response.close()
                raise ValueError(f"{url} exceeds the {MAX_DOWNLOAD_BYTES} byte limit")
            chunks.append(chunk)
        return b"".join(chunks)


class Adapter(ABC):
    """One source site. Adapters only find documents; the collector fetches them."""

    name: str
    licence_note: str = ""

    @abstractmethod
    def discover(self, client: PoliteClient) -> Iterator[Candidate]:
        """Yield candidate documents from the site's public listing pages."""
