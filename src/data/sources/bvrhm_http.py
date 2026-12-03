from __future__ import annotations

import ssl
import time
import urllib.parse
import urllib.robotparser
from dataclasses import dataclass, field

import requests
from requests.adapters import HTTPAdapter

try:
    import truststore
except ImportError:  # pragma: no cover
    truststore = None

DEFAULT_DELAY = 2.1
USER_AGENT = "DentalRagCollector/1.0 (Vietnamese public dental patient education research; polite crawler)"


class _TruststoreAdapter(HTTPAdapter):
    """HTTPAdapter using the OS certificate store via truststore when available."""

    def init_poolmanager(self, *args, **kwargs):
        if truststore is not None:
            ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.load_default_certs()
            kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


def build_session() -> requests.Session:
    """Create a requests Session configured for polite crawling with OS TLS verification."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.5",
        }
    )
    if truststore is not None:
        session.mount("https://", _TruststoreAdapter())
    return session


@dataclass
class RobotsCache:
    """Per-origin cache of parsed robots.txt directives and crawl delays."""

    session: requests.Session
    default_delay: float = DEFAULT_DELAY
    _parsers: dict[str, urllib.robotparser.RobotFileParser] = field(default_factory=dict)

    def _origin(self, url: str) -> str:
        parsed = urllib.parse.urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"

    def _get_parser(self, url: str) -> urllib.robotparser.RobotFileParser:
        origin = self._origin(url)
        if origin in self._parsers:
            return self._parsers[origin]
        rp = urllib.robotparser.RobotFileParser()
        robots_url = f"{origin}/robots.txt"
        try:
            resp = self.session.get(robots_url, timeout=15)
            if resp.status_code == 200:
                rp.parse(resp.text.splitlines())
            elif resp.status_code in (401, 403):
                rp.disallow_all = True
            else:
                rp.allow_all = True
        except requests.RequestException:
            rp.allow_all = True
        self._parsers[origin] = rp
        return rp

    def allowed(self, url: str) -> bool:
        """Return True if robots.txt allows fetching url for our crawler."""
        rp = self._get_parser(url)
        if getattr(rp, "disallow_all", False):
            return False
        if getattr(rp, "allow_all", False):
            return True
        return rp.can_fetch(USER_AGENT, url) and rp.can_fetch("*", url)

    def crawl_delay(self, url: str) -> float:
        """Return the effective polite delay (seconds) for url's origin."""
        rp = self._get_parser(url)
        delay = rp.crawl_delay(USER_AGENT) or rp.crawl_delay("*") or 0.0
        return max(self.default_delay, float(delay))


@dataclass
class HostRateLimiter:
    """Enforce a polite per-host minimum delay between consecutive HTTP requests."""

    min_delay: float = DEFAULT_DELAY
    _last_hit: dict[str, float] = field(default_factory=dict)

    def wait(self, url: str, delay: float | None = None) -> None:
        host = urllib.parse.urlparse(url).netloc.lower()
        target_delay = max(self.min_delay, delay or 0.0)
        now = time.monotonic()
        last = self._last_hit.get(host)
        if last is not None:
            remaining = target_delay - (now - last)
            if remaining > 0:
                time.sleep(remaining)
        self._last_hit[host] = time.monotonic()


def decode_html(response: requests.Response) -> str:
    """Decode HTTP response bytes cleanly to Unicode HTML."""
    raw = response.content
    declared = (response.encoding or "").lower()
    if declared in ("", "iso-8859-1", "latin-1"):
        return raw.decode("utf-8", errors="replace")
    try:
        return raw.decode(response.encoding or "utf-8", errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def get_html(
    session: requests.Session,
    robots: RobotsCache,
    limiter: HostRateLimiter,
    url: str,
    *,
    timeout: int = 25,
    retries: int = 2,
) -> str:
    """Politely fetch an HTML page after checking robots.txt and rate limits."""
    if not robots.allowed(url):
        raise PermissionError(f"Blocked by robots.txt: {url}")
    delay = robots.crawl_delay(url)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        limiter.wait(url, delay)
        try:
            response = session.get(url, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise
        if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            last_error = RuntimeError(f"HTTP {response.status_code} for {url}")
            time.sleep(3.0 * (attempt + 1))
            continue
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and "html" not in content_type and "xml" not in content_type:
            raise ValueError(f"Unexpected Content-Type {content_type!r} for {url}")
        return decode_html(response)
    raise RuntimeError(f"Failed fetching {url}: {last_error}")
