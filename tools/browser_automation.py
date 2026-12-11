from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import html as html_decoder
import json
import re
import threading
import time
import urllib.parse
import urllib.request

# --- SCHEMAS -------------------------------------------------------------

WEB_SEARCH_SCHEMA = {
    "name": "web_search",
    "description": "Perform a fast parallel DuckDuckGo + Wikipedia web search to retrieve matching websites and snippets for a query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query terms (e.g. 'python playwright tutorial').",
            }
        },
        "required": ["query"],
    },
}

FETCH_WEBPAGE_TEXT_SCHEMA = {
    "name": "fetch_webpage_text",
    "description": "Fetch a URL (fast HTTP-first with headless Brave Playwright fallback for JS apps) and return clean readable text.",
    "input_schema": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The target website URL to read (e.g. 'https://en.wikipedia.org/wiki/Python_(programming_language)').",
            }
        },
        "required": ["url"],
    },
}

PLAY_YOUTUBE_SCHEMA = {
    "name": "play_youtube",
    "description": "Find the top YouTube video for a song, artist, or topic and open/play it directly in Brave Browser.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Song name, artist, or video query (e.g. 'Sambata Marathi rapper song').",
            }
        },
        "required": ["query"],
    },
}

# --- KEEP-ALIVE HTTP CLIENT & TTL SEARCH CACHE ---------------------------

_HTTP_LOCK = threading.Lock()
_HTTP_CLIENT = None

_SEARCH_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE: OrderedDict[str, tuple[float, str]] = OrderedDict()
_SEARCH_CACHE_TTL_SEC = 300.0
_SEARCH_CACHE_MAX = 64

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_API_HEADERS = {
    "User-Agent": "BaburaoDesktopAgent/2.0 (https://localhost/baburao; local-assistant@example.com)",
    "Accept": "application/json",
}


def _get_http_client():
    """Return a shared keep-alive httpx.Client to reuse TLS/TCP connections across searches."""
    global _HTTP_CLIENT
    if _HTTP_CLIENT is not None:
        return _HTTP_CLIENT
    with _HTTP_LOCK:
        if _HTTP_CLIENT is None:
            try:
                import httpx

                _HTTP_CLIENT = httpx.Client(
                    follow_redirects=True,
                    limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
                )
            except Exception:
                return None
    return _HTTP_CLIENT


def _http_get_text(url: str, headers: dict, timeout: float) -> tuple[int, str]:
    """Perform a fast keep-alive HTTP GET using httpx (falling back to urllib)."""
    client = _get_http_client()
    if client is not None:
        resp = client.get(url, headers=headers, timeout=timeout)
        return resp.status_code, resp.text
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return getattr(resp, "status", 200), resp.read().decode("utf-8", errors="ignore")


def _search_ddg(query: str) -> list[str]:
    findings: list[str] = []
    try:
        ddg_url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(query)}&format=json&no_html=1&skip_disambig=1"
        status, body = _http_get_text(ddg_url, headers=_API_HEADERS, timeout=3.0)
        if status == 200 and body:
            data = json.loads(body)
            abstract = (data.get("AbstractText") or data.get("Answer") or data.get("Definition") or "").strip()
            src_url = (data.get("AbstractURL") or data.get("DefinitionURL") or "").strip()
            if abstract:
                findings.append(f"[DuckDuckGo Instant Answer] {abstract}" + (f" ({src_url})" if src_url else ""))
            for topic in (data.get("RelatedTopics") or [])[:3]:
                if isinstance(topic, dict) and topic.get("Text"):
                    findings.append(f"- {topic['Text']}")
    except Exception:
        pass
    return findings


def _search_wikipedia(query: str) -> list[str]:
    findings: list[str] = []
    try:
        wiki_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote(query)}&format=json&srlimit=3"
        )
        status, body = _http_get_text(wiki_url, headers=_API_HEADERS, timeout=3.5)
        if status == 200 and body:
            wdata = json.loads(body)
            for hit in (wdata.get("query", {}).get("search") or [])[:3]:
                title = hit.get("title", "")
                snippet = html_decoder.unescape(re.sub(r"<[^>]+>", "", hit.get("snippet", ""))).strip()
                if title:
                    page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                    findings.append(f"[Wikipedia: {title}] {snippet}\n  Link: {page_url}")
    except Exception:
        pass
    return findings


# --- IMPLEMENTATIONS -----------------------------------------------------


def web_search(query: str) -> str:
    """Query public knowledge & web search APIs (DuckDuckGo + Wikipedia) in parallel with keep-alive + 5-min cache.

    Args:
        query: The search query terms (e.g. 'Zingat song', 'Linus Torvalds').
    """
    query = (query or "").strip()
    if not query:
        return "Error: search query cannot be empty."

    # Only trim polite wrapper prefixes while preserving negation, prepositions, and exact topic words
    clean_q = re.sub(r"^(?:please\s+)?(?:search\s+(?:the\s+web\s+)?for|look\s+up)\s+", "", query, flags=re.IGNORECASE).strip() or query
    cache_key = clean_q.lower()
    now = time.monotonic()

    with _SEARCH_CACHE_LOCK:
        cached = _SEARCH_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _SEARCH_CACHE_TTL_SEC:
            _SEARCH_CACHE.move_to_end(cache_key)
            return cached[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_ddg = pool.submit(_search_ddg, clean_q)
        fut_wiki = pool.submit(_search_wikipedia, clean_q)
        findings = fut_ddg.result() + fut_wiki.result()

    if findings:
        result_str = f"Search results for '{clean_q}':\n\n" + "\n".join(findings)
        with _SEARCH_CACHE_LOCK:
            _SEARCH_CACHE[cache_key] = (now, result_str)
            _SEARCH_CACHE.move_to_end(cache_key)
            while len(_SEARCH_CACHE) > _SEARCH_CACHE_MAX:
                _SEARCH_CACHE.popitem(last=False)
        return result_str

    return (
        f"No verified web results returned for '{clean_q}'. "
        "Do NOT call web_search repeatedly; respond honestly if you do not know exact verified facts."
    )


def play_youtube(query: str) -> str:
    """Resolve the top YouTube video for a song, artist, or topic and open it directly in Brave Browser.

    Args:
        query: Song name, artist, or video search query.
    """
    from config import play_youtube_in_brave

    return play_youtube_in_brave(query)


def _extract_readable_html(html_content: str) -> str:
    cleaned = re.sub(r"<(script|style|noscript|svg).*?>.*?</\1>", " ", html_content, flags=re.DOTALL | re.IGNORECASE)
    text_raw = re.sub(r"<[^>]+>", "\n", cleaned)
    text = html_decoder.unescape(text_raw)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def fetch_webpage_text(url: str) -> str:
    """Fetch a URL using fast HTTP-first GET (~300ms), escalating to headless Brave Playwright only for JS-rendered pages.

    Args:
        url: The target website URL to read (e.g. 'https://en.wikipedia.org/wiki/Python_(programming_language)').
    """
    url = (url or "").strip()
    if not url:
        return "Error: URL cannot be empty."
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    http_err = None
    http_text = ""

    # 0. Wikipedia clean plaintext API fast-path (~250-500ms, skips 8s Playwright + strips sidebar/menu boilerplate)
    wiki_m = re.match(r"^https?://([a-z]{2,3})\.wikipedia\.org/wiki/([^#?]+)", url, flags=re.IGNORECASE)
    if wiki_m:
        try:
            lang, raw_title = wiki_m.group(1).lower(), urllib.parse.unquote(wiki_m.group(2))
            api_url = (
                f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
                f"&exchars=3000&redirects=1&titles={urllib.parse.quote(raw_title)}&format=json"
            )
            status, body = _http_get_text(api_url, headers=_API_HEADERS, timeout=4.0)
            if status == 200 and body:
                pages = (json.loads(body).get("query") or {}).get("pages") or {}
                for page_obj in pages.values():
                    extract = (page_obj.get("extract") or "").strip()
                    if len(extract) >= 120:
                        return _format_scraped_text(url, extract)
        except Exception:
            pass

    # 1. Fast HTTP-first path (~200-400 ms; avoids 4-10s browser launch on static/docs pages)
    try:
        req_headers = _API_HEADERS if "wikipedia.org" in url.lower() else {"User-Agent": _BROWSER_UA}
        status, html_content = _http_get_text(url, headers=req_headers, timeout=4.5)
        if status == 200 and html_content:
            http_text = _extract_readable_html(html_content)
            looks_js_shell = (
                len(http_text) < 220
                and any(tok in html_content.lower() for tok in ("enable javascript", "__next_data__", "id=\"root\"", "id=\"app\""))
            )
            if len(http_text) >= 220 and not looks_js_shell:
                return _format_scraped_text(url, http_text)
    except Exception as e:
        http_err = e

    # 2. Playwright headless Brave fallback for JS-rendered SPAs or strict bot-checked pages
    try:
        from playwright.sync_api import sync_playwright
        from config import launch_playwright_browser

        with sync_playwright() as p:
            browser = launch_playwright_browser(p, headless=True)
            page = browser.new_page()
            page.set_extra_http_headers({"User-Agent": _BROWSER_UA})
            print(f"[Playwright Reader] Navigating to: {url}")
            page.goto(url, wait_until="domcontentloaded", timeout=10000)
            text = page.evaluate("() => document.body.innerText")
            browser.close()

            lines = [line.strip() for line in (text or "").split("\n") if line.strip()]
            cleaned_text = "\n".join(lines)
            if cleaned_text:
                return _format_scraped_text(url, cleaned_text)
    except Exception as playwright_err:
        if http_text:
            return _format_scraped_text(url, http_text)
        return f"Error reading webpage content. HTTP error: {http_err}. Playwright error: {playwright_err}"

    if http_text:
        return _format_scraped_text(url, http_text)
    return f"Error reading webpage content from {url}."


def _format_scraped_text(url: str, text: str) -> str:
    max_chars = 3000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[Content Truncated...]"
    return f"Page content from {url}:\n\n{text}"
