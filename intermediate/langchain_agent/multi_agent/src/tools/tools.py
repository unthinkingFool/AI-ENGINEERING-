import os
import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient

load_dotenv()
tavily_api_key = os.getenv("TAVILY_API_KEY")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# create the Tavily client once and reuse it
tavily = TavilyClient(api_key=tavily_api_key)


def _fallback_text(url: str):
    """Used when a site blocks our request. Returns page text, or None."""
    try:
        res = tavily.extract(urls=[url])
        results = res.get("results", [])
        if results and results[0].get("raw_content"):
            return results[0]["raw_content"]
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Tool 1: web search 
# ---------------------------------------------------------------------------
@tool
def web_search(query: str):
    """
    Search the web using Tavily and return the results.
    """
    response = tavily.search(query=query, max_results=5)

    text = []

    for r in response["results"]:
        text.append(f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n\n")

    return "\n-----------------\n".join(text)


# ---------------------------------------------------------------------------
# Tool 2: web scraper 
# ---------------------------------------------------------------------------
@tool
def scrape_webpage(url: str):
    """
    Open a web page from its URL and return its title, headings and main text.
    Use this after web_search when you need the full content of a specific page.
    """
    # 1. Validate the URL
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return f"Error: invalid URL {url!r}. It must start with http:// or https://"

    # 2. Download the page (return errors as text so the agent doesn't crash)
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        return f"Error: request timed out for {url}"
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code
        # blocked by the site -> try the fallback reader before giving up
        if status in (401, 403, 429):
            text = _fallback_text(url)
            if text:
                text = re.sub(r"\s+", " ", text).strip()
                return f"Title: (via fallback reader)\nURL: {url}\n\nText:\n{text[:3000]}"
        return f"Error: HTTP {status} for {url}"
    except requests.exceptions.RequestException as e:
        return f"Error: request failed: {e}"

    if "html" not in response.headers.get("Content-Type", "").lower():
        return f"Error: {url} is not an HTML page"

    # 3. Parse it
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else "No title"
    headings = [h.get_text(strip=True) for h in soup.find_all(["h1", "h2", "h3"])]
    headings = [h for h in headings if h][:10]

    # re: collapse all whitespace into single spaces
    text = re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()
    # re: find email addresses
    emails = sorted(set(EMAIL_RE.findall(text)))

    # 4. Build a short answer (limit size so the LLM context isn't flooded)
    result = f"Title: {title}\nURL: {url}\n"
    if headings:
        result += "Headings:\n" + "\n".join(f"- {h}" for h in headings) + "\n"
    if emails:
        result += f"Emails: {', '.join(emails)}\n"
    result += f"\nText:\n{text[:3000]}"
    return result

