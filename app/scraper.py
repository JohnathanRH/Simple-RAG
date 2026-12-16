"""Scrape the Wikipedia category "Unexplained phenomena" into a local corpus.

The scraper uses the MediaWiki API instead of scraping the HTML of the category
page: the API returns the same article list in a stable, machine-readable form
and exposes a plain-text version of every article, so no HTML parsing is
needed.

Outputs (see `output_dir`):
  * one .txt file per article, used by the RAG indexer
  * <name>.jsonl, one JSON object per article, ready to be turned into a
    chat fine-tuning dataset if the assignment moves in that direction
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API_URL = "https://en.wikipedia.org/w/api.php"
CATEGORY = "Category:Unexplained phenomena"

# Wikipedia's robot policy asks for a descriptive User-Agent with contact info.
DEFAULT_USER_AGENT = "SimpleRagCoursework/1.0 (student assignment; https://github.com/)"

REQUEST_DELAY = 0.34  # be polite; one request every ~0.3s

def build_ssl_context() -> ssl.SSLContext | None:
    """Find a CA bundle that lets urllib verify Wikipedia's certificate.

    Python builds for Windows (python.org, MSYS2, Conda) do not always ship a
    usable CA store, so the usual locations are probed before giving up.
    Returns None when the default context should be used.
    """
    candidates: list[str] = []

    env_file = os.getenv("SSL_CERT_FILE")
    if env_file:
        candidates.append(env_file)

    try:
        import certifi  # type: ignore

        candidates.append(certifi.where())
    except ImportError:
        pass

    candidates += [
        r"C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt",
        r"C:\Program Files\Git\usr\ssl\certs\ca-bundle.crt",
        "/usr/ssl/certs/ca-bundle.crt",
        "/etc/ssl/certs/ca-certificates.crt",
    ]

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            try:
                context = ssl.create_default_context(cafile=candidate)
            except OSError:
                continue
            print(f"Using CA bundle: {candidate}")
            return context

    print("! no CA bundle found, falling back to the default SSL context")
    return None


def _api_get(
    params: dict, user_agent: str, context: ssl.SSLContext | None, retries: int = 3
) -> dict:
    """Call the MediaWiki API and return the decoded JSON payload."""
    url = f"{API_URL}?{urlencode({'format': 'json', 'formatversion': '2', **params})}"
    request = Request(url, headers={"User-Agent": user_agent, "Accept": "application/json"})

    for attempt in range(retries):
        try:
            with urlopen(request, timeout=30, context=context) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  ! request failed ({error}); retrying in {wait}s")
            time.sleep(wait)

    raise RuntimeError("unreachable")


def fetch_category_articles(
    category: str, user_agent: str, context: ssl.SSLContext | None
) -> list[str]:
    """Return the titles of the articles directly listed in the category.

    Subcategories are skipped on purpose: only the pages shown on the category
    page itself are collected.
    """
    titles: list[str] = []
    continuation: dict | None = None

    while True:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "page",  # ns=0 only, i.e. no subcategories and no files
            "cmlimit": "500",
        }
        if continuation:
            params["cmcontinue"] = continuation["cmcontinue"]

        payload = _api_get(params, user_agent, context)
        for member in payload.get("query", {}).get("categorymembers", []):
            titles.append(member["title"])

        continuation = payload.get("continue")
        if not continuation:
            break

    return titles


def fetch_extracts(
    titles: list[str], user_agent: str, context: ssl.SSLContext | None
) -> dict[str, str]:
    """Return {title: plain-text article body} for every requested title.

    The extracts API only returns one *full* article per request, so every
    title is fetched on its own.  Redirects are resolved by the API; the
    original title is kept as the key.
    """
    extracts: dict[str, str] = {}

    for number, title in enumerate(titles, start=1):
        payload = _api_get(
            {
                "action": "query",
                "prop": "extracts",
                "titles": title,
                "explaintext": "1",
                "exsectionformat": "plain",
                "redirects": "1",
            },
            user_agent,
            context,
        )

        pages = payload.get("query", {}).get("pages", [])
        page = pages[0] if pages else {}
        if page.get("missing"):
            print(f"  [{number}/{len(titles)}] missing: {title}")
            continue

        text = clean_text(page.get("extract", ""))
        if text:
            extracts[title] = text
            print(f"  [{number}/{len(titles)}] {title} ({len(text.split())} words)")
        else:
            print(f"  [{number}/{len(titles)}] empty extract: {title}")

        time.sleep(REQUEST_DELAY)

    return extracts


def clean_text(text: str) -> str:
    """Normalise the raw extract into a compact, chunk-friendly document.

    Paragraph breaks are kept (collapsed to a single blank line) because the
    chunker splits on them: a paragraph is a much better retrieval unit than
    an arbitrary slice of characters.
    """
    lines = [line.rstrip() for line in text.splitlines()]

    out: list[str] = []
    blank = False
    for line in lines:
        if not line.strip():
            blank = True
            continue
        if blank and out:
            out.append("")
        blank = False
        out.append(line)

    return "\n".join(out).strip()


def slugify(title: str) -> str:
    """Turn an article title into a safe file name."""
    keep = []
    for char in title.lower():
        if char.isalnum():
            keep.append(char)
        elif char in " -_":
            keep.append("-")
    slug = "".join(keep)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")


def build_document(title: str, text: str) -> str:
    """Prefix the body with its title so the retriever sees the topic."""
    return f"# {title}\n\n{text}"


def write_corpus(
    articles: dict[str, str], output_dir: Path, dataset_name: str
) -> tuple[int, Path]:
    """Write one text file per article plus a JSONL dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir.parent / f"{dataset_name}.jsonl"

    written = 0
    with jsonl_path.open("w", encoding="utf-8") as dataset:
        for title, text in articles.items():
            slug = slugify(title)
            if not slug:
                continue

            document = build_document(title, text)
            (output_dir / f"{slug}.txt").write_text(document, encoding="utf-8")

            dataset.write(
                json.dumps(
                    {
                        "title": title,
                        "url": "https://en.wikipedia.org/wiki/"
                        + title.replace(" ", "_"),
                        "text": text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    return written, jsonl_path


def scrape(
    category: str,
    output_dir: Path,
    dataset_name: str,
    user_agent: str,
    min_words: int,
) -> None:
    context = build_ssl_context()

    print(f"Reading category: {category}")
    titles = fetch_category_articles(category, user_agent, context)
    print(f"  {len(titles)} articles listed in the category")

    print("Downloading article text...")
    articles = fetch_extracts(titles, user_agent, context)

    # Drop stubs; they add noise to the index without carrying information.
    kept = {
        title: text
        for title, text in articles.items()
        if len(text.split()) >= min_words
    }
    skipped = len(articles) - len(kept)
    if skipped:
        print(f"  skipped {skipped} articles shorter than {min_words} words")

    written, jsonl_path = write_corpus(kept, output_dir, dataset_name)
    print(f"Wrote {written} text files to {output_dir}")
    print(f"Wrote dataset to {jsonl_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default=CATEGORY)
    parser.add_argument("--output-dir", default="data/unexplained")
    parser.add_argument("--dataset-name", default="unexplained_phenomena")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    parser.add_argument("--min-words", type=int, default=40)
    args = parser.parse_args()

    scrape(
        category=args.category,
        output_dir=Path(args.output_dir),
        dataset_name=args.dataset_name,
        user_agent=args.user_agent,
        min_words=args.min_words,
    )


if __name__ == "__main__":
    main()
