"""Download the statute PDFs listed (with `url`) in the corpus config.

    python -m legal_copilot.ingest.fetch

Skips files that already exist and validates that each download really is a PDF (government
sites sometimes return an HTML error page with status 200). If a site blocks automated
downloads, download the PDF in a browser and place it at the `file` path instead.
"""

from __future__ import annotations

import argparse
import logging
import time
import urllib.request

from legal_copilot.config import load_corpus, load_settings

logger = logging.getLogger("fetch")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537"


def download(url: str, retries: int = 3, timeout: int = 60) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError(f"not a PDF ({len(data)} bytes, starts {data[:15]!r})")
            return data
        except Exception as err:
            last = err
            time.sleep(2**attempt)
    raise RuntimeError(f"failed to download {url}: {last}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="re-download existing files")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    corpus = load_corpus(settings.corpus)
    missing = 0
    for act in corpus.all_acts:
        path = settings.path(act.file)
        if path.exists() and not args.force:
            logger.info("OK   %s (already present)", act.code)
            continue
        urls = [act.url] if isinstance(act.url, str) else list(act.url or [])
        if not urls:
            logger.warning("MISS %s: no url configured; place the PDF at %s", act.code, act.file)
            missing += 1
            continue
        for url in urls:
            try:
                data = download(url)
            except RuntimeError as err:
                logger.warning("FAIL %s: %s", act.code, err)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            logger.info("GOT  %s: %d KB from %s", act.code, len(data) // 1024, url)
            break
        else:
            missing += 1
    logger.info("%d act(s) still missing", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
