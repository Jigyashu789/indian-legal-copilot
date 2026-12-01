"""Extract clean text from bare-act PDFs (India Code format)."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

_PAGE_NUMBER = re.compile(r"^\s*\d{1,4}\s*$")
_ENACTING_FORMULA = re.compile(r"\bBE\s+it\s+enacted\b", re.IGNORECASE)
_CONSTITUTION_START = re.compile(r"\bWE,\s*THE\s+PEOPLE\s+OF\s+INDIA\b", re.IGNORECASE)


def extract_text(pdf_path: str | Path) -> str:
    """Return the concatenated text of all pages."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    logger.info("Extracted %d pages from %s", len(pages), pdf_path)
    return "\n".join(pages)


def normalize(text: str) -> str:
    """Normalise unicode, dashes and whitespace; drop bare page numbers."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("—", "—").replace("–", "–").replace("\xa0", " ")
    lines = []
    for line in text.splitlines():
        if _PAGE_NUMBER.match(line):
            continue
        lines.append(re.sub(r"[ \t]+", " ", line).rstrip())
    return "\n".join(lines)


def strip_front_matter(text: str) -> str:
    """Drop the 'ARRANGEMENT OF SECTIONS' table that precedes the enacted text.

    The table lists every section title without a body, which would otherwise be
    parsed as hundreds of empty sections.
    """
    for pattern in (_ENACTING_FORMULA, _CONSTITUTION_START):
        match = pattern.search(text)
        if match:
            return text[match.start() :]
    logger.warning("No enacting formula found; keeping full text")
    return text


def load_act_text(pdf_path: str | Path) -> str:
    return strip_front_matter(normalize(extract_text(pdf_path)))
