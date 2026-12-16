"""PDF -> per-page text.

Pages are kept separate because the page is our unit of citation: the golden
set's evidence is a (doc, zero-based page index) pair.

Cleaning is deliberately light. Newlines are kept because financial tables
come out of pypdf one row per line, and the chunker packs whole lines so table
rows stay intact.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

EXTRACTOR = "pypdf"

_SPACES = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def extractor_version() -> str:
    import pypdf

    return f"{EXTRACTOR}-{pypdf.__version__}"


def clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [_SPACES.sub(" ", ln).strip() for ln in s.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def extract_pdf_pages(path: Path) -> list[str]:
    """Return cleaned text for every page, in order (index = zero-based page)."""
    import pypdf

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = pypdf.PdfReader(path)
    return [clean_text(p.extract_text() or "") for p in reader.pages]
