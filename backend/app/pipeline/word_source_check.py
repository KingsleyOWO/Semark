"""Is every text of the Word file in the delivery? Asked of the file, not of the parse.

Blocks only prove that what was parsed is delivered. This reads the package's XML itself and
shares no code with the Word parser, so what the parser cannot see is still counted.
"""

import re
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from lxml import etree

from app.pipeline.content_coverage import TextCoverage, normalized_text
from app.pipeline.privacy import scrub_transcribed_privacy
from app.pipeline.zh_text import to_taiwan_traditional

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
D = "{http://schemas.openxmlformats.org/drawingml/2006/diagram}"
_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
# Not text of the document as it reads: removed text, and the copy of a drawing for older readers.
_NOT_READ = {W + "del", W + "moveFrom", _FALLBACK}
_MAX_PART = 200_000_000
# Repeated on every page or addressed to the author: never delivered, only counted.
LEFT_OUT = {"header", "footer", "comment"}
_PARTS = (
    (re.compile(r"word/document\d*\.xml$"), "body"), (re.compile(r"word/footnotes\.xml$"), "footnote"),
    (re.compile(r"word/endnotes\.xml$"), "endnote"), (re.compile(r"word/charts/chart\d*\.xml$"), "chart"),
    (re.compile(r"word/diagrams/data\d*\.xml$"), "diagram"), (re.compile(r"word/header\d*\.xml$"), "header"),
    (re.compile(r"word/footer\d*\.xml$"), "footer"), (re.compile(r"word/comments\.xml$"), "comment"),
)


def check_word_source(path: Path, delivered: Iterable[str]) -> dict[str, Any]:
    """The texts of the .docx at ``path`` that the delivered documents do not hold."""
    try:
        with zipfile.ZipFile(path) as archive:
            texts = list(_texts(archive))
    except (OSError, zipfile.BadZipFile, etree.XMLSyntaxError, ValueError) as exc:
        return {"checked": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}
    coverage = TextCoverage(_comparable(text) for text in delivered)
    left_out = Counter(kind for kind, _ in texts if kind in LEFT_OUT)
    expected = [(kind, text) for kind, text in texts if kind not in LEFT_OUT]
    missing = [(kind, text) for kind, text in dict.fromkeys(expected) if not _delivered(kind, text, coverage)]
    return {"checked": True, "texts": len(expected), "missing": [{"kind": kind, "text": text} for kind, text in missing],
            "left_out": dict(left_out)}


def _comparable(text: str) -> str:
    return to_taiwan_traditional(unicodedata.normalize("NFKC", text))


def _delivered(kind: str, text: str, coverage: TextCoverage) -> bool:
    if not coverage.missing_lines(_comparable(scrub_transcribed_privacy(text))):
        return True
    if kind != "chart":
        return False
    try:
        value = float(text)
    except ValueError:
        return False
    # A chart may show the stored 0.1234 as 12.34%.
    return any(not coverage.missing_lines(f"{shown:.15g}") for shown in (value, value * 100))


def _texts(archive: zipfile.ZipFile) -> Iterator[tuple[str, str]]:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)
    parts = [(kind, info) for pattern, kind in _PARTS for info in archive.infolist() if pattern.match(info.filename)]
    if any(info.file_size > _MAX_PART for _, info in parts):
        raise ValueError("a text part is over the size limit")
    cited: set[tuple[str, str | None]] = set()
    for kind, info in parts:
        root = etree.fromstring(archive.read(info), parser)
        if kind == "body":
            cited = {(name, ref.get(W + "id")) for name in ("footnote", "endnote")
                     for ref in root.iter(f"{W}{name}Reference") if not _dropped(ref)}
        if kind == "chart":
            found = [_drawn(p) for p in root.iter(A + "p")] + [v.text or "" for v in root.iter(C + "v")]
        elif kind == "diagram":
            found = [_drawn(p) for point in root.iter(D + "pt") for p in point.iter(A + "p")]
        else:
            for paragraph in root.iter(W + "p"):
                if _dropped(paragraph):
                    continue
                if kind in ("footnote", "endnote") and not any(
                        (kind, note.get(W + "id")) in cited for note in paragraph.iterancestors(W + kind)):
                    continue
                text = "".join(_written(paragraph)).strip()
                if normalized_text(text):
                    yield _place(paragraph) if kind == "body" else kind, text
            continue
        yield from ((kind, text.strip()) for text in found if normalized_text(text))


def _dropped(element) -> bool:
    """Inside removed text, a table row marked as deleted, or the copy for older readers."""
    return any(a.tag in _NOT_READ or a.tag == W + "tr" and a.find(f"{W}trPr/{W}del") is not None
               for a in element.iterancestors())


def _place(paragraph) -> str:
    for ancestor in paragraph.iterancestors(W + "txbxContent", W + "tbl"):
        return "text_box" if ancestor.tag == W + "txbxContent" else "table"
    return "body"


def _written(element) -> Iterator[str]:
    """The paragraph's own characters; a text box or table inside it has paragraphs of its own."""
    for child in element:
        if child.tag in _NOT_READ or child.tag in (W + "txbxContent", W + "tbl"):
            continue
        if child.tag == W + "t":
            yield child.text or ""
        elif child.tag in (W + "br", W + "cr"):
            yield "\n"
        elif child.tag == W + "tab":
            yield " "
        else:
            yield from _written(child)


def _drawn(paragraph) -> str:
    return "".join(t.text or "" for t in paragraph.iter(A + "t"))
