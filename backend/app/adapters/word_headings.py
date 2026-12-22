"""Which paragraphs of a Word file are headings, by what the file says of itself.

In order: a style named Heading N, an outline level on the paragraph or its styles, and the
document's own contents page. Bold or large text alone is never taken for a heading.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from docx.document import Document as DocumentType
from docx.oxml.ns import qn

from app.pipeline.content_coverage import normalized_text

# Authors also set outline levels on whole paragraphs; a heading is one short line.
_LONGEST = 60
_ENTRY = re.compile(r"^(?P<title>.*?\S)(?P<leader>[\s.．…·‧⋯]+)(?P<page>\d{1,4}|[ivxlc]{1,6})$")
_FIGURE_ENTRY = re.compile(r"(附?[圖表]|圖表|figure|table)\s*[\d一二三四五六七八九十]", re.IGNORECASE)
_NUMERALS = "一二三四五六七八九十百〇零"
# Numbering of a title, matched top to bottom; the first number is how deep that kind stands.
_NUMBERS = [(rank, re.compile(pattern)) for rank, pattern in (
    (0, r"[壹貳參叁肆伍陸柒捌玖拾]+\s*[、.．]"), (1, rf"第\s*[{_NUMERALS}\d]+\s*[章篇編]"),
    (2, rf"第\s*[{_NUMERALS}\d]+\s*節"), (3, rf"[{_NUMERALS}]+\s*[、.．]"), (4, rf"[（(]\s*[{_NUMERALS}]+\s*[）)]"),
    (7, r"\d+[.．]\d+[.．]\d+"), (6, r"\d+[.．]\d+"), (5, r"\d+\s*[、.．]"), (8, r"[（(]\s*\d+\s*[）)]"),
    (9, r"[A-Za-z]\s*[、.．]"))]
# Contents lines stand together; blank or wrapped lines may come between two of them.
_CONTENTS_GAP = 3


@dataclass
class _Entry:
    title: str
    level: int


def heading_levels(document: DocumentType, paragraphs: list[Any], text_of: Callable[[Any], str]) -> dict[Any, int]:
    """Paragraph element -> heading level, for the body paragraphs that are headings."""
    texts = [text_of(paragraph) for paragraph in paragraphs]
    levels: dict[Any, int] = {}
    for paragraph, text in zip(paragraphs, texts, strict=True):
        if text and (level := _stated_level(document, paragraph._p, text)):
            levels[paragraph._p] = level
    entries, last = _contents(document, paragraphs, texts)
    for index, level in _listed(entries, texts, last + 1):
        levels.setdefault(paragraphs[index]._p, level)
    return levels


def _style_chain(document: DocumentType, p) -> list[Any]:
    properties = p.pPr
    style_id = properties.pStyle.val if properties is not None and properties.pStyle is not None else None
    chain: list[Any] = []
    while style_id:
        style = document.styles.element.get_by_id(style_id)
        if style is None or style in chain:
            break
        chain.append(style)
        style_id = style.basedOn.val if style.basedOn is not None else None
    return chain


def _name(style) -> str:
    return (style.name_val or "").strip().lower()


def _stated_level(document: DocumentType, p, text: str) -> int:
    """The level the paragraph or its styles give; 0 for body text or when nothing is said."""
    chain = _style_chain(document, p)
    if chain and _name(chain[0]).startswith(("toc", "目錄")):
        return 0
    if chain and (named := re.match(r"(?:heading|標題)\s*(\d*)", _name(chain[0]))):
        return max(1, min(int(named[1] or 1), 6))
    for source in [p, *chain]:
        properties = source.pPr
        outline = properties.find(qn("w:outlineLvl")) if properties is not None else None
        level = int(outline.get(qn("w:val"), "9")) + 1 if outline is not None else None
        if level is None and source is not p and (named := re.match(r"(?:heading|標題)\s*(\d+)", _name(source))):
            level = int(named[1])
        if level is not None:
            title = len(normalized_text(text)) <= _LONGEST and not text.rstrip().endswith(("。", "；", "，"))
            return min(level, 6) if level <= 9 and title else 0
    return 0


def _number(text: str) -> tuple[int, str] | None:
    """How deep the kind of number a title starts with stands, and that number."""
    for rank, pattern in _NUMBERS:
        if match := pattern.match(text.strip()):
            return rank, normalized_text(match[0])
    return None


def _contents(document: DocumentType, paragraphs, texts) -> tuple[list[_Entry], int]:
    """The entries of the contents page in order, and the index of its last line (-1 without one)."""
    runs: list[list[tuple[int, str, str, int]]] = []
    for index, (paragraph, text) in enumerate(zip(paragraphs, texts, strict=True)):
        match = _ENTRY.match(text)
        if not match or _FIGURE_ENTRY.match(text):
            continue
        chain = _style_chain(document, paragraph._p)
        styled = re.match(r"toc\s*(\d)", _name(chain[0])) if chain else None
        dots = len(re.sub(r"[\s·‧]", "", match["leader"]).replace("…", "..."))
        if styled or dots >= 3 or "\t" in match["leader"] and _number(text):
            if not runs or index - runs[-1][-1][0] > _CONTENTS_GAP:
                runs.append([])
            runs[-1].append((index, match["title"], match["page"], int(styled[1]) if styled else 0))
    found = max(runs, key=len, default=[])
    pages = [int(page) for _, _, page, _ in found if page.isdigit()]
    forward = sum(a <= b for a, b in zip(pages, pages[1:], strict=False))
    # Page numbers go up; prices after dotted lines do not have to.
    if len(found) < 2 or forward < 0.8 * (len(pages) - 1):
        return [], -1
    numbers = [_number(title) for _, title, _, _ in found]
    ranks = sorted({number[0] for number in numbers if number})
    styled_levels = len({level for *_, level in found}) > 1
    entries = [_Entry(title, level if styled_levels and level else ranks.index(number[0]) + 1 if number else 1)
               for (_, title, _, level), number in zip(found, numbers, strict=True)]
    return entries, found[-1][0]


def _listed(entries: list[_Entry], texts: list[str], start: int) -> list[tuple[int, int]]:
    """(paragraph index, level) of the entries found after the contents page.

    First the lines that repeat an entry word for word. An entry reworded in one place only
    must keep its number, stand between its neighbours and share more than half its letters.
    """
    lines = {index: normalized_text(text) for index, text in enumerate(texts) if index >= start and text}
    places: list[int | None] = []
    reached = start - 1
    for entry in entries:
        title = normalized_text(entry.title)
        place = next((i for i, line in lines.items() if i > reached and line == title), None)
        places.append(place)
        reached = place if place is not None else reached
    for number, entry in enumerate(entries):
        label = _number(entry.title)
        if places[number] is not None or label is None:
            continue
        before = max((p for p in places[:number] if p is not None), default=start - 1)
        after = min((p for p in places[number + 1:] if p is not None), default=len(texts))
        title = normalized_text(entry.title).removeprefix(label[1])
        best = max(((SequenceMatcher(None, title, line.removeprefix(label[1]), autojunk=False).ratio(), -i)
                    for i, line in lines.items()
                    if before < i < after and len(line) <= _LONGEST and _number(texts[i]) == label), default=(0.0, 0))
        if best[0] > 0.5:
            places[number] = -best[1]
    return [(place, entry.level) for place, entry in zip(places, entries, strict=True) if place is not None]
