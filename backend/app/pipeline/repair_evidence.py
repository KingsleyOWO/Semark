"""What, other than the model that wrote it, says a delivery is wrong and what the source prints.

A repair starts only on such evidence (decided 2026-12-22). For a picture that is PaddleOCR
backing another look at it, the review's own reading or wording its remark quotes, against the
delivery; for a PDF page it is the page's own text. A remark alone, a disagreement OCR cannot
settle and a picture without OCR leave the delivery as it is, labelled unverified.
"""
import collections
import functools
from pathlib import Path

from app.pipeline.content_coverage import normalized_text
from app.pipeline.image_edits import _QUOTED
from app.pipeline.image_source_review import appears_in
from app.pipeline.line_adjudication import MIN_EVIDENCE, adjudicate
from app.pipeline.review_policy import soft_review_remark

RUNNING_PAGES = 3    # a line on this many pages is a running head, not this page's content
INVISIBLE_TEXT = 3   # PDF text render mode of the layer an OCR program puts behind a scan


def _long_enough(text):
    return len(normalized_text(text)) >= MIN_EVIDENCE


def settled_against_delivery(reading, remarks, delivered, ocr_lines):
    """Wording PaddleOCR and another look at the picture both read and the delivery lacks or has differently."""
    if not ocr_lines:
        return []
    disputed = [line for line in (reading or "").splitlines() if _long_enough(line) and not appears_in(line, delivered)]
    found = [v["reading_line"] for v in adjudicate(disputed, delivered, ocr_lines) if v["verdict"] == "reading"]
    # OCR's own lines too: a reading may run a list's labels together (「友善的、值得信任的態度×2」), and OCR wraps one.
    found += [line for line in ocr_lines if _long_enough(line) and appears_in(line, reading or "")
              and not appears_in(line, delivered)]
    ocr = "\n".join(ocr_lines)
    for remark in remarks or []:
        if soft_review_remark(remark):
            continue
        for match in _QUOTED.finditer(remark):
            quote = next(g for g in match.groups() if g is not None)
            if _long_enough(quote) and appears_in(quote, ocr) and not appears_in(quote, delivered):
                found.append(quote)
    return list(dict.fromkeys(found))


@functools.lru_cache(maxsize=4)
def _printed_lines(path, _modified):
    """Every page's own text lines, running heads and page numbers left out; nothing for a scan's OCR layer."""
    import fitz

    pages = []
    with fitz.open(path) as pdf:
        for page in pdf:
            printed = any(span["type"] != INVISIBLE_TEXT for span in page.get_texttrace())
            pages.append([line.strip() for line in page.get_text().splitlines()] if printed else [])
    count = collections.Counter(key for lines in pages for key in {normalized_text(line) for line in lines})
    return [[line for line in lines if _long_enough(line) and not normalized_text(line).isdigit()
             and count[normalized_text(line)] < RUNNING_PAGES] for lines in pages]


def printed_page_lines(pdf, page):
    pages = _printed_lines(str(pdf), Path(pdf).stat().st_mtime_ns)
    return pages[page] if 0 <= page < len(pages) else []


def undelivered_page_lines(pdf, page, delivered):
    """Lines of the page's own text that the delivery nowhere has."""
    return [line for line in printed_page_lines(pdf, page) if not appears_in(line, delivered)]


def lost_wording(lines, before, after):
    """Lines a witness reads that were delivered before a repair and no longer are."""
    return [line for line in lines or [] if _long_enough(line) and appears_in(line, before) and not appears_in(line, after)]
