"""A third, independent reader settles lines the review's reading disagrees with the delivery on.

The second model reading is not ground truth: it shares the drafting model's
weights and sometimes "corrects" what the source actually prints. PaddleOCR
reads the same original with unrelated machinery. Only the differing spans are
compared, so OCR noise elsewhere in a long line does not matter; a span OCR
cannot settle leaves the line unverified.
"""
import difflib
import re

from app.pipeline.content_coverage import normalized_text
from app.pipeline.zh_text import _get_opencc, to_taiwan_traditional

CONTEXT = 3        # characters kept on each side of a differing span
MIN_EVIDENCE = 4   # a snippet shorter than this is too common to be a vote
MIN_SIMILARITY = 0.6


def _folded(text):
    return normalized_text(to_taiwan_traditional(text))


def _one_script(text):
    """Folded with every character in one script: OCR writes 松 for 鬆 inside traditional lines."""
    converter = _get_opencc("t2s")
    return _folded(converter.convert(text) if converter else text)


def _counterpart(line, delivered):
    """(as delivered, folded) of the delivered line this reading line stands for, or (None, None)."""
    target = _folded(line)
    best, score = (None, None), 0.0
    for candidate in delivered.splitlines():
        folded = _folded(candidate)
        if folded:
            ratio = difflib.SequenceMatcher(None, target, folded, autojunk=False).ratio()
            if ratio > score:
                best, score = (candidate.strip(), folded), ratio
    return best if score >= MIN_SIMILARITY else (None, None)


def _snippets(reading, delivered):
    """(delivered_snippet, reading_snippet) around each span where the two differ."""
    matcher = difflib.SequenceMatcher(None, delivered, reading, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            yield (delivered[max(0, i1 - CONTEXT):i2 + CONTEXT], reading[max(0, j1 - CONTEXT):j2 + CONTEXT])


def _ocr_window(text, ocr_lines, fold=_folded):
    """The one to three consecutive OCR lines that read this line (OCR wraps long lines).

    Comparing against the whole picture would let 「Numeral Samples」 elsewhere
    vote on 「Alphabet Samles」.
    """
    folded = [fold(line) for line in ocr_lines]
    best, score = ("", ""), 0.0
    for start in range(len(folded)):
        for end in range(start + 1, min(start + 3, len(folded)) + 1):
            window = "".join(folded[start:end])
            ratio = difflib.SequenceMatcher(None, text, window, autojunk=False).ratio()
            if ratio > score:
                best, score = ("\n".join(ocr_lines[start:end]), window), ratio
    return best if score >= MIN_SIMILARITY else ("", "")


def adjudicate(disputed, delivered, ocr_lines):
    """Verdict per disputed reading line: delivery (OCR backs the delivery), reading, or unresolved.

    Each verdict carries the delivered line and the OCR lines it was judged on,
    as read, so an auditor can see the evidence rather than a bare vote.
    """
    verdicts = []
    for line in disputed:
        reading = _folded(line)
        delivered_line, counterpart = _counterpart(line, delivered)
        own_reads, own = _ocr_window(reading, ocr_lines)
        if (counterpart is not None and len(reading) >= MIN_EVIDENCE and reading in own and counterpart not in own
                and counterpart in _ocr_window(counterpart, ocr_lines)[1]):
            # OCR reads both lines, each on its own: the source prints them both, so the
            # reading's line was omitted from the delivery, not misread. When OCR cannot find
            # the delivered look-alike (「值得信賴的態度★2」 merged from 「值得信任的」 /
            # 「態度 ★2」), it stays a disputed misread.
            delivered_line, counterpart = None, None
        verdict = "unresolved"
        if counterpart is None:
            ocr_reads = own_reads
            if len(reading) >= MIN_EVIDENCE and reading in own:
                verdict = "reading"
        else:
            ocr_reads, ocr = _ocr_window(counterpart, ocr_lines)
            votes = set()
            for ours, theirs in _snippets(reading, counterpart):
                backs_delivery = len(ours) >= MIN_EVIDENCE and ours in ocr
                backs_reading = len(theirs) >= MIN_EVIDENCE and theirs in ocr
                votes.add("delivery" if backs_delivery and not backs_reading else
                          "reading" if backs_reading and not backs_delivery else "unresolved")
            verdict = ("reading" if "reading" in votes else
                       "delivery" if votes == {"delivery"} else "unresolved")
        verdicts.append({"reading_line": line, "delivered_line": delivered_line, "ocr_reads": ocr_reads,
                         "verdict": verdict})
    return verdicts


_HAN = re.compile(r"[\u3400-\u9fff]")
UNREADABLE = "[?]"  # how a draft marks a character it could not read


def check_lettering(lettering, ocr_lines):
    """(backed, differs): whether OCR reads every delivered line, and the lines it reads otherwise.

    A line counts as read otherwise only when OCR has one of about the same length with
    different Chinese characters in the same place; OCR confuses 0/o and 1/l by itself. A line
    OCR does not find is neither: small print it misses proves nothing. Lines the draft marked
    unreadable are left out, and at least one line must be long enough to be a vote.
    """
    everything = "".join(_one_script(line) for line in ocr_lines)
    lines = {_one_script(line): line.strip() for line in lettering if UNREADABLE not in line and _folded(line)}
    missing = {folded: line for folded, line in lines.items() if folded not in everything}
    differs = []
    for folded, line in missing.items():
        reads, window = _ocr_window(folded, ocr_lines, _one_script) if len(folded) >= MIN_EVIDENCE else ("", "")
        changes = [op for op in difflib.SequenceMatcher(None, folded, window, autojunk=False).get_opcodes()
                   if op[0] != "equal"]
        # 「健康」 against 「保健」 is one insertion and one deletion, not a replacement.
        if (window and abs(len(window) - len(folded)) <= 2
                and _HAN.search("".join(folded[i1:i2] for _, i1, i2, _, _ in changes))
                and _HAN.search("".join(window[j1:j2] for _, _, _, j1, j2 in changes))):
            differs.append({"delivered_line": line, "ocr_reads": reads})
    return bool(not missing and any(len(folded) >= MIN_EVIDENCE for folded in lines)), differs
