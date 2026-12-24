"""Write into a picture's draft what its two other readers both read otherwise.

Three readers see each original Word picture: the drafting model, the review model reading it
blind, and PaddleOCR. Until 2026-12-23 the two others could only hold a picture back. On one
61-page report the review recorded 54 lines on which both read the same wording and the draft
another, then spent 111 minutes on 29 repairs and kept none: a repaired picture had to pass a
whole new audit, and one unreadable footnote failed it.

Here each line of the drafted lettering is laid against the second reading, and a difference
is corrected only where PaddleOCR reads the second reading's wording and neither of them
reads the draft's. One reader alone changes nothing: the second reading "corrected" an
author's typo, and PaddleOCR reads 0 for o. Agreement of the two is not proof either (both
took a site's 「嘖嘖」 for 「噴噴」), so wording the document itself writes is left alone, every
change is recorded with what each reader read, and the caller keeps the draft as written.

The draft's sentences about the picture (caption, structure, facts, keywords) are its own
words, not a transcription: they are never laid against the print, and change only where
they repeat a misreading corrected in the lettering.
"""
import copy
import difflib
import functools
import re

from app.pipeline.image_edits import _LATIN_WORD, _lookalike, _reads
from app.pipeline.line_adjudication import UNREADABLE
from app.pipeline.zh_text import to_taiwan_traditional

LETTERING = "all_text"
DESCRIPTIONS = ("semantic_caption", "structured_content", "facts", "keywords")

CONTEXT = 2        # characters each side of a difference that must be read with it
MIN_EVIDENCE = 4   # a shorter stretch is found by accident
_HOLE = "\ufffc"   # an unread spot as compared: never equal to lettering
MIN_SIMILARITY = 0.6  # below this another reader's line is another line, not this one read otherwise
STRAY = 2          # characters a reader makes of a stroke or an ornament beside a line
_HAN = re.compile(r"[\u3400-\u9fff]")

NOT_READ_BY_OCR = "ocr does not read the second reading's wording"
ALSO_PRINTED = "the picture also prints the drafted wording"
ACROSS_LINES = "ocr reads the stretch across a line break"
DOCUMENT_WRITES_IT = "the document writes the drafted wording"
REPEATS_A_LINE = "it would repeat another drafted line"
NOT_READ_WHOLE = "ocr does not read the number or word whole"
# The draft's wording was kept on purpose there: the second reading's line is not added beside it.
_SETTLED = {ACROSS_LINES, DOCUMENT_WRITES_IT, REPEATS_A_LINE, NOT_READ_WHOLE}


class _Line:
    """One line as readers are compared: letters and digits only, one script, one case.

    ``start``/``end`` give, for each compared character, the stretch of the written line it
    stands for, so a difference found here is changed there and punctuation stays as written.
    """

    def __init__(self, raw):
        self.raw = raw
        converted = to_taiwan_traditional(raw)
        self.converted = converted if len(converted) == len(raw) else raw
        folded, self.start, self.end = [], [], []
        position = 0
        while position < len(raw):
            if raw.startswith(UNREADABLE, position):
                folded.append(_HOLE)
                self.start.append(position)
                self.end.append(position + len(UNREADABLE))
                position += len(UNREADABLE)
                continue
            char = self.converted[position]
            if char.isalnum() or char == "_":
                for piece in char.casefold():
                    folded.append(piece)
                    self.start.append(position)
                    self.end.append(position + 1)
            position += 1
        self.folded = "".join(folded)

    def span(self, lo, hi, forward=False):
        """Where compared characters [lo, hi) stand in the written line.

        Nothing ([lo, lo)) stands after the character before it, or, forward, before the one
        after it: the 1 left out of 「$3,888」 goes after the 「$」.
        """
        if lo < hi:
            return self.start[lo], self.end[hi - 1]
        if forward and lo < len(self.start):
            return self.start[lo], self.start[lo]
        at = self.end[lo - 1] if lo else (self.start[0] if self.start else len(self.raw))
        return at, at

    def written(self, lo, hi, script=False):
        at, until = self.span(lo, hi)
        return (self.converted if script else self.raw)[at:until]

    def with_edits(self, edits):
        """(the written line with each edit put in, the edits put in): one edit to a stretch.

        An edit is (lo, hi, replacement, forward, evidence) over compared characters.
        """
        kept, taken, reached = [], set(), 0
        for edit in sorted(edits, key=lambda edit: (edit[0], edit[1])):
            if edit[0] >= reached and (edit[0], edit[1]) not in taken:
                kept.append(edit)
                taken.add((edit[0], edit[1]))
                reached = max(reached, edit[1])
        text = self.raw
        for lo, hi, replacement, forward, _ in reversed(kept):
            at, until = self.span(lo, hi, forward)
            text = text[:at] + replacement + text[until:]
        return text, kept


class _Reader:
    """What one other reader wrote, as one stretch: print wraps where the reader broke its lines."""

    def __init__(self, lines):
        self.lines = [line for line in (_Line(text) for text in lines if text.strip()) if line.folded]
        self.text = "".join(line.folded for line in self.lines)
        self.spans = []
        position = 0
        for line in self.lines:
            self.spans.append((position, position + len(line.folded)))
            position += len(line.folded)

    def line_at(self, position):
        """(start, end) of the line holding this character of the stretch."""
        return next(span for span in self.spans if span[0] <= position < span[1])

    def in_one_line(self, snippet):
        return any(snippet in line.folded for line in self.lines)

    def written(self, lo, hi, script=False):
        pieces = []
        for line, (start, end) in zip(self.lines, self.spans, strict=True):
            a, b = max(lo, start), min(hi, end)
            if a < b:
                pieces.append(line.written(a - start, b - start, script))
        return "".join(pieces)

    def leans_forward(self, lo, hi):
        """The stretch is written against the character after it and apart from the one before, as a number's first digit is."""
        for line, (start, end) in zip(self.lines, self.spans, strict=True):
            if start <= lo < hi < end:
                a, b = lo - start, hi - start
                return line.start[b] == line.end[b - 1] and (a == 0 or line.start[a] > line.end[a - 1])
        return False

    def lines_of(self, lo, hi):
        """The lines, as written, that hold the stretch [lo, hi)."""
        return "\n".join(line.raw.strip() for line, (start, end) in zip(self.lines, self.spans, strict=True)
                         if start < hi and lo < end)

    def reading_of(self, snippet):
        """The lines that read this stretch, as written; "" when it is not read.

        One line or lines in a row read it, or it is wrapped from the end of one line to the
        beginning of another. PaddleOCR lists four phone screens side by side row by row, so
        the two halves of a wrapped sentence are not neighbours in its output.
        """
        found = self.text.find(snippet) if snippet else -1
        if found >= 0:
            return self.lines_of(found, found + len(snippet))
        for size in range(CONTEXT, len(snippet) - CONTEXT + 1):
            first = next((line for line in self.lines if line.folded.endswith(snippet[:size])), None)
            second = next((line for line in self.lines if line.folded.startswith(snippet[size:])), None)
            if first and second:
                return first.raw.strip() + "\n" + second.raw.strip()
        return ""

    def has_line(self, folded):
        return any(line.folded == folded for line in self.lines)


def _bounds(text, lo, hi, floor=0, ceiling=None):
    """[lo, hi) with CONTEXT characters each side, widened until MIN_EVIDENCE long, inside its line."""
    ceiling = len(text) if ceiling is None else ceiling
    a, b = max(floor, lo - CONTEXT), min(ceiling, hi + CONTEXT)
    while b - a < MIN_EVIDENCE and (a > floor or b < ceiling):
        a, b = max(floor, a - 1), min(ceiling, b + 1)
    return a, b


def _snippet(text, lo, hi, floor=0, ceiling=None):
    return text[slice(*_bounds(text, lo, hi, floor, ceiling))]


def _place(matcher, line, reader):
    """Where the second reading's stretch reads this drafted line, or None: (lo, hi) of the stretch.

    The longest wording they share fixes the place; the line may be a quarter longer or shorter there.
    """
    matcher.set_seq1(line.folded)
    anchor = matcher.find_longest_match(0, len(line.folded), 0, len(reader.text))
    if anchor.size < CONTEXT:
        return None
    margin = max(CONTEXT, len(line.folded) // 4)
    return (max(0, anchor.b - anchor.a - margin),
            min(len(reader.text), anchor.b - anchor.a + len(line.folded) + margin))


def _differences(line, reader, lo, hi):
    """Differences between a drafted line and the stretch, each held in place on both sides.

    Yields (i1, i2, a1, a2, floor, ceiling): compared characters [i1, i2) of the line against
    [a1, a2) of the stretch, and the part of the stretch its evidence may be taken from. A
    difference inside the line needs two characters both read on each side, and more the
    longer it is: two characters at each end once joined two unrelated sentences. One at an
    end of the line counts only where the second reading begins or ends its own line too,
    with as many characters and at least as many shared beside them: a mark the draft put
    before a line (❶) has nothing opposite it, and the end of the line above is not its
    beginning.
    """
    ops = difflib.SequenceMatcher(None, line.folded, reader.text[lo:hi], autojunk=False).get_opcodes()
    # Changes one shared character apart are one change (針對 against 對付, 3.23 against 3.33).
    merged = []
    for position, (tag, i1, i2, j1, j2) in enumerate(ops):
        between = tag == "equal" and i2 - i1 <= 1 and 0 < position < len(ops) - 1
        if merged and merged[-1][0] == "change" and (tag != "equal" or between):
            merged[-1] = ("change", merged[-1][1], i2, merged[-1][3], j2)
        else:
            merged.append(("change" if tag != "equal" or between else "equal", i1, i2, j1, j2))
    length = len(line.folded)
    shared = [(i2 - i1 if tag == "equal" else 0) for tag, i1, i2, _, _ in merged]
    for index, (tag, i1, i2, j1, j2) in enumerate(merged):
        if tag == "equal":
            continue
        before = shared[index - 1] if index else 0
        after = shared[index + 1] if index + 1 < len(merged) else 0
        a1, a2 = lo + j1, lo + j2
        if i1 > 0 and i2 < length:
            # One shared character holds only where both lines end with it.
            ends_both = (after and merged[index + 1][2] == length
                         and any(end == lo + merged[index + 1][4] for _, end in reader.spans))
            enough = before + after >= max(MIN_EVIDENCE, 2 * max(i2 - i1, j2 - j1))
            if before >= CONTEXT and (after >= CONTEXT or ends_both) and enough:
                yield i1, i2, a1, a2, 0, len(reader.text)
        elif i1 < i2 < length and after >= max(CONTEXT, i2) and a2 < len(reader.text):
            start, end = reader.line_at(a2)
            if a2 - start == i2:
                yield i1, i2, start, a2, start, end
        elif 0 < i1 < i2 and before >= max(CONTEXT, i2 - i1) and a1:
            start, end = reader.line_at(a1 - 1)
            if end - a1 == i2 - i1:
                yield i1, i2, a1, end, start, end


def _latin_words(text, lo, hi):
    """Latin words and numbers of the text that [lo, hi) is part of or stands against."""
    return [match.group() for match in _LATIN_WORD.finditer(text) if match.start() <= hi and lo <= match.end()]


def _shared_ends(ours, theirs):
    """How many characters two stretches share at their start and, past those, at their end."""
    limit = min(len(ours), len(theirs))
    head = next((n for n in range(limit) if ours[n] != theirs[n]), limit)
    tail = next((n for n in range(limit - head) if ours[-1 - n] != theirs[-1 - n]), limit - head)
    return head, tail


def _document_key(text, lo, hi):
    """The changed wording as a document would write it: itself, or one character with two of its neighbours."""
    if hi - lo != 1:
        return text[lo:hi]
    start = min(max(0, lo - 1), max(0, len(text) - 3))
    return text[start:start + 3]


@functools.lru_cache(maxsize=4)
def _document(text):
    return "\n".join(_Line(line).folded for line in text.splitlines())


class _Votes:
    def __init__(self, reading_text, ocr_lines, document_text):
        self.reader = _Reader(reading_text.splitlines())
        self.ocr = _Reader(ocr_lines)
        self.ocr_written = "\n".join(ocr_lines)
        self.document = _document(document_text)
        self.matcher = difflib.SequenceMatcher(None, "", self.reader.text, autojunk=False)
        self.corrections, self.kept = [], []
        self.applied = []  # (drafted lettering line, its edits) for each line corrected
        self.settled = []  # the second reading's wording where the draft's was kept on purpose

    def judge(self, line, difference):
        """(the edit, None) when both other readers read this difference, else (None, why not)."""
        i1, i2, a1, a2, floor, ceiling = difference
        reader, ocr = self.reader, self.ocr
        fills = _HOLE in line.folded[i1:i2]
        if fills and a1 == a2:
            return None, None  # the draft saw something there it could not read: its mark stays
        theirs = _snippet(reader.text, a1, a2, floor, ceiling)
        quote = line.written(i1, i2)
        replacement = reader.written(a1, a2, script=to_taiwan_traditional(line.raw) == line.raw)
        if quote == replacement:
            return None, None
        if _lookalike(quote) == _lookalike(replacement):
            # Bopomofo ㄚ and Latin Y print alike: the same print, read two ways.
            self.settled.append(theirs)
            return None, None
        read_by_ocr = ocr.reading_of(theirs) if len(theirs) >= MIN_EVIDENCE else ""
        if not read_by_ocr:
            return None, NOT_READ_BY_OCR
        ours = _snippet(line.folded, i1, i2)
        if not fills and (ours in reader.text or ocr.reading_of(ours)):
            return None, ALSO_PRINTED
        if a2 - a1 < i2 - i1 and not fills and not (ocr.in_one_line(theirs) and reader.in_one_line(theirs)):
            # Where the others broke their line a sign may stand that neither reads as a character.
            return None, ACROSS_LINES
        # Two readers misread a character the same way only where it stands (a site's 「嘖嘖」 as
        # 「噴噴」): there the document's own wording decides. 「針對」 read 「對付」 is other wording.
        # A difference next to a line's end takes in the character both read after it: that one is not at issue.
        head, tail = _shared_ends(line.folded[i1:i2], reader.text[a1:a2])
        w1, w2, r1, r2 = i1 + head, i2 - tail, a1 + head, a2 - tail
        in_place = not set(line.folded[w1:w2]) & set(reader.text[r1:r2])
        wrong, right = _document_key(line.folded, w1, w2), _document_key(reader.text, r1, r2)
        if in_place and len(wrong) >= 2 and wrong in self.document and right not in self.document:
            return None, DOCUMENT_WRITES_IT
        forward = i1 == i2 and reader.leans_forward(a1, a2)
        at, until = line.span(i1, i2, forward)
        drafted_words = _latin_words(line.raw, at, until)
        read_words = _latin_words(line.raw[:at] + replacement + line.raw[until:], at, at + len(replacement))
        if any(not _reads(word, self.ocr_written) for word in read_words if word not in drafted_words):
            return None, NOT_READ_WHOLE
        if any(_reads(word, self.ocr_written) for word in drafted_words if word not in read_words):
            return None, ALSO_PRINTED
        evidence = {"drafted": quote, "read": replacement,
                    "second_reading": reader.lines_of(max(floor, a1 - CONTEXT), min(ceiling, a2 + CONTEXT)),
                    "ocr": read_by_ocr}
        return (i1, i2, replacement, forward, evidence), None

    def stray_mark(self, line):
        """(the difference, the edit) taking off a mark only the draft read at one end of a line, or None.

        A mark at a line's end has nothing opposite it, so no difference is found there. It goes
        when both others have the rest as a line of their own, neither reads the line as drafted
        anywhere, and the document writes the rest but never the drafted line: a logo's first
        stroke was drafted as a digit before the brand's name in three pictures of one report
        (2026-12-23), a name its text wrote on every page.
        """
        folded = line.folded
        for size in range(1, STRAY + 1):
            for i1, i2 in ((0, size), (len(folded) - size, len(folded))):
                rest = folded[:i1] + folded[i2:]
                # A rest no longer than a mark is not told from one.
                if (len(rest) <= STRAY or _HOLE in folded[i1:i2]
                        or not (self.reader.has_line(rest) and self.ocr.has_line(rest))
                        or folded in self.reader.text or folded in self.ocr.text
                        or rest not in self.document or folded in self.document):
                    continue
                start, end = next(span for own, span in zip(self.reader.lines, self.reader.spans, strict=True)
                                  if own.folded == rest)
                opposite = end if i1 else start
                evidence = {"drafted": line.written(i1, i2), "read": "",
                            "second_reading": self.reader.lines_of(start, end), "ocr": self.ocr.reading_of(rest)}
                return (i1, i2, opposite, opposite, start, end), (i1, i2, "", False, evidence)
        return None

    def correct(self, text, siblings=()):
        """A line of the lettering with every difference both other readers read written in."""
        line = _Line(text)
        place = _place(self.matcher, line, self.reader)
        if place is None:
            return text
        accepted, refused = [], []
        for difference in _differences(line, self.reader, *place):
            edit, why = self.judge(line, difference)
            if edit:
                accepted.append((difference, edit))
            elif why:
                refused.append((difference, why))
        if stray := self.stray_mark(line):
            accepted.append(stray)
        corrected, _ = line.with_edits([edit for _, edit in accepted])
        if accepted:
            folded = _Line(corrected).folded
            copies = sum(_Line(other).folded == folded for other in siblings)
            if copies and copies + 1 > max(self.reader.text.count(folded), self.ocr.text.count(folded)):
                refused += [(difference, REPEATS_A_LINE) for difference, _ in accepted]
                accepted = []
        for (i1, i2, a1, a2, floor, ceiling), why in refused:
            self.kept.append({"field": LETTERING, "drafted_line": text, "drafted": line.written(i1, i2),
                              "read": self.reader.written(a1, a2), "why": why})
            if why in _SETTLED:
                self.settled.append(_snippet(self.reader.text, a1, a2, floor, ceiling))
        if not accepted:
            return text
        self.corrections += [{"field": LETTERING, "drafted_line": text, "corrected_line": corrected, **edit[4]}
                             for _, edit in accepted]
        self.applied.append((line, [edit for _, edit in accepted]))
        return corrected

    def repeat(self, field, text):
        """A line of a description with the lettering's corrected misreadings corrected where it repeats them.

        It repeats one where it has the misread stretch itself (the very wording neither other
        reader reads), or where it is a piece cut out of the misread line, as a keyword is. A
        shorter likeness is no repeat: 「今天場地」 is not the 「即刻天場」 both others read 「即刻入場」.
        """
        item = _Line(text)
        edits = []
        for line, changes in self.applied:
            for i1, i2, *change in changes:
                lo, hi = _bounds(line.folded, i1, i2)
                found = item.folded.find(line.folded[lo:hi])
                while found >= 0:
                    edits.append((found + i1 - lo, found + i2 - lo, *change))
                    found = item.folded.find(line.folded[lo:hi], found + 1)
        corrected, edits = item.with_edits(edits or self._cut_from_a_line(item))
        self.corrections += [{"field": field, "drafted_line": text, "corrected_line": corrected, **edit[4]}
                             for edit in edits]
        return corrected

    def _cut_from_a_line(self, item):
        """The corrections of a misread line that fall inside this piece of it, unless a reader reads the piece as drafted."""
        size = len(item.folded)
        if size < 2 or item.folded in self.reader.text or self.ocr.reading_of(item.folded):
            return []
        for line, changes in self.applied:
            offset = line.folded.find(item.folded)
            while offset >= 0:
                inside = [(i1 - offset, i2 - offset, *change) for i1, i2, *change in changes
                          if offset <= i1 and i2 <= offset + size and (i1 < i2 or offset < i1 < offset + size)]
                if inside:
                    return inside
                offset = line.folded.find(item.folded, offset + 1)
        return []


def reconcile(output, reading_text, ocr_lines, *, document_text=""):
    """A picture's draft with the wording both other readers read otherwise written in.

    ``output`` is the draft as the enrich stage stored it and is not changed; ``document_text``
    is what the document writes outside its pictures. Returns ``output`` (the corrected copy),
    ``corrections`` (each change with what the second reading and PaddleOCR read), ``added``
    (lines both others read that the draft lacked, appended to its lettering) and ``kept``
    (differences left as drafted, with why).
    """
    result = copy.deepcopy(output)
    votes = _Votes(reading_text or "", [str(line) for line in ocr_lines or []], document_text or "")
    lettering = result.get(LETTERING) if isinstance(result.get(LETTERING), list) else []
    for index, entry in enumerate(lettering):
        if isinstance(entry, str):
            lines = entry.split("\n")
            siblings = [other for position, other in enumerate(lettering)
                        if position != index and isinstance(other, str)] if len(lines) == 1 else ()
            lettering[index] = "\n".join(votes.correct(line, siblings) for line in lines)
    for field in DESCRIPTIONS:
        value = result.get(field)
        if isinstance(value, str):
            result[field] = "\n".join(votes.repeat(field, line) for line in value.split("\n"))
        elif isinstance(value, list):
            result[field] = ["\n".join(votes.repeat(field, line) for line in entry.split("\n"))
                             if isinstance(entry, str) else entry for entry in value]
    added = _missing_lines(result, lettering, votes)
    if added:
        result[LETTERING] = [*lettering, *added]
    return {"output": result, "corrections": votes.corrections, "added": added, "kept": votes.kept}


def _missing_lines(result, lettering, votes):
    """Lines of the second reading PaddleOCR reads too and the corrected draft still lacks."""
    described = [text for field in DESCRIPTIONS
                 for text in (result.get(field) if isinstance(result.get(field), list) else [result.get(field)])
                 if isinstance(text, str)]
    # The lettering is one stretch, as the others' is: the draft breaks wrapped print where it likes.
    # A mark for a spot it could not read is no lettering the others lack.
    drafted = "\n".join([_Reader([line for entry in lettering if isinstance(entry, str) for line in entry.split("\n")]).text,
                         *(_Line(line).folded for text in described for line in text.split("\n"))]).replace(_HOLE, "")
    zh_tw = all(to_taiwan_traditional(entry) == entry for entry in lettering if isinstance(entry, str))
    added = []
    for line in votes.reader.lines:
        folded = line.folded
        # A line too short to be found in a stretch by more than accident needs a line of OCR's to itself.
        read = votes.ocr.reading_of(folded) if len(folded) >= MIN_EVIDENCE else votes.ocr.has_line(folded)
        if folded in drafted or not read:
            continue
        if any(wording in folded for wording in votes.settled if wording):
            continue
        text = (line.converted if zh_tw else line.raw).strip()
        if text not in added:
            added.append(text)
    return added


def _alike(folded, reader):
    """Whether a reader reads this line: somewhere in its stretch, or as a line of its own when the
    line is too short to be found there by more than accident."""
    return bool(reader.reading_of(folded)) if len(folded) >= MIN_EVIDENCE else reader.has_line(folded)


def _otherwise(folded, reader, *, letters):
    """The lines, as written, in which a reader reads this line otherwise; "" when it has no such line.

    Stopping short of the line or running on past it is not reading it otherwise: PaddleOCR
    misses a small last character. Nor is its 0 for o: of PaddleOCR only a Chinese character
    counts, of a model (``letters``) every letter and digit does.
    """
    best, score, window = "", 0.0, ()
    for start in range(len(reader.lines)):
        for end in range(start + 1, min(start + 3, len(reader.lines)) + 1):
            candidate = "".join(line.folded for line in reader.lines[start:end])
            ratio = difflib.SequenceMatcher(None, folded, candidate, autojunk=False).ratio()
            if ratio > score:
                best, score, window = candidate, ratio, (start, end)
    if score < MIN_SIMILARITY:
        return ""
    changes = difflib.SequenceMatcher(None, folded, best, autojunk=False).get_opcodes()
    for index, (tag, i1, i2, j1, j2) in enumerate(changes):
        if tag == "equal" or tag != "replace" and index in (0, len(changes) - 1):
            continue
        ours, theirs = folded[i1:i2], best[j1:j2]
        if letters or (_HAN.search(ours) and _HAN.search(theirs) if tag == "replace" else _HAN.search(ours + theirs)):
            return "\n".join(line.raw.strip() for line in reader.lines[window[0]:window[1]])
    return ""


def judge_lettering(lettering, reading_text, ocr_lines, *, independent=True, printed=None, found_none=False):
    """Each delivered line of a picture's lettering against its other readers.

    A line is ``backed`` when another reader reads it alike, whatever the third reads. It is
    ``disputed`` when none does and one reads it otherwise, ``alone`` when the others have
    nothing like it, ``unread`` when the draft itself marked a spot it could not read. The
    picture is ``disputed`` on any such line, ``unread`` when no line is backed, otherwise
    ``confirmed``: a ``lettering_match`` when every line is backed, else a ``lettering_partial``
    one. A second reading by the drafting model itself (``independent``
    false) backs nothing: one model reading and reviewing passed 9 pictures of 30 with
    misread words (2026-12-22).

    ``printed`` are the lines the picture's page prints as text outside its paragraphs and
    tables, given for a picture the page draws rather than paints (a chart kept as a drawing):
    a reader that misreads nothing. Every line backed by it is a ``lettering_printed``.

    ``found_none`` says the second reading reported a picture with no lettering at all; what it
    wrote then describes the picture and reads no line. A picture delivering no lettering is
    ``confirmed`` (``no_lettering``) when an independent reader looked (that second reading, or
    PaddleOCR: ``ocr_lines`` is None when it did not) and none read any. Lettering another reader
    did read is ``missed``; a stroke PaddleOCR takes for a character or two is not lettering.
    """
    reader = _Reader([] if found_none else (reading_text or "").split("\n"))
    ocr, page = _Reader([str(line) for line in ocr_lines or []]), _Reader([str(line) for line in printed or []])
    verdict = {"backed": [], "disputed": [], "alone": [], "unread": []}
    in_print = []
    for line in (line for entry in lettering or [] if isinstance(entry, str) for line in entry.split("\n")):
        folded = _Line(line).folded
        if not folded:
            continue
        if _HOLE in folded:
            verdict["unread"].append(line)
        elif _alike(folded, page):
            verdict["backed"].append(line)
            in_print.append(line)
        elif independent and _alike(folded, reader) or _alike(folded, ocr):
            verdict["backed"].append(line)
        elif ((second := _otherwise(folded, reader, letters=True)) or _otherwise(folded, ocr, letters=False)
              or _otherwise(folded, page, letters=True)):
            verdict["disputed"].append({"delivered_line": line, "second_reading": second,
                                        "ocr": _otherwise(folded, ocr, letters=False),
                                        **({} if printed is None else {"printed": _otherwise(folded, page, letters=True)})})
        else:
            verdict["alone"].append(line)
    if not any(verdict.values()):
        missed = [line.raw.strip() for own in (reader, ocr) for line in own.lines
                  if len(line.folded) > STRAY or _HOLE in line.folded]
        looked = independent and found_none or ocr_lines is not None
        status = "missed" if missed else "confirmed" if looked else "unread"
        return {"status": status, "evidence": "no_lettering" if status == "confirmed" else None, **verdict,
                "missed": missed}
    if verdict["disputed"]:
        status = "disputed"
    else:
        status = "confirmed" if verdict["backed"] else "unread"
    evidence = None if status != "confirmed" else (
        "lettering_partial" if verdict["alone"] or verdict["unread"] else
        "lettering_printed" if in_print == verdict["backed"] else "lettering_match")
    return {"status": status, "evidence": evidence, **verdict}
