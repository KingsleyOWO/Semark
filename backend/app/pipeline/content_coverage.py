"""Conservative transcription accounting for restructuring and final delivery."""
import html
import re
from collections.abc import Iterable


def plain_text(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<!--[\s\S]*?-->|</?[A-Za-z][\w:-]*(?:\s[^<>]*|/?)>", " ", text or ""))).strip()


def normalized_text(text: str) -> str:
    return re.sub(r"[^\w]", "", plain_text(text)).casefold()


def _numbers(text: str) -> list[str]:
    return re.findall(r"[+-]?\d+(?:\.\d+)?", plain_text(text).replace(",", "").replace("，", ""))


# A line may be delivered in several stretches (two chunks, a sentence wrapped
# into another), but a stretch shorter than this is found by accident.
_MIN_STRETCH = 8


# Labels the table renderer writes round a table without a caption. The table's
# own document carries the caption there instead; no source text is lost.
_GENERATED_LABELS = frozenset(map(normalized_text, (
    "表格", "表格名稱：表格", "資料列", "內容", "Table", "Table name: Table", "Rows", "Content",
)))


class TextCoverage:
    """References alone cannot prove coverage; check delivered content too.

    This measures transcription survival, not semantic truth.
    """

    def __init__(self, texts: Iterable[str]):
        texts = list(texts)
        self.numbers = {number for text in texts for number in _numbers(text)}
        self.parts = [normalized_text(text) for text in texts]
        self.text = "\n".join(self.parts)
        self.grams = {part[i:i + 4] for part in self.parts for i in range(len(part) - 3)}

    def covers(self, source: str) -> bool:
        target = normalized_text(source)
        if not target:
            return True
        if not set(_numbers(source)).issubset(self.numbers):
            return False
        if target in self.text:
            return True
        if len(target) < 12:
            return False
        grams = [target[i:i + 4] for i in range(len(target) - 3)]
        # The share says the block as a whole was delivered, each line that nothing in it
        # was lost: 98% of a 1,738-character block leaves room for 34 missing characters.
        return (sum(gram in self.grams for gram in grams) / len(grams) >= 0.98
                and not self.missing_lines(source))

    def has_line(self, line: str) -> bool:
        """Whether one delivered document holds this line in one stretch."""
        text = normalized_text(line)
        return text in _GENERATED_LABELS or text in self.text

    def missing_lines(self, source: str) -> list[str]:
        """The lines of ``source`` that the delivery does not hold in full."""
        return [line.strip() for line in source.split("\n")
                if (text := normalized_text(line)) not in _GENERATED_LABELS and not self._holds(text)]

    def _holds(self, line: str) -> bool:
        """Whether delivered stretches add up to the whole line, end to end."""
        start = 0
        while start < len(line):
            # Near the end the last stretch may reach back into the previous one.
            start = min(start, max(0, len(line) - _MIN_STRETCH))
            shortest, longest = 0, len(line) - start
            while shortest < longest:
                middle = (shortest + longest + 1) // 2
                if line[start:start + middle] in self.text:
                    shortest = middle
                else:
                    longest = middle - 1
            if shortest < min(_MIN_STRETCH, len(line) - start):
                return False
            start += shortest
        return True
