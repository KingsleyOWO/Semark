"""Charts and SmartArt of a Word document, read from the data the file stores for them.

Word draws both itself: the package holds no picture of them, only the chart's cached
values and the diagram's boxes and links.
"""

import html
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from docx.oxml.ns import qn
from lxml import etree

from app.adapters.word_package import XML_PARSER

C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
D = "{http://schemas.openxmlformats.org/drawingml/2006/diagram}"
_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
_CACHES = [C + name for name in ("numCache", "strCache", "numLit", "strLit", "multiLvlStrCache")]


@dataclass
class Chart:
    title: str
    rows: list[list[str]]
    axes: list[str] = field(default_factory=list)

    def html(self) -> str:
        lines = ['<table data-source-grid="1">']
        for index, row in enumerate(self.rows):
            tag = "td" if index else "th"
            lines.append("<tr>" + "".join(f"<{tag}>{html.escape(cell)}</{tag}>" for cell in row) + "</tr>")
        return "\n".join([*lines, "</table>"])


@dataclass
class Diagram:
    lines: list[str]


def drawings(element, part) -> tuple[list[Chart | Diagram], list[str]]:
    """The charts and diagrams under ``element`` in order, and the parts that could not be read.

    A drawing in a text box is stored twice; the mc:Fallback copy for older readers is skipped.
    """
    found: list[Chart | Diagram] = []
    unread = []
    for node in element.iter(C + "chart", D + "relIds"):
        if any(ancestor.tag == _FALLBACK for ancestor in node.iterancestors()):
            continue
        is_chart = node.tag == C + "chart"
        source = part.related_parts.get(node.get(qn("r:id") if is_chart else qn("r:dm")))
        if source is None:
            continue
        try:
            root = etree.fromstring(source.blob, XML_PARSER)
            drawing = _chart(root) if is_chart else _diagram(root)
        except (etree.XMLSyntaxError, ValueError):
            drawing = None
        if drawing:
            found.append(drawing)
        else:
            unread.append(str(source.partname))
    return found, unread


def _text(element) -> str:
    """The words under ``element``, one space between its paragraphs."""
    if element is None:
        return ""
    paragraphs = ["".join(t.text or "" for t in p.iter(A + "t")) for p in element.iter(A + "p")]
    return " ".join(" ".join(p.split()) for p in paragraphs if p.strip())


# Column names written for a chart, which prints none; the native text check does not look for them in print.
ITEM, VALUE, SERIES, SIZE = "項目", "數值", "數列", "大小"
UNNAMED_SERIES = SERIES + " {}"
GENERATED_COLUMN_NAMES = (ITEM, VALUE, SERIES, SIZE, "X", "Y")


def _chart(root) -> Chart | None:
    from_1904 = root.find(C + "date1904")
    epoch = datetime(1904, 1, 1) if from_1904 is not None and from_1904.get("val", "1") in ("1", "true") \
        else datetime(1899, 12, 30)
    series = []
    nodes = list(root.iter(C + "ser"))
    for number, node in enumerate(nodes, 1):
        name = " ".join(_points(node.find(C + "tx"), epoch)) or (UNNAMED_SERIES.format(number) if len(nodes) > 1 else VALUE)
        points = node.find(C + "xVal") is not None
        across = _points(node.find(C + ("xVal" if points else "cat")), epoch)
        values = _points(node.find(C + ("yVal" if points else "val")), epoch)
        sizes = _points(node.find(C + "bubbleSize"), epoch)
        count = max(len(across), len(values), len(sizes))
        across = across or [str(i + 1) for i in range(count)]
        columns = [across, values, *([sizes] if sizes else [])]
        series.append((name, points, [column + [""] * (count - len(column)) for column in columns]))
    if not any(values for _, _, (_, values, *_) in series):
        return None
    chart = root.find(C + "chart")
    title = _text(chart.find(C + "title")) if chart is not None else ""
    axes = [text for axis in root.iter(C + "title") if axis.getparent().tag != C + "chart" and (text := _text(axis))]
    if any(points for _, points, _ in series):
        head = [SERIES, "X", "Y"] + ([SIZE] if any(len(columns) > 2 for *_, columns in series) else [])
    elif all(columns[0] == series[0][2][0] for *_, columns in series):
        across = series[0][2][0]
        return Chart(title, [[ITEM, *(name for name, *_ in series)],
                             *([label, *(columns[1][i] for *_, columns in series)] for i, label in enumerate(across))],
                     axes)
    else:
        head = [SERIES, ITEM, VALUE]
    rows = [[name, *point] for name, _, columns in series for point in zip(*columns, strict=True)]
    return Chart(title, [head, *(row + [""] * (len(head) - len(row)) for row in rows)], axes)


def _points(element, epoch) -> list[str]:
    """The cached points of a series part by position; one the file leaves out is empty."""
    if element is None:
        return []
    cache = next(element.iter(*_CACHES), None)
    if cache is None:
        return [v.text or "" for v in element.iter(C + "v")]
    if cache.tag == C + "multiLvlStrCache":
        return _nested_labels(cache)
    count = cache.find(C + "ptCount")
    points = {int(p.get("idx", "0")): p for p in cache.iterchildren(C + "pt")}
    size = max([int(count.get("val", "0")) if count is not None else 0, *(i + 1 for i in points)])
    if size > 100_000:
        raise ValueError("chart has too many points")
    default = cache.findtext(C + "formatCode") or "General"
    values = []
    for index in range(size):
        point = points.get(index)
        raw = (point.findtext(C + "v") or "").strip() if point is not None else ""
        numeric = raw and point is not None and cache.tag in (C + "numCache", C + "numLit")
        values.append(_number(raw, point.get("formatCode") or default, epoch) if numeric else " ".join(raw.split()))
    return values


def _nested_labels(cache) -> list[str]:
    """Labels of a grouped axis, outer group first; a group names its first point only."""
    levels = []
    count = cache.find(C + "ptCount")
    size = int(count.get("val", "0")) if count is not None else 0
    for number, level in enumerate(cache.iterchildren(C + "lvl")):
        points = {int(p.get("idx", "0")): (p.findtext(C + "v") or "").strip() for p in level.iterchildren(C + "pt")}
        labels, last = [], ""
        for index in range(size):
            last = points.get(index, last if number else "")
            labels.append(last)
        levels.append(labels)
    return [" / ".join(filter(None, parts)) for parts in zip(*reversed(levels), strict=True)]


def _number(raw: str, code: str, epoch: datetime) -> str:
    """The stored value in the unit the chart shows, without rounding any digit away."""
    try:
        value = float(raw)
    except ValueError:
        return raw
    shape = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", code).lower()
    if "y" in shape or re.search(r"m+[/-]d|d+[/-]m", shape):
        return (epoch + timedelta(days=int(value))).strftime("%Y/%m/%d")
    percent = "%" in shape
    # 15 digits is what a spreadsheet keeps; the 16th and 17th are binary noise (0.30000000000000004).
    text = format(Decimal(f"{value * 100 if percent else value:.15g}"), "f")
    if "," in shape:
        whole, dot, rest = text.partition(".")
        text = f"{int(whole):,}{dot}{rest}" if whole.lstrip("-") != "0" else text
    return text + ("%" if percent else "")


def _diagram(root) -> Diagram | None:
    """One line per box that has boxes under it, naming where it stands; top boxes alone on one line."""
    words = {}
    for point in root.iter(D + "pt"):
        kind = point.get("type", "node")
        if kind in ("doc", "node", "asst"):
            words[point.get("modelId")] = "" if kind == "doc" else _text(point.find(D + "t"))
    children: dict[str, list[tuple[int, str]]] = {}
    for link in root.iter(D + "cxn"):
        if link.get("type", "parOf") == "parOf" and link.get("srcId") in words and link.get("destId") in words:
            children.setdefault(link.get("srcId"), []).append((int(link.get("srcOrd", "0")), link.get("destId")))
    below = {child for links in children.values() for _, child in links}
    lines: list[str] = []

    def walk(node: Any, path: tuple[str, ...]) -> None:
        boxes = [child for _, child in sorted(children.get(node, []))]
        named = [words[box] for box in boxes if words[box] and (path or not children.get(box))]
        if named:
            separator = "；" if any(re.search("[、；]", name) for name in named) else "、"
            lines.append(("／".join(path) + "：" if path else "") + separator.join(named))
        for box in boxes:
            if children.get(box) and box not in seen:
                seen.add(box)
                if words[box] and not any(words[c] for _, c in children[box]) and not path:
                    lines.append(words[box])
                walk(box, (*path, words[box]) if words[box] else path)

    seen: set[str] = set()
    for root_id in [i for i in words if i not in below]:
        if words[root_id] and not children.get(root_id):
            lines.append(words[root_id])
        else:
            walk(root_id, (words[root_id],) if words[root_id] else ())
    return Diagram(lines) if lines else None
