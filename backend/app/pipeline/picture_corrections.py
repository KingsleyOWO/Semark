"""Write what two other readers read of a picture into its stored draft, once, with a record.

A draft is rewritten in ``enrichments.jsonl``, where every output of the run is built from, so one
rebuild puts a correction into each of them. The draft as first written stays in the record: a
second application starts from it and arrives at the same correction and the same report.
"""
import html
import json
import os
import re
from pathlib import Path

from app.models.document_ir import BlockType
from app.pipeline.content_coverage import normalized_text
from app.pipeline.picture_votes import LETTERING, reconcile

REPORT = "picture_corrections.json"
DRAFT = "drafted_output"  # the draft as the enrich stage wrote it, beside the corrected ``output``
PRINTED = "printed_lines"  # lines the picture's page prints inside it, appended to the lettering of ``output``
METHOD = "wording the second reading and PaddleOCR both read against the draft"


def document_wording(blocks):
    """What the document itself writes, one paragraph or table cell a line; pictures are left out."""
    lines = []
    for block in blocks:
        if block.type == BlockType.IMAGE:
            continue
        if block.type == BlockType.TABLE:
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", block.payload.get("table_body", ""), flags=re.S)
            lines += [html.unescape(re.sub(r"<[^>]+>", " ", cell)).strip() for cell in cells]
        else:
            lines += block.get_text().splitlines()
    return "\n".join(line for line in lines if line.strip())


def _write(path, text):
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    os.replace(scratch, path)


def _with_printed(output: dict, printed: list) -> tuple[dict, list]:
    """A draft with the printed lines its lettering lacks appended to it, and those lines.

    A line the lettering holds, by itself or within a longer one, is not written a second time.
    """
    lettering = output.get(LETTERING) if isinstance(output.get(LETTERING), list) else []
    held = normalized_text("\n".join(entry for entry in lettering if isinstance(entry, str)))
    lacking = []
    for line in printed:
        folded = normalized_text(line)
        if folded not in held:  # a line of no letter or digit folds to nothing, which any lettering holds
            lacking.append(line)
            held += folded
    return ({**output, LETTERING: [*lettering, *lacking]} if lacking else output), lacking


def correct_drafts(outputs: Path, readings: dict, ocr_lines: dict, document_text: str = "",
                   printed: dict | None = None) -> dict:
    """Correct the stored drafts of the pictures both others read; returns the report.

    ``readings`` holds the second reading's text and ``ocr_lines`` PaddleOCR's lines, by block.
    ``printed`` holds, for a picture its page draws as text, the lines that page prints inside
    it: those its lettering lacks are appended as printed, whoever else read the picture. They
    stay with the stored draft, so a later call that is not given them writes them again.
    ``changed`` in the report names the pictures whose stored draft this call rewrote, so the
    caller knows whether the outputs have to be built again; the file keeps the rest.
    """
    path = outputs / "enrichments.jsonl"
    stored = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    lines, pictures, changed, read = [], {}, [], 0
    for line in stored:
        record = json.loads(line) if line.strip() else None
        block_id = (record or {}).get("block_id")
        reading, ocr = str(readings.get(block_id) or ""), ocr_lines.get(block_id) or []
        if not record or not isinstance(record.get("output"), dict):
            lines.append(line)
            continue
        kept, found = record.get(PRINTED, []), [str(entry) for entry in (printed or {}).get(block_id) or []]
        draft = record.get(DRAFT) or record["output"]
        if reading.strip() and ocr:
            read += 1
            result = reconcile(draft, reading, ocr, document_text=document_text)
            output, on_page = _with_printed(result["output"], [*kept, *found])
        else:  # nobody to correct it by: it stays as stored, whatever was written into it before
            result = {}
            output, new = _with_printed(record["output"], found)
            on_page = [*kept, *new]
        entry = {**{key: result.get(key, []) for key in ("corrections", "added", "kept")},
                 **({"printed": on_page} if on_page else {})}
        if any(entry.values()):
            pictures[block_id] = entry
        if output == record["output"]:
            lines.append(line)
            continue
        record.update({DRAFT: draft, "output": output}, **({PRINTED: on_page} if on_page else {}))
        changed.append(block_id)
        lines.append(json.dumps(record, ensure_ascii=False))
    if changed:
        _write(path, "".join(line + "\n" for line in lines))
    report = {"schema_version": 1, "method": METHOD, "summary": {
        "pictures_read": read,
        "pictures_changed": sum(bool(p["corrections"] or p["added"] or p.get("printed")) for p in pictures.values()),
        "corrections": sum(len(p["corrections"]) for p in pictures.values()),
        "lines_added": sum(len(p["added"]) for p in pictures.values()),
        "lines_printed": sum(len(p.get("printed", [])) for p in pictures.values()),
        "differences_kept": sum(len(p["kept"]) for p in pictures.values()),
    }, "pictures": pictures}
    if stored:
        _write(outputs / REPORT, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return {**report, "changed": changed}
